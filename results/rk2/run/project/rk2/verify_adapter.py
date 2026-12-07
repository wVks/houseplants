"""GPU-проверка загрузки сохранённого адаптера перед полным обучением."""
import argparse
from pathlib import Path

from src.modeling import generate_one
from .modeling import load_model
from .common import config, prompt_messages, prompts, write_json


def verify(run_dir, smoke=False):
    import torch
    from safetensors.torch import load_file
    cfg = config()
    adapter = run_dir / ("trials/smoke/adapter" if smoke else "adapter")
    tensors = load_file(str(adapter / "adapter_model.safetensors"))
    if not tensors or not all(torch.isfinite(t).all().item() for t in tensors.values()):
        raise ValueError("Повреждённые веса")
    model, tokenizer = load_model(cfg["model_id"], cfg["model_revision"], adapter)
    # Только validation; test остаётся закрытым до выбора основной модели.
    response = generate_one(model, tokenizer, prompt_messages(prompts("validation")[0]), 32)
    if not response["answer"]:
        raise ValueError("Пустой ответ при перезагрузке адаптера")
    write_json(run_dir / ("smoke_reload.json" if smoke else "adapter_reload.json"),
               {"tensor_count": len(tensors), "all_finite": True, "response": response})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    verify(args.run_dir, args.smoke)
