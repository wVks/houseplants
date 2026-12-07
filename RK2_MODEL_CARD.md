# DPO-адаптер РК2

Adapter LoRA для помощника по уходу за домашними растениями. Обучение началось с SFT-адаптера РК1. Reference оставался замороженным. Итоговый файл содержит полный обновлённый адаптер для базы `Qwen/Qwen2.5-3B-Instruct` ревизии `aa8e72537993ba99e69dfaafa59ed015b17504d1`.

- Файл весов — [adapter_model.safetensors](results/rk2/run/adapter/adapter_model.safetensors).
- SHA256 — `cea9341d4cc51278595530d9ed26207bdcbc48d0ae563ebcb78b3b694ac2c4ae`.
- Выбранный checkpoint — `beta=0.1`, `LR=5e-6`, эпоха 1, шаг 5. Данные — 34 train и 5 validation пар.
- Тестовая загрузка сохранённого адаптера прошла на T4. Общий выигрыш над SFT на 36 вопросах не подтверждён.
- Условия использования базы и уведомление лежат в папке адаптера. [Лицензия базы](results/rk2/run/adapter/BASE_MODEL_LICENSE.txt), [Notice](results/rk2/run/adapter/Notice.txt).

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter = "results/rk2/run/adapter"
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
)
model = PeftModel.from_pretrained(base, adapter).eval()
tokenizer = AutoTokenizer.from_pretrained(adapter)
```
