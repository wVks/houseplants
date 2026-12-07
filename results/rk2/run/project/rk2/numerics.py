"""Контроль DPO: различаем плохой loss и штатный пропуск AMP при overflow."""
from __future__ import annotations

import math
from pathlib import Path
from transformers import TrainerCallback

from .common import read_json,write_json


class TrainingNumerics(TrainerCallback):
    def __init__(self, path, max_amp_skips=3):
        self.path=Path(path)
        self.max_amp_skips=max_amp_skips
        self.accelerator=None
        self.events=read_json(self.path).get('events',[]) if self.path.exists() else []
        self.last_step_skipped=False
        self.last_logs={}

    def snapshot(self):
        skipped=sum(e['optimizer_step_skipped'] for e in self.events)
        return {'optimizer_steps_attempted':len(self.events),'optimizer_updates':len(self.events)-skipped,
                'amp_skipped_steps':skipped,'max_amp_skips':self.max_amp_skips,
                'events':self.events,'last_logs':self.last_logs}

    def persist(self):
        write_json(self.path,self.snapshot())

    def on_train_begin(self,args,state,control,**kwargs):
        # При возобновлении считаем только шаги, присутствующие в checkpoint.
        saved=read_json(self.path).get('events',[]) if self.path.exists() else []
        self.events=[e for e in saved if e['step']<=state.global_step]
        self.last_step_skipped=False
        self.persist()

    def on_step_end(self,args,state,control,**kwargs):
        self.last_step_skipped=bool(getattr(self.accelerator,'optimizer_step_was_skipped',False))
        scaler=getattr(self.accelerator,'scaler',None)
        event={'step':state.global_step,'optimizer_step_skipped':self.last_step_skipped,
               'loss_scale':float(scaler.get_scale()) if scaler is not None else None}
        self.events.append(event);self.persist()
        if self.last_step_skipped:
            print('AMP: обновление пропущено; масштаб снижен:',event,flush=True)
            if self.snapshot()['amp_skipped_steps']>self.max_amp_skips:
                raise RuntimeError('Повторяющиеся переполнения AMP; диагностика: '+str(self.path))

    def on_log(self,args,state,control,logs=None,**kwargs):
        if not logs:return
        bad={k:str(v) for k,v in logs.items() if isinstance(v,(int,float)) and not math.isfinite(v)}
        self.last_logs={k:(str(v) if k in bad else v if isinstance(v,(str,int,float,bool,type(None))) else str(v))
                        for k,v in logs.items()}
        self.persist()
        if not bad:return
        scaler=getattr(self.accelerator,'scaler',None)
        if set(bad)=={'grad_norm'} and self.last_step_skipped and scaler is not None:
            # Весов этот шаг не менял: GradScaler уже пропустил optimizer.step.
            # В JSON оставляем null + явную отметку, а исходное inf/nan — в audit.
            logs['grad_norm']=None;logs['amp_overflow_skip']=1
            history=getattr(state,'log_history',[])
            if history and history[-1].get('step')==state.global_step:
                history[-1].update(grad_norm=None,amp_overflow_skip=1)
            print('Диагностика AMP:',bad,'(шаг пропущен, loss/rewards конечны)',flush=True)
            return
        raise RuntimeError('Неконечные DPO-значения: '+str(bad)+'; диагностика: '+str(self.path))

    def on_train_end(self,args,state,control,**kwargs):
        self.persist()
