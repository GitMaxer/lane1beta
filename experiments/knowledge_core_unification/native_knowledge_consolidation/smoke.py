"""Actual small Flat integration, not a language qualification."""
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as baseline
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout

def run():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in baseline.VOCAB}))
        (root/'merges.txt').write_text('#version: 0.2\n')
        owner=fixture.owner(13023,root)
        owner.ba44_syntax_enabled=True
        owner.ba44_syntax_gain=float(owner.ba44_syntax_bridge.SNN_SYNTAX_GAIN)
        owner.life.cfg.ticks_per_token=4
        owner.life.cfg.language_full_window=True
        bank=NativeKnowledgeCore(2,Layout())
        rng=np.random.default_rng(42)
        h=HarmonicCode.from_fields(bank.layout,[rng.normal(size=n) for n in bank.layout.roles])
        key=baseline.A_TRAIN[0]; mapping=(6,7)
        with owner.native_knowledge_session(bank,h,mode="observe",budget=2) as s:
            train=baseline._train_lesson(owner,None,'stock',key,mapping,1,'A')
        # Acquisition depends on actual tagged native event. No synthetic credit.
        status=s.learn_observed(h.fingerprint) if train['updates'] else 'native_no_update'
        before=bank.fingerprint()
        stock=baseline._run_free(owner,None,'stock',key,mapping)
        with owner.native_knowledge_session(bank,h,mode="observe",budget=2) as observe:
            same=baseline._run_free(owner,None,'stock',key,mapping)
        def signature(x):
            return x['tokens'],x['finish_reason'],x['ticks'],[p['frames'] for p in x['physical']]
        assert signature(same)==signature(stock),'disabled/observe parity'
        with owner.native_knowledge_session(bank,h,mode="CB",budget=2) as c:
            augmented=baseline._run_free(owner,None,'stock',key,mapping)
        assert bank.fingerprint()==before,'free read modified HKB'
        assert c.windows and any(w['deliveries'] for w in c.windows),'no actual physical port'
        assert all(r['dose'] <= .201 * r['base_norm'] for w in c.windows for r in w['deliveries'])
        assert any(r['base']!=r['afferent'] for w in c.windows for r in w['deliveries']),'no actual local dose'
        return dict(origin='actual_cpu_flat',shape=[2,32],control_exact_parity=True,acquisition=status,
                    ticks=train['ticks']+stock['ticks']+same['ticks']+augmented['ticks'],
                    native_updates=train['updates'],page_count=len(bank.pages),
                    windows=c.windows,free=[{'tokens':r['tokens'],'finish':r['finish_reason']} for r in (stock,same,augmented)])
if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
