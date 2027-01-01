"""Read-only qualification of frame partitioning before a single native decode.
No extra physical ticks within each token, no new input, no learning or target.
Run using pinned b919dcf source, not a mock.
"""
from contextlib import contextmanager
from pathlib import Path
import argparse, json, random
import numpy as np
import torch
try:
    from .mesh_wave_session import Session, Wave
except ImportError:
    from mesh_wave_session import Session, Wave
from experiments.knowledge_core_unification.decoupled_hdc_zap import native_audit as u
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import digest
from experiments.multidimensional_knowledge.hmt14_predictive_horizon import fixture
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from ziwago.cortex.spiking_language import require_quiescent_prediction_credit, without_prediction_credit

@contextmanager
def scoped_partition(owner, rows, *, partition):
    loop=owner.spiking_language_loop
    T=type(loop); original=T.predict
    def predict(self,out,ids,mode=None):
        if self is not loop: return original(self,out,ids,mode)
        frames=tuple(out.zone_event_frames)
        ids0=tuple(int(f.tick_id) for f in frames)
        if not frames: raise RuntimeError('no physical frames: refuse')
        # Every frame and score captured is the actual native object.
        require_quiescent_prediction_credit(self,'blue read-only partition audit')
        if partition:
            session=Session(str(owner.seed),'opaque-query-current-call',len(rows),len(frames))
            at=max(1,len(frames)//2)
            for seg in (frames[:at],frames[at:]):
                if seg:
                    session.add(Wave(str(owner.seed),'opaque-query-current-call',len(rows),int(seg[0].tick_id)-1,int(seg[-1].tick_id),seg))
            view=session.finish(out)
            if any(a is not b for a,b in zip(view.zone_event_frames,frames,strict=True)):
                raise RuntimeError('native frame identity changed')
        else: view=out
        with without_prediction_credit(self):
            score=original(self,view,ids,mode)
        rows.append(dict(tick_ids=list(ids0),score_sha=digest(score),vocab=list(map(int,ids)),features_sha=digest(self.last_features),
                         spike_count=int(self.last_zonal_spike_count),event=bool(self.last_spike_nonzero)))
        return score
    T.predict=predict
    try: yield
    finally: T.predict=original

def run(root,seed):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    (root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in u.VOCAB}));(root/'merges.txt').write_text('#version: 0.2\n')
    torch.set_num_threads(1);torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    owner=fixture.owner(seed,root);owner.ba44_syntax_enabled=True;owner.ba44_syntax_gain=float(owner.ba44_syntax_bridge.SNN_SYNTAX_GAIN);owner.life.cfg.ticks_per_token=4;owner.life.cfg.language_full_window=True
    mapping=tuple(map(int,np.random.default_rng(seed+581).permutation([6,7])))
    train=[u._train_lesson(owner,None,'stock',k,mapping,i+1,'A') for i,k in enumerate(u.A_TRAIN*3)]
    cases=[]
    for key in u.A_TRAIN+u.A_HELD:
        pre=capture_native_checkpoint(owner); arms=[]
        for part in (False,True):
            rows=[]
            with scoped_partition(owner,rows,partition=part): result=u._run_free(owner,None,'stock',key,mapping)
            if capture_native_checkpoint(owner)!=pre: raise RuntimeError('rollback leak')
            arms.append(dict(rows=rows, result=result))
        a,b=arms
        parity=(a['rows']==b['rows'] and all(a['result'][x]==b['result'][x] for x in ('tokens','finish_reason','ca3_query','ticks')) and [p['frames'] for p in a['result']['physical']]==[p['frames'] for p in b['result']['physical']])
        if not parity: raise RuntimeError('partition changed actual result')
        cases.append(dict(key=key,tokens=a['result']['tokens'],expected=a['result']['expected'],eos=a['result']['natural_eos'],exact=a['result']['exact'],control_ticks=a['result']['ticks'],partition_ticks=b['result']['ticks'],rows=a['rows'],parity=parity,rollback=True))
    return dict(seed=seed,baseline='b919dcfc3007c3cd91cf86ca89150c800b57f8ef',registered_vocab=len(u.VOCAB),train_ticks=sum(t['ticks'] for t in train),physical_ticks=sum(t['ticks'] for t in train)+sum(c['control_ticks']+c['partition_ticks'] for c in cases),cases=cases,qualification='partition_receipt_parity_only_no_new_waves')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--seed',type=int,required=True);a=p.parse_args();print(json.dumps(run(a.root,a.seed),indent=2))
