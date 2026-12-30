#!/usr/bin/env python3
"""Matched Stage 2 resonance on *existing* Wave 5 sequence/credit machinery.

This is the incremental test: both arms use the same Wave 5 contrast, phase
frames, eligibility and native causal credit. Only pre-MESH resonance differs.
The original Wave 5 runtime source is unchanged; no diagnostic factorial replay.
"""
from __future__ import annotations
import argparse,contextlib,sys
from pathlib import Path
from hashlib import sha256
import torch
from . import native as s2
from .space import digest
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'wave5'),str(HERE.parent/'wave4')]
import native_sequence as w5
w3=s2.w3
MODES=('full','full_resonance')


@contextlib.contextmanager
def route_context(core,model,packets,receipts,adapter,mode,records,*,grant=True):
    actual='stock' if mode=='stock' else 'full';oldrows=[];sessions=[];names=('_prepare_language_query','_language_token_components');active=None
    with w5.route_context(core,model,packets,receipts,adapter,actual,oldrows,grant=grant):
        originals={n:getattr(core,n) for n in names}
        def prepare(prompt,*args,**kwargs):
            nonlocal active
            txt=prompt.strip();p,altered,hint,receipt=s2.propose(txt,model,packets,receipts,adapter)
            h=None if hint is None else torch.from_numpy(hint.copy())
            r=s2.ResonanceBinding(core,occurrence=p.source_pin,model=altered.model_pin,hint=h,mode='typed' if mode=='full_resonance' else 'stock',grant=grant,gain=.2)
            active=r;row=dict(prompt=txt,semantic=receipt,mode=mode,physical=[]);sessions.append((row,r))
            with r.activate():return originals[names[0]](prompt,*args,**kwargs)
        def token(*args,**kwargs):
            if active is None:return originals[names[1]](*args,**kwargs)
            with active.activate():ret=originals[names[1]](*args,**kwargs)
            comp,out,l5,ids=ret;loop=core.spiking_language_loop;pos=int(args[2] if len(args)>2 else kwargs['pos']);score=comp.get('mesh_decoder',comp.get('spiking'));frames=tuple(getattr(out,'zone_event_frames',()))
            sessions[-1][0]['physical'].append(dict(position=pos,ticks=len(frames),winners=int(loop.last_mesh_winner_count),score_span=float(score.max()-score.min()) if score is not None and score.numel() else 0.,selected=int(ids[int(score.argmax())]) if score is not None and score.numel() else None))
            return ret
        setattr(core,names[0],prepare);setattr(core,names[1],token)
        try:yield
        finally:
            for n in names:setattr(core,n,originals[n])
    if len(oldrows)!=len(sessions):raise RuntimeError('incomplete composed owner receipts')
    for (row,r),branch in zip(sessions,oldrows):
        if row['prompt']!=branch['prompt']:raise RuntimeError('cross-occurrence binding')
        row['branch']=branch;row['resonance']=r.audit;records.append(row)


def emit(fp,row):
    if row['stage']=='start':row['stage2']={k:s2.SESSION[k] for k in ('fit_count','fit_classes','source_count','version')};row['runner_sha256']=sha256(Path(__file__).read_bytes()).hexdigest();row['stage2']['wave5_runner_sha256']=sha256(Path(w5.__file__).read_bytes()).hexdigest()
    s2.ORIGINAL_EMIT(fp,row);print(row['seed'],row.get('mode',''),row['stage'],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[8311,8317]);p.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES));p.add_argument('--max-seconds',type=float,default=800.);a=p.parse_args()
    w3.CASES=tuple((*x[:-1],w5.REPL[x[-1]]) for x in w3.CASES)
    s2.ORIGINAL_INPUTS=w5.inputs;w3.make_inputs=s2.setup;w3.route_context=route_context;w3.emit=emit;w3.RUNTIME=s2.runtime_package_sha256(s2.ROOT)
    with a.out.open('x',encoding='utf-8') as fp:
        for seed in a.seeds:
            w5.ARM.clear();w3.run(seed,'cpu',s2.ROOT,fp,a.modes,1,a.max_seconds)

if __name__=='__main__':main()
