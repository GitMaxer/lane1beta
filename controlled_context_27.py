"""Synthetic context-dependent shifts, unseen intermediate chemistry. Not physiology."""
from pathlib import Path
import json
import numpy as np
from ziwago.scco.contextual_adaptation import ReferenceBank,fit_context
from ziwago.scco.representation_alignment import fit_alignment
ROOT=Path(__file__).resolve().parent

def run(seed):
    rng=np.random.default_rng(seed);labels=rng.integers(0,2,64);y=rng.normal(0,.05,(64,6));y[:,0]+=(2*labels-1)*.35;y[:,3]+=(2*labels-1)*.35
    z=np.array([0,0,0,1,1,1]);bank=ReferenceBank(6,24)
    for k in range(24):bank.remember(k,y[k])
    bank.freeze();ids=list(range(24))*2;c=np.full((48,2,2),.4);c[:24,:,0]=.15;c[24:,:,0]=.85
    def shift(a,c):return a+3*(c[:,z,0]-.5)
    x=shift(bank.targets(ids),c);ct=np.full((40,2,2),.4);ct[:,:,0]=rng.choice([.25,.75],size=(40,1));yt=y[24:];xt=shift(yt,ct)
    out={};maps={'fixed':xt}
    for k in ('static','context','context_shuffled'):
        m=fit_context(bank,ids,x,c if k!='context_shuffled' else c[rng.permutation(len(c))],z,contextual=k!='static',ridge=2.)
        maps[k]=m.transform(xt,ct)
    m=fit_alignment(x,bank.targets(ids),mode='paired',ridge=10.);maps['paired']=m.transform(xt)
    for k,a in maps.items():out[k]=dict(correct=int(((a[:,0]+a[:,3]>0)==labels[24:]).sum()),mse=float(np.mean((a-yt)**2)))
    return dict(seed=seed,scores=out)
if __name__=='__main__':
    r=[run(seed) for seed in (6907,7001,7103)];print(r);(ROOT/'results'/'controlled_27.json').write_text(json.dumps(dict(runs=r,held=40),indent=2))
