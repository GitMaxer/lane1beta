"""Independent controlled queue/reassessment, not a host sleep simulation."""
from pathlib import Path
import json,tempfile
import numpy as np
import torch
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.core import Config,Edge
from ziwago.scco.adaptive_runtime import Engram
from ziwago.scco.sleep_review import SleepReview
from ziwago.scco.functional_credit import cold_consolidate,score
from run_credit_08 import replay,receipts
ROOT=Path(__file__).resolve().parent

def run(seed):
    rng=np.random.default_rng(seed);a,b,c,d=map(int,rng.permutation(4));m=AdaptiveMesh(Config(zones=2,sources_per_zone=4,populations=8,refractory_ticks=0),[Edge(i,i,3.) for i in range(4)],adaptive=AdaptiveConfig(level1=3,level2=1,sem_release_power=.25,hierarchy=False),stream_ids=('org',),start_tick=1)
    for i,k in enumerate(((a,c),(b,c),(d,c))):m.banks[0]['contacts'][0][k]=Engram(4+i,k,1.65)
    digest=m.graph_digest();sp=[];ch=[];records=[]
    for phase,n in enumerate((24,24,72,40)):
        for y in rng.permutation([0]*(n//2)+[1]*(n//2)):
            start=len(sp);state=[[.7,.3,0]]*2 if phase==1 else [[.95,.05,0]]*2
            for k in range(13):
                x=np.zeros((2,4),dtype=np.uint8)
                if k==0:x[0,[a if y==0 else b,d]]=1
                if k==3:x[0,c]=1
                sp.append(x);ch.append(state)
            records.append(dict(begin=start,prefix_end=start+4,end=start+6,target=int(y)))
    sp,ch=np.stack(sp),np.asarray(ch);t=np.arange(1,len(sp)+1);q=SleepReview(m)
    def attempt(n):
        e=records[n-1]['end'];return q.review(m,sp[:e],ch[:e],t[:e],records[:n],24,2,1,last=True)
    first_end=records[47]['end'];q.observe_host(first_end,'awake',.9);assert attempt(48)['status']=='physiology_blocked';q.observe_host(first_end+1,'nrem',.4);assert attempt(48)['status']=='physiology_blocked';q.observe_host(first_end+2,'nrem',.9);early=attempt(48);early_state=q.state()
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'review.json';q.save(path);q=SleepReview.load(m,path);assert q.state()==early_state
    duplicate=attempt(48);assert duplicate['status']=='no_new_evidence'
    next_end=records[119]['end']
    for k in range(first_end+3,next_end+1):q.observe_host(k,'awake',.9)
    q.observe_host(next_end+1,'nrem',.9);later=attempt(120);assert m.graph_digest()==digest
    full,_=cold_consolidate(m,[4,5,6]);f=replay(full,sp,ch,t);r=receipts(f,records,t,2,last=True)
    # Final 40 labels were never provided to the queue. Same fit/validation
    # data for both final heads to isolate the choice of ports.
    metrics={name:score(r[:120],r[120:],list(range(4))+slots,2) for name,slots in [('early',early_state['selected']),('reassessed',q.selected),('full',[4,5,6])]}
    return dict(seed=seed,early=early,early_state=early_state,later=later,state=q.state(),duplicate=duplicate,graph_unchanged=True,metrics=metrics,final_test=40)
if __name__=='__main__':
    torch.set_num_threads(1);out={'runs':[run(s) for s in (1777,1871,1993,2017,2131)]};(ROOT/'results/queue_10.json').write_text(json.dumps(out,indent=2,allow_nan=False));
    for r in out['runs']:print(r['seed'],r['early_state']['pending'],r['state']['selected'],r['state']['charged'],{k:v['accuracy'] for k,v in r['metrics'].items()})
