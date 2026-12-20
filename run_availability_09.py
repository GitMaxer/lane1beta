"""I-09: paired release interventions on I-08 traces + independent motif recovery.
All real corpus results are reused traces, not new host executions. Interventions
are diagnostic counterfactuals, never used to consolidate a real graph.
"""
from pathlib import Path
from dataclasses import asdict
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.core import Config,Edge
from ziwago.scco.adaptive_runtime import Engram
from ziwago.scco.availability import AvailabilityReplay,exposure_by_slot,qualified_choose
from ziwago.scco.functional_credit import choose,score,cold_consolidate
from run_credit_08 import receipts,replay
from replay_integration_06 import CFG,wiring,act
ROOT=Path(__file__).resolve().parent

def evaluate(scout,sp,chem,ticks,records,fit_end,val_end,classes,budget,*,last=False,l2=.1,interventions=True,val_start=None,test_start=None):
    val_start=fit_end if val_start is None else val_start;test_start=val_end if test_start is None else test_start
    assert 0<fit_end<=val_start<val_end<=test_start<len(records)
    slots=[c.slot for c in scout.banks[0]['contacts'][0].values()];digest=scout.graph_digest();output={};actual=None
    modes=[('actual',False,False),('sem_release_neutral',False,True),('base_release_neutral',True,False),('both_release_neutral',True,True)] if interventions else [('actual',False,False)]
    for name,bn,sn in modes:
        net=AvailabilityReplay.from_scout(scout)
        frames,op,q=map(np.stack,zip(*(net.observe(x[:,None,:],act(t,c),base_neutral=bn,sem_neutral=sn) for x,c,t in zip(sp,chem,ticks))))
        assert net.graph_digest()==digest==scout.graph_digest()
        if actual is None:
            actual=frames.copy();ref,_=cold_consolidate(scout,slots);assert np.array_equal(actual,replay(ref,sp,chem,ticks))
        if not bn:assert np.array_equal(frames[:,:scout.base_width],actual[:,:scout.base_width])
        fit,val,test=records[:fit_end],records[val_start:val_end],records[test_start:]
        fex,vex,tex=[exposure_by_slot(frames,op,q,g,slots,last=last) for g in (fit,val,test)]
        history=receipts(frames,records,ticks,classes,last=last);f,v,e=history[:fit_end],history[val_start:val_end],history[test_start:]
        kw=dict(l2=l2);sel=qualified_choose(f,v,scout.base_width,slots,budget,classes,fex,vex,**kw)
        ungated=choose(f,v,scout.base_width,slots,budget,classes,**kw)
        base=list(range(scout.base_width));phases={}
        for phase,rr,ex in [('fit',fit,fex),('validation',val,vex),('test',test,tex)]:
            a,b=rr[0]['begin'],rr[-1]['end'];prefix=np.concatenate([np.arange(r['begin'],r['prefix_end']) if not last else np.array([r['prefix_end']-1]) for r in rr]);phases[phase]=dict(ticks=b-a,base_events=int(frames[a:b,:scout.base_width].sum()),sem_events=int(frames[a:b,scout.base_width:].sum()),prefix_sem_events=int(frames[prefix,scout.base_width:].sum()),opportunity_ticks=int(op[a:b].sum()),qualified_ticks=int(q[a:b].sum()),exposure={s:asdict(x) for s,x in ex.items()})
        scores={k:score(f+v,e,base+ss,classes,**kw) for k,ss in [('fixed',[]),('all',slots),('gated',sel['selected']),('ungated',ungated['selected'])]}
        output[name]=dict(phases=phases,selection=sel,ungated_selection=ungated['selected'],scores=scores,graph_unchanged=True,base_equal_actual=bool(np.array_equal(frames[:,:scout.base_width],actual[:,:scout.base_width])),diagnostic_only=name!='actual')
    return output

def corpus(row):
    p=ROOT/'results'/f"continuous08_{row['seed']}.npz"
    with np.load(p,allow_pickle=False) as z:
        m=json.loads(z['metadata'].item());s=m['summary'];records=[dict(r,prefix_end=r['end']-s['dwell']) for r in m['records']];sp=z['spikes'];chem=z['zone_state'];ticks=z['ticks']
    net=AdaptiveMesh(CFG,[e for e in wiring(3.) if e.target<52],adaptive=AdaptiveConfig(level1=11,level2=1,candidate_limit=512,selection='predictive',sketch_bins=2048,sem_release_power=.25,hierarchy=False,grow=False),stream_ids=('org',),start_tick=1)
    for r in row['candidate_graph'][0]:
        k=tuple(r['pair']);net.banks[0]['contacts'][0][k]=Engram(r['slot'],k,r['weight'],r['stability'],r['utility'])
    assert net.graph_digest()==row['results']['all_candidates']['digest']
    result=evaluate(net,sp,chem,ticks,records,row['fit'],row['fit']+row['validation'],6,4,l2=10.)
    assert result['actual']['phases']['test']['sem_events']==row['results']['all_candidates']['test_events']
    return dict(seed=row['seed'],ticks=len(ticks),candidates=len(row['candidate_graph'][0]),modes=result)

def motif(seed,condition):
    # Known graph, not growth experiment. Fit: normal; validation: impaired or
    # recovered; test: normal. A rare informative pair, frequent distractor.
    rng=np.random.default_rng(seed);a,b,c,d,e=map(int,rng.permutation(5));cfg=Config(zones=2,sources_per_zone=8,populations=12,refractory_ticks=0)
    net=AdaptiveMesh(cfg,[Edge(i,i,3.) for i in range(8)],adaptive=AdaptiveConfig(level1=3,level2=1,window1=5,sem_release_power=.25,hierarchy=False,grow=False),stream_ids=('org',),start_tick=1)
    for i,k in enumerate([(a,c),(b,c),(d,e)]):net.banks[0]['contacts'][0][k]=Engram(8+i,k)
    # Low release confined to earlier/later pair zones via SEM intervention is
    # not possible independently in real host; choose .4 release where BSSC
    # still propagates but SEM fails for 3-tick gaps (weight 1.65).
    for c0 in net.banks[0]['contacts'][0].values():c0.weight=1.65
    sp=[];ch=[];records=[]
    for phase in range(4):
        for y in rng.permutation([0]*20+[1]*20):
            fatigue=phase==1 and condition=='fatigue'
            state=np.array([[.70,.30,0],[.70,.30,0]]) if fatigue else np.array([[.95,.05,0],[.95,.05,0]])
            def tick(ids=()):
                x=np.zeros((2,8),dtype=np.uint8);x[0,list(ids)]=1;sp.append(x);ch.append(state.copy())
            begin=len(sp);tick([a if y==0 else b,d]);tick();tick();tick([c,e]);boundary=len(sp)
            tick();tick();end=len(sp)
            for _ in range(7):tick()
            records.append(dict(begin=begin,prefix_end=boundary,end=end,target=int(y)))
    sp,chem=np.stack(sp),np.stack(ch);ticks=np.arange(1,len(sp)+1)
    result=evaluate(net,sp,chem,ticks,records,40,80,2,1,last=True,interventions=False,test_start=120)
    recheck=evaluate(net,sp,chem,ticks,records,40,120,2,1,last=True,interventions=False,val_start=80,test_start=120)
    return dict(seed=seed,condition=condition,useful_slots=[8,9],modes=result,recheck=recheck,trajectory_ticks=len(ticks))

def job(item):
    kind,arg=item;torch.set_num_threads(1);r=corpus(arg) if kind=='corpus' else motif(*arg);print(kind,r['seed'],r.get('condition',''),{k:(v['selection']['selected'],len(v['selection']['deferred']),v['phases']['test']['sem_events']) for k,v in r['modes'].items()},flush=True);return r
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--motif-only',action='store_true');p.add_argument('--corpus-only',action='store_true');p.add_argument('--workers',type=int,default=3);a=p.parse_args();torch.set_num_threads(1)
    jobs=[]
    if not a.corpus_only:jobs.extend(('motif',(s,c)) for s in [719,823,929,1031,1151] for c in ['fatigue','recovered'])
    if not a.motif_only:jobs.extend(('corpus',r) for r in json.loads((ROOT/'results/corpus_credit_08.json').read_text())['runs'])
    with ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(job,jobs))
    (ROOT/'results'/('motif_09.json' if a.motif_only else 'corpus_09.json' if a.corpus_only else 'availability_09.json')).write_text(json.dumps({'runs':r},indent=2,allow_nan=False))
