"""Post-hoc expression diagnostic; no head retraining or policy changes."""
from analyze_invariant_23 import *

def diagnose(seed):
    p=ROOT/'results'/f'invariant23_{seed}.npz'
    with np.load(p,allow_pickle=False) as z:d={k:z[k] for k in z.files}
    with np.load(p.with_name(p.stem+'_shadow.npz'),allow_pickle=False) as z:a={k:z[k] for k in z.files}
    m=next(x for x in json.loads((ROOT/'results'/'invariant_23.json').read_text())['runs'] if x['seed']==seed);ticks,rec,ch=d['ticks'],d['records'],d['zone_state'];n=len(ticks);idx=np.arange(n);r=np.stack([act(t,z).release for t,z in zip(ticks,ch)]);src=np.array(m['sources']);rz={'zone':np.repeat(r**.25,64,axis=1),'alias':r[:,np.arange(52)%3]**.25,'unique':r[:,src//64]**.25};phases={'growth':slice(0,int(rec[GROW-1,1])),'fit':slice(int(rec[GROW-1,1]),int(rec[GROW+FIT-1,1])),'test':slice(int(rec[GROW+FIT-1,1]),n)};test=np.zeros(n,bool)
    for b,e in rec[GROW+FIT:]:test[e-12:e]=True
    result={}
    for k in rz:
        s=a[k+'_base'];last=np.maximum.accumulate(np.where(s,idx[:,None],-1),axis=0);last=np.vstack([np.full((1,s.shape[1]),-1),last[:-1]]);g=m['graphs'][k]['multi'];raw=qualified=target=0;ages=np.zeros(4,dtype=int)
        for c in g:
            u,v=c['source'],c['target'];prev=last[:,u];age=idx-prev;target+=int((test&s[:,v].astype(bool)).sum());opp=test&(prev>=0)&(age>0)&(age<=72)&s[:,v].astype(bool);q=opp&(rz[k][np.maximum(prev,0),u]*rz[k][:,v]>=.18);raw+=int(opp.sum());qualified+=int(q.sum());ages+=np.bincount(np.searchsorted([5,12,36,72],age[q],side='left'),minlength=4)
        assert qualified==int(a[k+'_multi'][test].sum());result[k]=dict(graph=len(g),target_visits=target,raw_opportunities=raw,qualified=qualified,qualified_by_age=ages.tolist(),spikes_by_stage={name:int(s[sl].sum()) for name,sl in phases.items()},active_rate_by_stage={name:float(s[sl].mean()) for name,sl in phases.items()})
    return dict(seed=seed,release_by_stage={k:float(r[sl].mean()) for k,sl in phases.items()},streams=result)
if __name__=='__main__':
    runs=[diagnose(s) for s in SEEDS];(ROOT/'results'/'diagnostic_23.json').write_text(json.dumps(dict(runs=runs),indent=2));print(json.dumps(runs,indent=2))
