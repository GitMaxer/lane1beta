"""Frozen graph, one fit-only diagnostic head across unseen test delays."""
from run_invariant_23 import *
from replay_integration_06 import CFG,wiring,act
from ziwago.scco.core import Edge
from ziwago.scco.shadow_bridge import ShadowMesh
from ziwago.scco.state_retention import RecencyBank
from ziwago.scco.temporal_invariant import TemporalRelations
from ziwago.scco.language_probe import fit_linear,metrics
from dataclasses import asdict
import hashlib

MODES=('short','wide','multi')

def relations(s,release,ticks,freeze,mode,budget=12):
    m=TemporalRelations(s.shape[1],start_tick=int(ticks[0]),budget=budget)
    frames=[]
    for i,(t,x,r) in enumerate(zip(ticks,s,release)):
        if i==freeze:m.freeze(mode)
        frames.append(m.step(int(t),x,r))
    graph=[asdict(c) for c in m.graph]
    return np.stack(frames),graph

def evaluate(x,y,conditions):
    a=torch.tensor(x,dtype=torch.float32);tr=a[GROW:GROW+FIT];mu=tr.mean(0);sd=tr.std(0,unbiased=False).clamp_min(.1)
    z=torch.cat((((a-mu)/sd).clamp(-8,8),torch.ones(len(a),1)),1)
    w=fit_linear(z[GROW:GROW+FIT],y[GROW:GROW+FIT],3,steps=150,l2=.1);p=z[GROW+FIT:]@w;t=y[GROW+FIT:];cond=conditions[GROW+FIT:]
    out=metrics(p,t);out['correct']=int((p.argmax(1)==torch.tensor(t)).sum());out['by_gap']={str(g):metrics(p[cond[:,0]==g],t[cond[:,0]==g]) for g in np.unique(cond[:,0])};out['by_noise']={str(n):metrics(p[cond[:,1]==n],t[cond[:,1]==n]) for n in np.unique(cond[:,1])};return out

def analyze(seed,verify=False):
    torch.set_num_threads(1);path=ROOT/'results'/f'invariant23_{seed}.npz'
    with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
    ticks,sp,ch,y,rec,cond=[data[k] for k in ('ticks','spikes','zone_state','labels','records','conditions')];freeze=int(rec[GROW-1,1]);start=int(ticks[0]);zone=sp.reshape(len(sp),-1)
    # Fit-only in the growth period, no labels. Exactly 52 unique sources.
    v=zone[:freeze].mean(0);rank=np.argsort(-(v*(1-v)),kind='stable')[:52];src=sorted(rank.tolist());pzones=np.r_[np.array(src)//64,np.arange(12)%3]
    alias=ShadowMesh(CFG,[e for e in wiring(3.) if e.target<52],stream_ids=('org',),start_tick=start)
    unique=ShadowMesh(CFG,[Edge(s,j,3.) for j,s in enumerate(src)],stream_ids=('org',),start_tick=start,population_zones=pzones)
    frames={'alias':[],'unique':[]};release=[]
    for t,s,z in zip(ticks,sp,ch):
        q=act(t,z);release.append(q.release**.25)
        for k,m in [('alias',alias),('unique',unique)]:frames[k].append(m.step(s[:,None,:],q,stream_ids=('org',)).activity[0,:52].copy())
    streams={'zone':zone,**{k:np.stack(a) for k,a in frames.items()}};r=np.stack(release);rz={'zone':np.repeat(r,64,axis=1),'alias':r[:,np.arange(52)%3],'unique':r[:,np.array(src)//64]}
    scores={};graphs={};arrays={};events={}
    for k,s in streams.items():
        bank=RecencyBank(s.shape[1],start_tick=start);a=np.stack([bank.step(int(t),x) for t,x in zip(ticks,s)]);arrays[k+'_recency']=a;arrays[k+'_base']=s
        features=np.stack([a[e-1].reshape(-1) for _,e in rec]);prior=np.stack([a[b-1].reshape(-1) if b else np.zeros(a.shape[1]*a.shape[2],np.uint8) for b,e in rec]);last=np.stack([s[e-12:e].reshape(-1) for _,e in rec]);scores[k]={'last':evaluate(last,y,cond),'recency':evaluate(features,y,cond),'prior':evaluate(prior,y,cond)};graphs[k]={};events[k]={}
        for mode in MODES:
            b,g=relations(s,rz[k],ticks,freeze,mode);arrays[k+'_'+mode]=b;graphs[k][mode]=g
            # Output only at the final 12 ticks, no current episode reset.
            feat=np.stack([b[e-12:e].any(0) for _,e in rec]);events[k][mode]=int(sum(b[e-12:e].sum() for _,e in rec[GROW+FIT:]));scores[k][mode+'_only']=evaluate(feat,y,cond);scores[k][mode+'_plus']=evaluate(np.concatenate([features,feat],axis=1),y,cond)
    gp=json.dumps(graphs,sort_keys=True);digest=hashlib.sha256(gp.encode()).hexdigest();p=path.with_name(path.stem+'_shadow.npz')
    if verify:
        with np.load(p,allow_pickle=False) as z:
            for k,v in arrays.items():assert np.array_equal(v,z[k]),(seed,k)
            assert z['graph_digest'].item()==digest
    else:np.savez_compressed(p,**arrays,graph_digest=digest)
    out=dict(seed=seed,ticks=len(ticks),awake=int(data['awake'].sum()),transitions=json.loads(data['transitions'].item()),sources=src,graphs=graphs,graph_digest=digest,scores=scores,test_events=events,class_counts=np.bincount(y[GROW+FIT:],minlength=3).tolist(),train_class_counts=np.bincount(y[GROW:GROW+FIT],minlength=3).tolist(),test_gaps={str(g):int((cond[GROW+FIT:,0]==g).sum()) for g in np.unique(cond[GROW+FIT:,0])},arrays=len(arrays))
    print(seed,'scores',{k:{n:v['correct'] for n,v in q.items()} for k,q in scores.items()},'events',events,flush=True);return out

if __name__=='__main__':
    import argparse
    from functools import partial
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');args=p.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:r=list(pool.map(partial(analyze,verify=args.verify),SEEDS))
    (ROOT/'results'/('verify_23.json' if args.verify else 'invariant_23.json')).write_text(json.dumps(dict(runs=r),indent=2,allow_nan=False))
