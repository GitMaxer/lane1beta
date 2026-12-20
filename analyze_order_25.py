"""Equal twelve relation output ports; fixed heads across delay and sleep.
Order states are diagnostic binary features, not physical spike pulses.
"""
from capture_order_25 import SEEDS,ROOT,GROW,FIT,TEST,ProcessPoolExecutor,np,torch,json
from ziwago.scco.relational_order import OrderBank
from ziwago.scco.temporal_invariant import TemporalRelations
from ziwago.scco.state_retention import RecencyBank
from ziwago.scco.state_compilation import select_sources,receptor_reserve
from ziwago.scco.language_probe import fit_linear,metrics
from replay_integration_06 import act,CFG
from ziwago.scco.shadow_bridge import ShadowMesh
from analyze_compilation_24 import oracle
from dataclasses import asdict
import hashlib

H=96

def order_stream(s,r,ticks,freeze):
    m=OrderBank(s.shape[1],start_tick=int(ticks[0]),horizon=H,budget=6);out=[]
    for i,(t,x,q) in enumerate(zip(ticks,s,r)):
        if i==freeze:m.freeze()
        out.append(m.step(int(t),x,q))
    a=np.stack(out);idx=np.arange(len(s))[:,None];last=np.maximum.accumulate(np.where(s,idx,-1),axis=0);valid=(last>=0)&(idx-last<=H);q=np.take_along_axis(r,np.maximum(last,0),axis=0)
    expected=np.zeros_like(a)
    for k,(i,j) in enumerate(m.graph):
        ok=valid[:,i]&valid[:,j]&(q[:,i]*q[:,j]>=m.threshold);expected[freeze:,2*k]=(ok&(last[:,i]<last[:,j]))[freeze:];expected[freeze:,2*k+1]=(ok&(last[:,j]<last[:,i]))[freeze:]
    assert np.array_equal(a,expected)
    return a,m.graph,last,valid

def wide_stream(s,r,ticks,freeze):
    m=TemporalRelations(s.shape[1],start_tick=int(ticks[0]),bands=(5,12,36,H),budget=12);out=[]
    for i,(t,x,q) in enumerate(zip(ticks,s,r)):
        if i==freeze:m.freeze('wide')
        out.append(m.step(int(t),x,q))
    return np.stack(out),[asdict(c) for c in m.graph]

def extract(s,r,ticks,records,freeze):
    a,g,last,valid=order_stream(s,r,ticks,freeze);w,wg=wide_stream(s,r,ticks,freeze);end=records[:,1]-1;start=records[:,0];idx=np.arange(len(s))[:,None]
    ages=np.where(valid,1-(idx-last)/H,0.)
    rec=RecencyBank(s.shape[1],start_tick=int(ticks[0]),bands=(12,36,H));rb=np.stack([rec.step(int(t),x) for t,x in zip(ticks,s)])
    def history(e):
        v=s[max(0,e-H+1):e+1];return np.pad(v,((H-len(v),0),(0,0))).ravel()
    # Matched graph: directed pulse on newer event (ties excluded), retain any pulse over H ticks.
    pulse=np.zeros_like(a)
    for k,(i,j) in enumerate(g):
        pulse[:,2*k]=a[:,2*k]&s[:,j];pulse[:,2*k+1]=a[:,2*k+1]&s[:,i]
    matched=np.stack([pulse[max(0,e-H+1):e+1].any(0) for e in end])
    base=rb[end].reshape(len(end),-1);order=a[end];wide=np.stack([w[max(0,e-H+1):e+1].any(0) for e in end]);feat=dict(last=np.stack([s[e-11:e+1].ravel() for e in end]),bag=np.stack([s[b:e+1].sum(0) for b,e in zip(start,end)]),history=np.stack([history(e) for e in end]),recency=base,exact_age=ages[end],prior=np.stack([rb[b-1].ravel() if b else np.zeros(base.shape[1]) for b in start]),order=order,matched_pulse=matched,recency_matched=np.c_[base,matched],wide=wide,recency_order=np.c_[base,order],recency_wide=np.c_[base,wide]);return feat,dict(order=g,wide=wg),dict(base=s,order=a,wide=w,recency=rb,matched_pulse=pulse)

def head(x,y,lo,hi):
    a=torch.tensor(x,dtype=torch.float32);tr=a[lo:hi];mu=tr.mean(0);sd=tr.std(0,unbiased=False).clamp_min(.1);z=torch.cat((((a-mu)/sd).clamp(-8,8),torch.ones(len(a),1)),1);w=fit_linear(z[lo:hi],y[lo:hi],2,steps=150,l2=.1);return mu,sd,w

def predict(x,h):
    mu,sd,w=h;a=torch.tensor(x,dtype=torch.float32);return torch.cat((((a-mu)/sd).clamp(-8,8),torch.ones(len(a),1)),1)@w

def score(p,y):
    out=metrics(p,y);out['correct']=int((p.argmax(1)==torch.tensor(y)).sum());return out

def pair_fec(f,y,grow,e,v):
    # Greedy validation-only pair selection, with a fixed six-pair candidate budget.
    base=f['recency'];pairs=f['order'];chosen=[];remaining=list(range(pairs.shape[1]//2));attempts=0
    def features(ids):return np.c_[base,pairs[:,[j for i in ids for j in (2*i,2*i+1)]]]
    def val(ids):
        nonlocal attempts
        x=features(ids);p=predict(x,head(x,y,grow,v))[v:e];attempts+=1
        return -p.log_softmax(1)[torch.arange(e-v),torch.tensor(y[v:e])].numpy()
    old=val([]);history=[]
    while remaining:
        opts=[]
        for i in remaining:
            new=val(chosen+[i]);d=old-new
            if d.mean()>=.02 and (d>1e-6).sum()>=3:opts.append((float(d.mean()),i,new))
        if not opts:break
        gain,i,old=max(opts,key=lambda x:(x[0],-x[1]));chosen.append(i);remaining.remove(i);history.append(gain)
    return chosen,history,attempts,head(features(chosen),y,grow,e)

def evaluate(f,y,grow,fit,heads=None):
    e=grow+fit;v=grow+fit*2//3
    if heads is None:
        heads={k:head(x,y,grow,e) for k,x in f.items()};loss={}
        for k in ('recency','recency_order'):
            p=predict(f[k],head(f[k],y,grow,v))[v:e];loss[k]=-p.log_softmax(1)[torch.arange(e-v),torch.tensor(y[v:e])].numpy()
        d=loss['recency']-loss['recency_order'];heads['fec_choice']=bool(d.mean()>=.02 and (d>1e-6).sum()>=3);heads['fec_gain']=float(d.mean());heads['pair_ids'],heads['pair_gains'],heads['pair_attempts'],heads['pair_head']=pair_fec(f,y,grow,e,v)
    s={k:score(predict(x,heads[k])[e:],y[e:]) for k,x in f.items()};s['fec']=s['recency_order' if heads['fec_choice'] else 'recency'];pair_x=np.c_[f['recency'],f['order'][:,[j for i in heads['pair_ids'] for j in (2*i,2*i+1)]]];s['pair_fec']=score(predict(pair_x,heads['pair_head'])[e:],y[e:]);return s,heads

def analyze(seed,verify=False):
    torch.set_num_threads(1);out={};saved={};baseheads={};graphs0={};plans=None;prefix=None;features0={}
    for mode in ('immediate','sleep'):
        path=ROOT/'results'/f'order25_{seed}_{mode}.npz'
        with np.load(path,allow_pickle=False) as z:ticks,sp,ch,y,rec,cond,awake,rest=[z[k] for k in ('ticks','spikes','zone_state','labels','records','conditions','awake','rest_end')]
        freeze=int(rec[GROW-1,1]);n=int(rec[GROW+FIT-1,1]);assert np.all(np.diff(ticks)==1)
        if prefix is None:prefix=(sp[:n].copy(),ch[:n].copy(),ticks[:n].copy(),y.copy())
        else:assert all(np.array_equal(a,b) for a,b in zip(prefix,(sp[:n],ch[:n],ticks[:n],y)))
        qs=[act(t,z) for t,z in zip(ticks,ch)];rs=np.stack([q.release for q in qs]);plan=select_sources(sp[:freeze],rs[:freeze],52,mode='variance');src=np.array(plan.sources);raw=sp.reshape(len(sp),-1)[:,src];zones=src//64;qual=[receptor_reserve(q) for q in qs];es,pz=plan.wiring(64,64);mesh=ShadowMesh(CFG,es,stream_ids=('org',),start_tick=int(ticks[0]),population_zones=pz);comp=np.stack([mesh.step(x[:,None,:],q,stream_ids=('org',)).activity[0,:52] for x,q in zip(sp,qual)]);assert np.array_equal(comp,oracle(raw,qual,zones));streams={'zone':(sp.reshape(len(sp),-1),rs.repeat(64,axis=1)),'raw52':(raw,rs[:,zones]),'reserve52':(comp,rs[:,zones])};result={};arrays={};graphs={}
        if plans is None:plans=plan.sources
        else:assert plans==plan.sources
        for k,(s,r) in streams.items():
            f,g,a=extract(s,r**.25,ticks,rec,freeze);graphs[k]=g;arrays.update({k+'_'+v:x for v,x in a.items()})
            if mode=='immediate':features0[k]={v:x[:GROW+FIT].copy() for v,x in f.items()}
            else:assert all(np.array_equal(x[:GROW+FIT],features0[k][v]) for v,x in f.items())
            scores,h=evaluate(f,y,GROW,FIT,baseheads.get(k));baseheads[k]=h;result[k]=dict(scores=scores,fec_choice=h['fec_choice'],fec_gain=h['fec_gain'],pair_ids=h['pair_ids'],pair_gains=h['pair_gains'],pair_attempts=h['pair_attempts'],active_order=int(a['order'][rec[GROW+FIT:,1]-1].sum()),active_wide=int(a['wide'][int(rest):].sum()))
        if mode=='immediate':graphs0=graphs
        else:assert graphs==graphs0
        digest=hashlib.sha256(json.dumps(graphs,sort_keys=True).encode()).hexdigest();dst=path.with_name(path.stem+'_shadow.npz')
        if verify:
            with np.load(dst,allow_pickle=False) as z:
                assert z['graph_digest'].item()==digest and all(np.array_equal(z[k],v) for k,v in arrays.items())
        else:np.savez_compressed(dst,**arrays,graph_digest=digest)
        out[mode]=dict(ticks=len(ticks),awake=int(awake.sum()),test_awake=int(awake[GROW+FIT:].sum()),test_n=TEST,test_counts=np.bincount(y[GROW+FIT:],minlength=2).tolist(),majority=int((y[GROW+FIT:]==np.bincount(y[GROW:GROW+FIT],minlength=2).argmax()).sum()),scores=result,graphs=graphs,graph_digest=digest,transfer=dict(inputs=int(raw[int(rest):].sum()),same_tick=int((raw[int(rest):]&comp[int(rest):]).sum()),outputs=int(comp[int(rest):].sum()),without_current_source=int((comp[int(rest):]&(1-raw[int(rest):])).sum())),frames_checked=len(ticks)*3,arrays=len(arrays));print(seed,mode,{k:{v:q['correct'] for v,q in a['scores'].items()} for k,a in result.items()},flush=True)
    return dict(seed=seed,branches=out,sources=plans)

def controlled(seed):
    torch.set_num_threads(1);rng=np.random.default_rng(seed);g,f,t=40,40,40;rows=[];rec=[];y=[]
    for i in range(g+f+t):
        label=int(rng.integers(2));gap=int(rng.choice([2,10] if i<g+f else [20,36,60]));b=len(rows);x=np.zeros((gap+15,8),np.uint8);x[1,label]=1;x[1+gap,1-label]=1;x[-1,2]=1
        if rng.random()<.5:x[int(rng.integers(2,len(x)-1)),int(rng.integers(3,8))]=1
        rows.extend(x);rec.append((b,len(rows)));y.append(label)
    s=np.stack(rows);r=np.ones_like(s,dtype=float);ticks=np.arange(len(s));y=np.array(y);rec=np.array(rec);feat,graph,a=extract(s,r,ticks,rec,int(rec[g-1,1]));scores,h=evaluate(feat,y,g,f);return dict(seed=seed,scores=scores,graph=graph,frames=len(s),fec_choice=h['fec_choice'],fec_gain=h['fec_gain'],pair_ids=h['pair_ids'],pair_gains=h['pair_gains'],pair_attempts=h['pair_attempts'])
if __name__=='__main__':
    import sys
    if '--controlled' in sys.argv:
        r=[controlled(s) for s in (5701,5801,5903)];(ROOT/'results'/'controlled_25.json').write_text(json.dumps(dict(runs=r),indent=2,allow_nan=False));print([{k:v['correct'] for k,v in x['scores'].items()} for x in r])
    else:
        from functools import partial
        verify='--verify' in sys.argv
        with ProcessPoolExecutor(max_workers=3) as p:r=list(p.map(partial(analyze,verify=verify),SEEDS))
        path=ROOT/'results'/'relational_25.json'
        if verify:
            assert json.loads(json.dumps(dict(runs=r),allow_nan=False))==json.loads(path.read_text())
            (ROOT/'results'/'verify_25.json').write_text(json.dumps(dict(exact=True,frames=sum(b['ticks']*b['arrays'] for x in r for b in x['branches'].values()),order_oracle_frames=sum(b['frames_checked'] for x in r for b in x['branches'].values()),compiler_oracle_frames=sum(b['ticks'] for x in r for b in x['branches'].values())),indent=2))
        else:path.write_text(json.dumps(dict(runs=r),indent=2,allow_nan=False))
