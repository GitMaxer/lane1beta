"""Controlled interventions and live physical pilot; only executed actions reveal rewards.
Training exploration is iid uniform; validation uses IPS at known propensity .5.
Test arms have matched exogenous draws, distinct worlds and committed actions.
"""
import argparse,json,copy
from pathlib import Path
from itertools import combinations
import numpy as np
from ziwago.scco.action_genesis import Trace,ActionGenesis,ValueHead,DoorWorld,ips
ROOT=Path(__file__).resolve().parent

MODES=('guided','strict','frequency','association','shuffled','random','recency','exact_age','combined','fec','table','random_action')

def features(rec,age,z,plans):
    out={'recency':np.asarray(rec),'exact_age':np.asarray(age)}
    for k,ids in plans.items():out[k]=np.pad(np.asarray(z)[:,list(ids)],((0,0),(0,6-len(ids))))
    out['combined']=np.c_[out['recency'],out['strict']]
    return out

def train(rec,age,z,actions,rewards,pairs,split,seed,bank):
    g,f,v=split;plans,audit=bank.freeze(seed);fs=features(rec,age,z,plans);heads={k:ValueHead(x[g:f],actions[g:f],rewards[g:f]) for k,x in fs.items()}
    va={k:ips(h.action(fs[k][f:v]),actions[f:v],rewards[f:v]) for k,h in heads.items()};admit=bool(plans['strict'] and va['combined']>=va['recency']+.05)
    return plans,audit,heads,va,admit

def choose(mode,rec,age,z,plans,heads,admit):
    if mode=='fec':mode='combined' if admit else 'recency'
    x=features([rec],[age],[z],plans)[mode];return int(heads[mode].action(x)[0])

def table_fit(k,a,r):
    sums=np.ones((2,2));n=np.ones((2,2))*2
    for s,b,y in zip(k,a,r):sums[s,b]+=y;n[s,b]+=1
    return (sums/n).argmax(1)

def controlled(seed,null=False):
    rng=np.random.default_rng(seed);g,f,v,n=240,400,520,640;states=rng.integers(2,size=n);u=rng.random(n);acts=rng.integers(2,size=v);pairs=list(combinations(range(12),2));tr=Trace(12);bank=ActionGenesis(pairs,capacity=g);world=DoorWorld(states[:v],u[:v],null=null);rec=[];age=[];zs=[];rewards=[];rows=[];tick=0
    # Independent frequent distractors; same input event composition except timing.
    for i,k in enumerate(states):
        gap=int(rng.choice([2,10] if i<v else [20,36,60]));x=np.zeros((gap+20,12),np.uint8);x[1,k]=1;x[1+gap,1-k]=1;x[-1,2]=1
        for j in range(3,12):x[rng.choice(np.arange(2,len(x)-1),size=4,replace=False),j]=1
        rows.append(x)
    def sense(t,x):
        for row in x:t.step(t.next_tick,row,np.ones(12))
        return (*t.features(),t.order(pairs))
    for i in range(v):
        r,h,z=sense(tr,rows[i]);a=int(acts[i]);t=tr.next_tick-1
        if i<g:bank.commit(i,t,a,z)
        o=world.act(i,a,t+1)
        if i<g:bank.resolve(o)
        rec.append(r);age.append(h);zs.append(z);rewards.append(o.reward)
    rec,age,zs,rewards=map(np.asarray,(rec,age,zs,rewards));plans,audit,heads,va,admit=train(rec,age,zs,acts,rewards,pairs,(g,f,v),seed,bank);tab=table_fit(states[g:f],acts[g:f],rewards[g:f]);test={};random=np.random.default_rng(seed+333).integers(2,size=n-v)
    # In the controlled arm feedback is not a new input, so sensory features
    # are identical across action worlds and can be evaluated once.
    tr2=tr.copy();trr=[];trh=[];trz=[];trt=[]
    for x in rows[v:]:
        r,h,z=sense(tr2,x);trr.append(r);trh.append(h);trz.append(z);trt.append(tr2.next_tick)
    tf=features(trr,trh,trz,plans)
    for reverse in (False,True):
        for mode in MODES:
            w=DoorWorld(states[v:],u[v:],null=null,reverse=reverse);rout=[]
            key=('combined' if admit else 'recency') if mode=='fec' else mode
            aout=tab[states[v:]].tolist() if mode=='table' else random.tolist() if mode=='random_action' else heads[key].action(tf[key]).tolist()
            for i,a in enumerate(aout):
                o=w.act(i,a,trt[i]);rout.append(o.reward)
            test[('reverse_' if reverse else '')+mode]=dict(n=n-v,reward=int(sum(rout)),optimal=int((np.array(aout)==(states[v:]^int(reverse))).sum()) if not null else None,actions=aout,rewards=rout)
    return dict(seed=seed,null=null,ticks=sum(map(len,rows)),growth=g,fit=f-g,validation=v-f,test_n=n-v,exploration_rewards=int(rewards.sum()),audit=audit,validation_ips=va,fec_admitted=admit,table=tab.tolist(),test=test)


def physical(seed):
    from run_state_coupled_21 import make,ROUTE,torch,F,differences
    from replay_integration_06 import act
    torch.set_num_threads(1);c=make(seed);c.learning_enabled=False;c.life.learning_enabled=False;c.life.training_active=False;c.scco_metabolic_mode='calcium'
    warm,g,f,v,n=12,92,140,164,188
    rng=np.random.default_rng(seed+351);tg=torch.Generator().manual_seed(seed+99);states=rng.integers(2,size=n);u=rng.random(n);actions=rng.integers(2,size=v);base=torch.zeros(5,64)
    for i in range(3):base[i,i*20:(i+1)*20]=torch.rand(20,generator=tg)+.5
    base[3,::2]=1;base[4,1::2]=1;base=F.normalize(base,dim=1);xs=[];gaps=[]
    for i,k in enumerate(states):
        a,b,d=[F.normalize((x+.015*torch.randn(64,generator=tg)).clamp_min(0),dim=0) for x in base[:3]];gap=int(rng.choice([0,12] if i<v else [12,24]));gaps.append(gap);noise=F.normalize(torch.rand(64,generator=tg),dim=0) if rng.integers(2) else torch.zeros(64)
        xs.append(([a,b] if k==0 else [b,a],d,noise,gap))
    trace=None;sp=[];chem=[];ticks=[];phase=[];records=[];ep_actions=[];ep_rewards=[];awake=[];feedback_end=[];rec=[];age=[];zs=[];pairs=None;bank=None;world=DoorWorld(states[:v],u[:v]);phasecodes={'awake':0,'nrem':1,'rem':2}
    def tick(cue):
        nonlocal trace
        out=c.life.tick(c,cue,route_lock_ids=ROUTE);frames=out.zone_event_frames;assert len(frames)==1
        fr=frames[0];t=int(fr.tick_id);s=fr.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8);ch=fr.chemistry.zone_state.cpu().numpy().copy();r=act(t,ch).release.repeat(64)**.25
        if trace is None:trace=Trace(192,start_tick=t)
        trace.step(t,s.ravel(),r);sp.append(s);chem.append(ch);ticks.append(t);phase.append(phasecodes.get(str(c.chemistry.phase).lower(),3))
    def sense(i):
        b=len(ticks);ab,d,noise,gap=xs[i]
        for cue,duration in ((ab[0],12),(noise,gap),(ab[1],12),(d,12)):
            for _ in range(duration):tick(cue)
        e=len(ticks);records.append((b,e));awake.append(all(p==0 for p in phase[b:e]));r,h=trace.features();return r,h,trace.order(pairs) if pairs is not None else None
    def feedback(o):
        ep_actions.append(o.action);ep_rewards.append(o.reward)
        for _ in range(4):tick(base[3+o.reward])
        feedback_end.append(len(ticks))
    for i in range(v):
        r,h,z=sense(i);a=int(actions[i]);t=trace.next_tick-1
        if warm<=i<g:bank.commit(i,t,a,z)
        o=world.act(i,a,t+1)
        if warm<=i<g:bank.resolve(o)
        feedback(o);rec.append(r);age.append(h)
        if i>=warm:zs.append(z)
        if i==warm-1:
            # Unsupervised variance of exact age on warmup only; 8 source ids/zone.
            var=np.asarray(age).var(0);src=[]
            for j in range(3):src.extend(sorted(sorted(range(j*64,(j+1)*64),key=lambda q:(-var[q],q))[:8]))
            pairs=list(combinations(src,2));bank=ActionGenesis(pairs,capacity=g-warm)
        if i%40==39:print('physical',seed,'explore',i+1,'ticks',len(ticks),'phase',c.chemistry.phase,flush=True)
    z=np.asarray(zs);r=np.asarray(rec)[warm:];h=np.asarray(age)[warm:];a=actions[warm:];y=np.asarray(ep_rewards)[warm:];plans,audit,heads,va,admit=train(r,h,z,a,y,pairs,(g-warm,f-warm,v-warm),seed,bank)
    origin=c.export_runtime_state();t0=trace.copy();prefix=[list(q) for q in (sp,chem,ticks,phase,records,ep_actions,ep_rewards,awake,feedback_end)];test={};physical_ticks=len(ticks);restores=0
    np.savez_compressed(ROOT/'results'/f'action35_{seed}_train.npz',spikes=np.asarray(sp),zone_state=np.asarray(chem),ticks=ticks,phase=phase,records=records,actions=ep_actions,rewards=ep_rewards,states=states[:v],awake=awake,feedback_end=feedback_end,source_ids=src,pairs=pairs,z=z,recency=r,ages=h,uniforms=u[:v],gaps=gaps[:v])
    # Compare committed action feedback trajectories from a shared checkpoint.
    for mode in ('strict','recency','fec','random_action'):
        c.load_runtime_state(origin,remove_missing_attributes=True);assert differences(origin,c.export_runtime_state())==[];restores+=1;trace=t0.copy();sp,chem,ticks,phase,records,ep_actions,ep_rewards,awake,feedback_end=[q.copy() for q in prefix];w=DoorWorld(states[v:],u[v:]);ra=np.random.default_rng(seed+333).integers(2,size=n-v);test_z=[];test_r=[];test_h=[]
        for i in range(v,n):
            r,h,z=sense(i);test_z.append(z);test_r.append(r);test_h.append(h);a=int(ra[i-v]) if mode=='random_action' else choose(mode,r,h,z,plans,heads,admit);o=w.act(i-v,a,trace.next_tick);feedback(o)
        st=len(prefix[2]);physical_ticks+=len(ticks)-st;test[mode]=dict(n=n-v,reward=int(sum(ep_rewards[v:])),optimal=int((np.array(ep_actions[v:])==states[v:]).sum()),awake=int(sum(awake[v:])),ticks=len(ticks)-st,phase_counts=np.bincount(phase[st:],minlength=4).tolist(),actions=ep_actions[v:],rewards=ep_rewards[v:]);print('physical',seed,mode,test[mode],flush=True)
        # Only suffix is stored; indices relative to suffix, ticks are absolute.
        np.savez_compressed(ROOT/'results'/f'action35_{seed}_{mode}.npz',spikes=np.asarray(sp[st:]),zone_state=np.asarray(chem[st:]),ticks=ticks[st:],phase=phase[st:],records=np.array(records[v:])-st,actions=ep_actions[v:],rewards=ep_rewards[v:],states=states[v:],awake=awake[v:],feedback_end=np.asarray(feedback_end[v:])-st,z=np.asarray(test_z),recency=np.asarray(test_r),ages=np.asarray(test_h),uniforms=u[v:],gaps=gaps[v:])
    return dict(seed=seed,warmup=warm,growth=g-warm,fit=f-g,validation=v-f,train_ticks=len(prefix[2]),train_awake=int(sum(prefix[7])),train_phase_counts=np.bincount(prefix[3],minlength=4).tolist(),physical_ticks=physical_ticks,restores=restores,source_ids=src,audit=audit,validation_ips=va,fec_admitted=admit,test=test)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['controlled','physical']);a=p.parse_args()
    if a.mode=='controlled':
        out={k:[controlled(s,k=='null') for s in (3501,3503,3511,3517,3527)] for k in ('signal','null')}
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=2) as pool:out=list(pool.map(physical,[10103,10211]))
    (ROOT/'results'/f'action_{a.mode}_35.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    if a.mode=='controlled':
        for k,runs in out.items():print(k,[(r['seed'],r['audit']['selected']['strict'],r['fec_admitted']) for r in runs]);print({m:(sum(r['test'][m]['reward'] for r in runs),sum(r['test'][m]['optimal'] or 0 for r in runs)) for m in MODES})
