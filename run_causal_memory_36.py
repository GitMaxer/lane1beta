"""Matched A/B/A environments, frozen sensory representation and online reward memory.
Each strategy acts in its own world; only actual outcomes supplied to the learner.
"""
import argparse,json
from collections import deque
from pathlib import Path
import numpy as np
from ziwago.scco.causal_memory import ContextMemory,Profile
from ziwago.scco.action_genesis import ActionOutcome,Trace,ValueHead
ROOT=Path(__file__).resolve().parent
MODES=('frozen','reset','memory','sliding')
class World:
    def __init__(self,states,uniforms,regimes,kind='reverse'):
        self.states=states;self.u=uniforms;self.regimes=regimes;self.kind=kind;self.next=0
    def optimal(self,i):
        x=int(self.states[i]);b=int(self.regimes[i]);return x^b if self.kind=='reverse' else (0 if b else x) if self.kind=='constant' else x
    def act(self,i,a,t):
        assert i==self.next and a in (0,1);self.next+=1
        p=.5 if self.kind=='null' and self.regimes[i] else .9 if a==self.optimal(i) else .1
        return ActionOutcome(i,t,a,int(self.u[i]<p))
class Policy:
    def __init__(self,mode,initial,rows,seed):
        self.mode=mode;self.initial=initial;self.rng=np.random.default_rng(seed);self.spent=0;self.recent=deque(rows[-48:],maxlen=48);self.memory=ContextMemory(initial,seed,capacity=2 if mode=='memory' else 1) if mode in ('memory','reset') else None
    def choose(self,i,t,x):
        if self.memory:return self.memory.decide(i,t,x)
        if self.mode=='frozen':return self.initial.action(x)
        if self.spent<96 and self.rng.random()<.25:self.spent+=1;return int(self.rng.integers(2))
        return Profile.fit(self.recent).action(x)
    def resolve(self,x,o):
        if self.memory:self.memory.resolve(o)
        elif self.mode=='sliding':self.recent.append((x,o.action,o.reward))
    def summary(self):
        return dict(probes=self.memory.spent if self.memory else self.spent,events=self.memory.events if self.memory else [],profiles=[p.means for p in self.memory.profiles] if self.memory else [],initial_preserved=self.memory.profiles[0]==self.initial if self.memory else None)
def report(rows,bounds,policy,kind):
    phases=[]
    for lo,hi in zip(bounds,bounds[1:]):
        rr=rows[lo:hi];phases.append(dict(n=len(rr),reward=sum(q['reward'] for q in rr),optimal=sum(q['optimal'] for q in rr),awake=sum(q['awake'] for q in rr),first24_reward=sum(q['reward'] for q in rr[:24]),first24_optimal=sum(q['optimal'] for q in rr[:24])))
    return dict(**policy.summary(),phases=phases,rows=rows)
def controlled(seed,kind='reverse',noise=.1):
    rng=np.random.default_rng(seed);n0=96;bounds=[0,80,200,320];n=bounds[-1];states=rng.integers(2,size=n0+n);u=rng.random(n0+n);reg=np.zeros(n0+n,int)
    if kind!='stable':reg[n0+80:n0+200]=1
    # Encode states into actual binary streams, then extract order using Trace.
    tr=Trace(4);proxy=[];ticks=0
    for i,k in enumerate(states):
        k=int(k)^int(rng.random()<noise);gap=int(rng.choice([2,10,20,36,60]));x=np.zeros((gap+4,4),np.uint8);x[0,k]=1;x[gap,1-k]=1;x[-1,2]=1
        for row in x:tr.step(tr.next_tick,row,np.ones(4))
        proxy.append(int(tr.order([(0,1)])[0]<0));ticks+=len(x)
    w=World(states[:n0],u[:n0],reg[:n0]);cal=[]
    for i,x in enumerate(proxy[:n0]):
        a=int(rng.integers(2));o=w.act(i,a,i*2+1);cal.append((x,a,o.reward))
    initial=Profile.fit(cal);out={}
    for mode in MODES:
        p=Policy(mode,initial,cal,seed+21);w=World(states[n0:],u[n0:],reg[n0:],kind);rows=[]
        for i,x in enumerate(proxy[n0:]):
            a=p.choose(i,i*2,x);o=w.act(i,a,i*2+1);p.resolve(x,o);rows.append(dict(proxy=x,action=a,reward=o.reward,optimal=int(a==w.optimal(i)),awake=1))
        out[mode]=report(rows,bounds,p,kind)
    return dict(seed=seed,kind=kind,noise=noise,ticks=ticks,initial=initial.means,bounds=bounds,test=out)

def physical(seed):
    from run_state_coupled_21 import make,ROUTE,torch,F,differences
    from replay_integration_06 import act
    torch.set_num_threads(1);c=make(seed);c.learning_enabled=False;c.life.learning_enabled=False;c.life.training_active=False;c.scco_metabolic_mode='calcium'
    fit,cal=64,48;v=fit+cal;bounds=[0,24,72,120];n=v+bounds[-1];rng=np.random.default_rng(seed+36);tg=torch.Generator().manual_seed(seed+99);states=rng.integers(2,size=n);u=rng.random(n);actions=rng.integers(2,size=v);reg=np.zeros(n,int);reg[v+24:v+72]=1
    base=torch.zeros(5,64)
    for j in range(3):base[j,j*20:(j+1)*20]=torch.rand(20,generator=tg)+.5
    base[3,::2]=1;base[4,1::2]=1;base=F.normalize(base,dim=1);xs=[]
    for i,k in enumerate(states):
        a,b,d=[F.normalize((x+.015*torch.randn(64,generator=tg)).clamp_min(0),dim=0) for x in base[:3]];gap=int(rng.choice([0,12] if i<v else [12,24]));noise=F.normalize(torch.rand(64,generator=tg),dim=0) if rng.integers(2) else torch.zeros(64);xs.append(([a,b] if k==0 else [b,a],d,noise,gap))
    trace=None;sp=[];chem=[];ticks=[];phase=[];records=[];feedback_end=[];phasecodes={'awake':0,'nrem':1,'rem':2}
    def tick(cue):
        nonlocal trace
        out=c.life.tick(c,cue,route_lock_ids=ROUTE);fr=out.zone_event_frames[0];t=int(fr.tick_id);s=fr.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8);ch=fr.chemistry.zone_state.cpu().numpy().copy();r=act(t,ch).release.repeat(64)**.25
        if trace is None:trace=Trace(192,start_tick=t)
        trace.step(t,s.ravel(),r);sp.append(s);chem.append(ch);ticks.append(t);phase.append(phasecodes.get(str(c.chemistry.phase).lower(),3))
    def sense(i):
        b=len(ticks);ab,d,noise,gap=xs[i]
        for cue,duration in ((ab[0],12),(noise,gap),(ab[1],12),(d,12)):
            for _ in range(duration):tick(cue)
        e=len(ticks);records.append((b,e));return trace.features()[0],int(all(p==0 for p in phase[b:e]))
    def feedback(o):
        for _ in range(4):tick(base[3+o.reward])
        feedback_end.append(len(ticks))
    w=World(states[:v],u[:v],reg[:v]);feat=[];rewards=[];awake=[];calrows=[]
    for i in range(v):
        r,aw=sense(i);a=int(actions[i]);o=w.act(i,a,trace.next_tick);feedback(o);feat.append(r);rewards.append(o.reward);awake.append(aw)
        if i==fit-1:head=ValueHead(np.asarray(feat),actions[:fit],np.asarray(rewards))
        if i>=fit:calrows.append((int(head.action(r)[0]),a,o.reward))
        if i%32==31:print(seed,'train',i+1,len(ticks),c.chemistry.phase,flush=True)
    initial=Profile.fit(calrows);origin=c.export_runtime_state();tr0=trace.copy();prefix=[list(q) for q in (sp,chem,ticks,phase,records,feedback_end)];total=len(ticks);out={};restores=0
    np.savez_compressed(ROOT/'results'/f'causal36_{seed}_train.npz',spikes=sp,zone_state=chem,ticks=ticks,phase=phase,records=records,feedback_end=feedback_end,features=feat,actions=actions,rewards=rewards,awake=awake,states=states[:v],uniforms=u[:v],proxy=[q[0] for q in calrows])
    for mode in MODES:
        c.load_runtime_state(origin,remove_missing_attributes=True);assert differences(origin,c.export_runtime_state())==[];restores+=1;trace=tr0.copy();sp,chem,ticks,phase,records,feedback_end=[q.copy() for q in prefix];p=Policy(mode,initial,calrows,seed+21);w=World(states[v:],u[v:],reg[v:]);rows=[];fs=[]
        for j in range(n-v):
            r,aw=sense(v+j);x=int(head.action(r)[0]);a=p.choose(j,trace.next_tick-1,x);o=w.act(j,a,trace.next_tick);p.resolve(x,o);feedback(o);fs.append(r);rows.append(dict(proxy=x,action=a,reward=o.reward,optimal=int(a==w.optimal(j)),awake=aw));
            if j%40==39:print(seed,mode,j+1,c.chemistry.phase,flush=True)
        st=len(prefix[2]);total+=len(ticks)-st;out[mode]=report(rows,bounds,p,'reverse');out[mode]['ticks']=len(ticks)-st;out[mode]['phase_counts']=np.bincount(phase[st:],minlength=4).tolist()
        np.savez_compressed(ROOT/'results'/f'causal36_{seed}_{mode}.npz',spikes=sp[st:],zone_state=chem[st:],ticks=ticks[st:],phase=phase[st:],records=np.asarray(records[v:])-st,feedback_end=np.asarray(feedback_end[v:])-st,features=fs,states=states[v:],regimes=reg[v:],uniforms=u[v:])
    return dict(seed=seed,initial=initial.means,calibration=calrows,train_awake=sum(awake),train_n=v,physical_ticks=total,restores=restores,bounds=bounds,test=out)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['controlled','physical']);mode=a.parse_args().mode
    if mode=='controlled':out={k:[controlled(s,k) for s in range(36001,36021)] for k in ('reverse','stable','constant','null')}
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=2) as pool:out=list(pool.map(physical,[10301,10403]))
    (ROOT/'results'/f'causal_{mode}_36.json').write_text(json.dumps(out,indent=2,allow_nan=False))
