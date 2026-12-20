"""Matched physical branches after a committed primary decision; no extra head.
Branch trials are diagnostic and rolled back. The base trajectory continues
from the primary decision. No held targets supplied to the action policy.
"""
from capture_alignment_26 import make,ROUTE,ROOT,ProcessPoolExecutor,np,torch,json,schedule,differences
from analyze_order_25 import head,predict
from analyze_sleep_10 import phases
from ziwago.scco.state_retention import RecencyBank
from ziwago.scco.functional_availability import evidence
from pathlib import Path
import hashlib

FIT_SEEDS=(7901,8009); TEST_SEEDS=(8101,8209)
N=16; PAUSE=24; MAX_TICKS=120

class Trial:
    def __init__(self,seed):
        torch.set_num_threads(1); self.c=make(seed); c=self.c
        c.learning_enabled=False;c.life.learning_enabled=False;c.life.training_active=False;c.scco_metabolic_mode='calcium'
        self.bank=RecencyBank(192,start_tick=int(c.chemistry.tick)+1,bands=(12,36,96));self.rows=schedule(seed);self.executed=0;self.oracle_frames=0;self.restores=0;self.zero=torch.zeros(64)
    def advance(self,xs,quiet=0):
        c=self.c;frames=[];chs=[];ticks=[]; start=self.bank.last.copy(); age=None
        def add(o):
            nonlocal age
            for f in o.zone_event_frames:
                x=f.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8).ravel(); t=int(f.tick_id)
                frames.append(x);chs.append(f.chemistry.zone_state.cpu().numpy().copy());ticks.append(t);age=self.bank.step(t,x)
        for _ in range(quiet):add(c.life.tick(c,self.zero,route_lock_ids=ROUTE))
        for x in xs:add(c.life.present(c,x,plastic_override=False,route_lock_ids=ROUTE))
        assert frames
        sp=np.stack(frames);ch=np.stack(chs);t=np.array(ticks);p=phases(t,list(c.chemistry.phase_events));r=ch[:,:,0]/(1+(ch[:,:,1]/.35)**2)
        # Independent last-event oracle, including initial history at branch start.
        last=np.maximum(start,np.where(sp,t[:,None],-1).max(0));ages=t[-1]-last
        oracle=np.stack([(last>=0)&(ages>=lo)&(ages<hi) for lo,hi in ((0,12),(12,36),(36,96))]).astype(np.uint8)
        assert np.array_equal(age,oracle)
        self.oracle_frames+=1;self.executed+=len(t)
        return dict(age=age,sp=sp,release=r[-1],load=ch[:,:,2],ticks=t,awake=bool(np.all(p=='awake')),phases={k:int((p==k).sum()) for k in ('awake','nrem','rem')},hash=hashlib.sha256(sp.tobytes()+ch.tobytes()).hexdigest())
    def setup(self):
        ref=[self.advance(r[-1])['age'] for r in self.rows[:32]]; self.ref=np.stack(ref);y=np.array([r[0] for r in self.rows[:32]]);self.head=head(self.ref.reshape(32,-1),y,0,32)
        for row in self.rows[:12]:self.advance(row[-1])
        self.c.chemistry.request_sleep(); n=0
        for _ in range(6000):
            o=self.c.life.tick(self.c,self.zero);n+=1
            for f in o.zone_event_frames:self.bank.step(int(f.tick_id),f.spikes_by_zone[:,0,:].detach().cpu().numpy().astype(np.uint8).ravel())
            if self.c.chemistry.phase=='awake':break
        assert self.c.chemistry.phase=='awake';self.executed+=n;self.sleep=n
        for row in self.rows[:12]:self.advance(row[-1])
        self.prefix=self.executed
    def evaluate(self,obs):
        p=predict(obs['age'].reshape(1,-1),self.head).softmax(1).numpy()[0]
        v=evidence(p,obs['release'],obs['sp'],obs['age'],self.ref)
        return dict(prediction=int(p.argmax()),probabilities=p.tolist(),evidence=v.tolist(),awake=obs['awake'],phases=obs['phases'],ticks=len(obs['ticks']),end_tick=int(obs['ticks'][-1]),mean_load=float(obs['load'].mean()),load_integral=float(obs['load'].mean(1).sum()),release=float(obs['release'].mean()),spikes=int(obs['sp'].sum()),hash=obs['hash'])
    def snapshot(self):return self.c.export_runtime_state(),self.bank.snapshot()
    def restore(self,s):
        self.c.load_runtime_state(s[0],remove_missing_attributes=True);self.bank.restore(s[1]);assert differences(s[0],self.c.export_runtime_state())==[] and differences(s[1],self.bank.snapshot())==[];self.restores+=1
    def branch(self,action,xs):
        n=12*len(xs)
        if action=='repeat':return self.advance(xs)
        if action=='quiet':return self.advance([],quiet=n)
        if action=='wait_repeat':return self.advance(xs,quiet=PAUSE)
        if action=='wait_quiet':return self.advance([],quiet=n+PAUSE)
        raise ValueError(action)

def capture(seed):
    t=Trial(seed);t.setup();out=[];committed=t.prefix
    for k in range(40,40+N):
        y,gap,noise,gap2,xs=t.rows[k];base=t.evaluate(t.advance(xs));committed+=base['ticks'];s=t.snapshot();branches={}
        try:
            for action in ('repeat','quiet','wait_repeat','wait_quiet'):
                t.restore(s);branches[action]=t.evaluate(t.branch(action,xs))
        finally:t.restore(s)
        assert branches['repeat']['ticks']==branches['quiet']['ticks'] and branches['wait_repeat']['ticks']==branches['wait_quiet']['ticks'] and all(v['end_tick']==base['end_tick']+v['ticks'] for v in branches.values())
        out.append(dict(id=k,target=y,gap=gap,noise=noise,base=base,branches=branches));print(seed,k,base['prediction'],y,base['awake'],flush=True)
    return dict(seed=seed,prefix_ticks=t.prefix,sleep_ticks=t.sleep,executed_ticks=t.executed,committed_ticks=committed,virtual_ticks=t.executed-committed,exact_restores=t.restores,oracle_endpoints=t.oracle_frames,rows=out)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as p: runs=list(p.map(capture,FIT_SEEDS+TEST_SEEDS))
    (ROOT/'results'/'paired_recovery_29.json').write_text(json.dumps(dict(runs=runs,fit_seeds=FIT_SEEDS,test_seeds=TEST_SEEDS,pause_ticks=PAUSE),indent=2,allow_nan=False))
