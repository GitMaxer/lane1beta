import json,math,torch
from dataclasses import asdict
from ziwago.action.basal_ganglia import BasalGanglia
from ziwago.config import BasalGangliaCfg
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256

def dg(b):
 return data_sha256(dict(cfg=asdict(b.cfg),context=b._context_dim,go=b.w_go,nogo=b.w_nogo,value=b.w_v,acc=b.acc,pre=b.e_pre,elapsed=b._pending_ms,action=b._last_action,vprev=b.v_prev,seed=b._noise_seed,streams={k:g.get_state() for k,g in b._noise_streams.items()}))
def run(case):
 b=BasalGanglia(BasalGangliaCfg(n_actions=4),seed=71); x=torch.ones(4); kw=dict(ox=0.,ado=0.,ht=0.)
 if case in ('value','late_noise','migration','pending'): b.step(x,**kw)
 if case=='go':b.w_go.fill_(2.); x.fill_(2e38)
 if case=='value':b.w_v.fill_(2e38)
 if case=='threshold':b.cfg.alpha_ox=2.;kw['ox']=1e308
 if case in ('noise','late_noise'):b.cfg.sigma_ddm=1e308
 if case=='migration':b.e_pre.fill_(1e10);x=x.half()
 if case=='pending':b._pending_ms=1e308
 if case in ('dt','pending'):kw['dt_ms']=1e308
 if case=='conflict':b.w_go.fill_(1e38);x=torch.tensor([1.,0.,0.,0.])
 before=dg(b);rng=torch.get_rng_state().clone();streams=len(b._noise_streams);r={}
 try:
  o=b.step(x,**kw);r=dict(accepted=True,decided=o.decided,conflict=str(o.conflict),threshold=str(o.threshold),value_finite=bool(torch.isfinite(o.value).all()),acc_finite=bool(torch.isfinite(b.acc).all()))
 except Exception as e:r=dict(accepted=False,error=str(e))
 return dict(case=case,**r,before=before,after=dg(b),unchanged=before==dg(b),global_rng_equal=torch.equal(rng,torch.get_rng_state()),stream_counts=[streams,len(b._noise_streams)],pending=str(b._pending_ms))
def valid():
 rows=[]
 for w in (4,7):
  for dt in (torch.float32,torch.float64):
   b=BasalGanglia(BasalGangliaCfg(n_actions=4,a0=.18),seed=71)
   for i in range(24):
    x=torch.linspace(-.8,1.3,w,dtype=dt)*(1+i/24)
    if i==12:x=x.to(torch.float32 if dt==torch.float64 else torch.float64)
    o=b.step(x,.2,.1,.3,-.05,.02,(.5,1.,2.)[i%3]);rows.append((w,str(dt),i,data_sha256(vars(o)),dg(b)))
    if o.decided:b.reward(.1,x,.7,.1);rows.append(('reward',dg(b)))
 return rows
print(json.dumps(dict(source=runtime_source_sha256(),torch=torch.__version__,pathologies=[run(c) for c in ('go','dt','value','threshold','noise','late_noise','migration','pending','conflict')],valid=valid()),indent=2))
