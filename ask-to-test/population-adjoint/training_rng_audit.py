"""Read-only actual native RNG audit with shadow uniforms on CPU.
Original generators consume exactly stock draws; cloned generator shows U<p
mapping, no forced spike or route or output. Addresses are semantic path/tick/site/ordinal.
"""
import collections,contextlib,inspect,textwrap,torch
from ziwago.organism.trainer_handoff import data_sha256

def sha(x):return data_sha256(x.detach().cpu().contiguous())

@contextlib.contextmanager
def audit_training_rng(core):
    cols=core.moe_cortex.columns;C=type(cols[0]);N=type(cols[0].pyr);cstep=C.step;nstep=N.step;ng=nstep.__globals__;old_randn=ng['randn_like'];g=cstep.__globals__
    source=textwrap.dedent(inspect.getsource(cstep));old='bg_events = torch.bernoulli(\n        bg_rate_per_tick, generator=generator_for(self.pyr, bg_rate_per_tick.device))';name='_dot_adj_rng_step';bgname='_dot_adj_rng_bernoulli';assert source.count(old)==1 and name not in g and bgname not in g
    exec(compile(source.replace(old,f'bg_events = {bgname}(self, bg_rate_per_tick)').replace('def step(',f'def {name}(',1),'<population-adjoint observation only>','exec'),g);observed=g.pop(name)
    owners={id(col.pyr):f'cortex/column/{i}/{col.name}/pyr' for i,col in enumerate(cols)};now={};counts=collections.Counter();rows=[]
    def key(who,site):
        x=(owners[id(who)],int(now[id(who)]),site);i=counts[x];counts[x]+=1;return [*x,i]
    def bg(col,prob):
        gen=g['generator_for'](col.pyr,prob.device);assert gen is not None and prob.device.type=='cpu'
        before=gen.get_state();shadow=torch.Generator(device=prob.device);shadow.set_state(before)
        u=torch.rand(prob.shape,device=prob.device,dtype=prob.dtype,generator=shadow)
        result=torch.bernoulli(prob,generator=gen)
        rows.append({'key':key(col.pyr,'basal_bernoulli'),'prob_sha':sha(prob),'uniform_sha':sha(u),'result_sha':sha(result),'value_count':result.numel(),'shadow_matches_count':int((result==(u<prob)).sum()),'shadow_post_state_exact':torch.equal(shadow.get_state(),gen.get_state()),'state_before':sha(before),'state_after':sha(gen.get_state())});return result
    def ou(ref,who):
        z=old_randn(ref,who);rows.append({'key':key(who,'ou_standard_normal'),'value_sha':sha(z),'value_count':z.numel()});return z
    def wrapper(self,*args,**kwargs):
        who=id(self.pyr);assert who not in now;now[who]=int(self._mod_ctx.get('clock_tick',core.chemistry.tick))
        try:return observed(self,*args,**kwargs)
        finally:now.pop(who)
    try:g[bgname]=bg;ng['randn_like']=ou;C.step=wrapper;yield rows
    finally:C.step=cstep;ng['randn_like']=old_randn;g.pop(bgname,None);assert not now
