"""Capture true persistent native MetaHead training frames at actual physical ticks."""
import copy,torch
from probe import clock,sha

def start(c):
    m=c.son_column.meta_head;initial=copy.deepcopy(m);rows=[];raw={};old_moe=c.moe_cortex.step;old_step=m.step
    def moe(*args,**kw):
        out=old_moe(*args,**kw)
        if not int(getattr(c,"_evaluation_depth",0)):
            active=list(out.active_expert_ids);ap=sum(bool(getattr(c.moe_cortex.columns[i].dendrite,'last_apical_fep_error_available',False)) for i in active);so=sum(bool(getattr(c.moe_cortex.columns[i].dendrite,'last_somatic_fep_error_available',False)) for i in active);raw[int(c.chemistry.tick)]=(float(out.mean_apical_fep_error),float(out.mean_somatic_fep_error),ap,so,len(active))
        return out
    def step(gw_broadcast,gw_content,actual_error,*args,**kw):
        z=old_step(gw_broadcast,gw_content,actual_error,*args,**kw)
        if not int(getattr(c,"_evaluation_depth",0)):
            tick=int(c.chemistry.tick);a,b,ap,so,nactive=raw[tick];assert float(actual_error)==min(1.,max(0.,a+b))
            rows.append(dict(tick=tick,training_active=bool(c.life.training_active),raw_apical=a,raw_somatic=b,raw_total=a+b,apical_available=ap,somatic_available=so,active_experts=nactive,measurement_available=ap>0 and so>0,clipped=float(actual_error),learn=bool(kw.get('learn',True)),reward=float(kw.get('reward',0.)),broadcast=gw_broadcast.detach().cpu().tolist(),content=[q.detach().cpu().tolist() for q in gw_content],confidence=float(z.confidence),predicted_loss=float(z.predicted_loss),epistemic=float(z.epistemic),w_out=sha(m.w_out),b_out=sha(m.b_out),hstate=sha(m.h_state)))
        return z
    c.moe_cortex.step=moe;m.step=step
    def stop():
        c.moe_cortex.step=old_moe;m.step=old_step
        return initial,rows,dict(w_out=sha(m.w_out),b_out=sha(m.b_out),hstate=sha(m.h_state),err_hist=list(m.err_hist),conf_hist=list(m.conf_hist))
    return stop
