"""Owner-fixed source-only context dose diagnostic, no answer-based selection.
Select a *prospective* smallest angle meeting actual eventful onset geometry
on training-source probes. Never deploy selected dose or infer accuracy.
"""
from unittest.mock import patch
import math,torch
from torch.nn import functional as F
import shared_stable_bridge as sb
from native_flat_scope import require,pin
from bridge_checkpoint import side_digest

DOSES=(.0625,.125,.1875,.25)

def mix_at(x,residual,mode,angle):
    require(mode in ('off','context','sham')and angle in DOSES,'supported fixed diagnostic angle')
    if mode=='off':return x,False
    n=x.norm();u=x/n;real=residual.detach()-torch.dot(residual,u)*u
    if float(real.norm())<=1e-6:return x,False
    real=F.normalize(real,dim=0);z=torch.zeros_like(u);z[int(u.abs().argmin())]=1;z=z-torch.dot(z,u)*u
    if float(z.norm())<=1e-6:return x,False
    z=F.normalize(z,dim=0)
    if abs(float(torch.dot(z,real)))>=.999:return x,False
    t=z if mode=='sham'else real;y=F.normalize(math.cos(angle)*u+math.sin(angle)*t,dim=0)*n
    require(abs(float(torch.dot(F.normalize(y,dim=0),u))-math.cos(angle))<2e-6 and abs(float(y.norm()-n))<=2e-6*max(1.,float(n)),'matched diagnostic norm/angle');return y,True

def geometry(rows,ids):
    a,b=[rows[s]for s in ids];valid=all(v['preparation'][0]['bound']and v['rows'][0]['eventful']and 'feature'in v['rows'][0] and bool(v['transport'])and v['transport'][0]['changed']for v in (a,b))
    if not valid:return dict(valid=False)
    u,v=[F.normalize(torch.tensor(z['rows'][0]['feature'],dtype=torch.float64),dim=0)for z in (a,b)];cos=float(torch.dot(u,v).clamp(-1,1));return dict(valid=True,cosine=cos,residual_ratio=math.sqrt(max(0.,1-cos*cos)),same_anchor=a['preparation'][0]['selected_sha']==b['preparation'][0]['selected_sha'],same_pre_transport=a['transport'][0]['raw']==b['transport'][0]['raw'],features_distinct=a['rows'][0]['feature_sha']!=b['rows'][0]['feature_sha'])

def probe(ex,sids,save=None):
    require(len(sids)==2 and len({ex.panel[s].key for s in sids})==1 and len({ex.panel[s].context.literal for s in sids})==2,'same stable observed key, different contexts')
    c=ex.core;br=ex.bridge;root=pin(c);side=side_digest(br);old=br.mode;report=dict(root=root,sidecar=side,sources=sids,criterion=dict(min_residual=.15,min_over_sham=.02,requires_all_eventful=True),doses={},selected=None)
    try:
        for angle in DOSES:
            entries={}
            for mode in ('context','sham'):
                br.mode=mode
                with patch.object(sb,'mix_native',lambda x,r,m,a=angle:mix_at(x,r,m,a)):
                    obs=ex.evaluate(sids,features_for=sids,max_tokens=1)
                require(ex.last_eval_verified and ex.last_eval_owner==root and side_digest(br)==side,'probe altered acquired owner');entries[mode]=dict(geometry=geometry(obs,sids),rows=obs)
            report['doses'][str(angle)]=entries
            if save:save(report)
        for angle in DOSES:
            z=report['doses'][str(angle)];a=z['context']['geometry'];b=z['sham']['geometry']
            if a['valid']and b['valid']and a['same_anchor']and b['same_anchor']and a['same_pre_transport']and b['same_pre_transport']and a['residual_ratio']>=.15 and a['residual_ratio']-b['residual_ratio']>=.02:
                report['selected']=angle;break
        report['selected_is_prospective_only']=True
    finally:br.mode=old;require(pin(c)==root and side_digest(br)==side,'dose diagnostic owner restore')
    return report
