"""Fit-only context chart metric over the unchanged 64D observation view.

Learn an invertible, bounded affine transport, not a predicted identity
or a second knowledge owner. Existing common Policy and gates unchanged.
A source group appears in only one fit/cal/negative/held partition.
"""
from dataclasses import dataclass
from hashlib import sha256
from collections import Counter
import json
import numpy as np
from ..vsa2_stage6.corpus import rows,fresh_rows,Row,FIELDS
from ..vsa2_stage6.polysemy import observe,unit,digest
from ..vsa2_stage6.scoped_hkb import EXTRA_FIT,NEGATIVE
from ..vsa2_stage6.hkb_bridge import packet,predicate,identity,LOCATION
from ...hkb.lattice import Field
from ...hkb.body import KnowledgeBody
from ...global_merge.experience_core import ExperienceCore,Experience

# In addition to Stage6 charge fit/cal, model only the difference between
# evidence-bearing and unspecified contexts, not the three sense identities.
NEG_FIT=(
"Someone said to charge it.","They might charge in the situation.","I am unsure why they charge there.","The instruction says charge without explanation.",
"Did they charge anything?","The record mentions charge but no object.","The request to charge needs more detail.","It only says that they charge things.",
"Some people charge at various times.","We heard that they charge occasionally.","They were asked to charge something undefined.","The note merely says to charge the item.",
"Perhaps they charge in every case.","The exact meaning of charge is unclear.","The term charge appeared without context.","Nobody explained what they charge there.")
FRESH={
'electric':("During the outage they charge the backup accumulator.","The adapter can charge a depleted storage cell.","A technician may charge the power module from a regulated supply."),
'legal':("Investigators may charge the alleged offender with a violation.","The prosecutor can charge the accused following a formal inquiry.","A magistrate can charge a suspect with an offense."),
'financial':("The vendor will charge the buyer for handling.","The courier may charge a surcharge for delivery.","A service provider can charge the client for a subscription.")}
FRESH_NEG=("They told him to charge it.","Nobody knows what they charge there.","We only know that they charge periodically.","The context of charge is missing.","She asked whether they charge anything.","Someone wished to charge something.")
def field(s):return Field(tuple(sorted(FIELDS[s])))
def frozen(a):
    x=np.asarray(a,dtype='<f8')
    if not np.isfinite(x).all():raise ValueError('finite geometry')
    return np.frombuffer(x.tobytes(),dtype='<f8').reshape(x.shape)
@dataclass(frozen=True)
class Transport:
    center:np.ndarray
    direction:np.ndarray
    gain:float
    def __post_init__(self):
        object.__setattr__(self,'center',frozen(self.center));object.__setattr__(self,'direction',frozen(self.direction))
        if self.center.shape!=(64,) or self.direction.shape!=(64,) or abs(np.linalg.norm(self.direction)-1)>1e-8 or not 1<=self.gain<=16:raise ValueError('bounded full-rank affine transform')
    def encode(self,x):
        a=np.asarray(x,float)
        if a.shape!=(64,) or not np.isfinite(a).all():raise ValueError('finite 64D input')
        z=a-self.center
        out=z+(self.gain-1)*float(z@self.direction)*self.direction
        if not np.isfinite(out).all():raise ValueError('nonfinite transport result')
        return out
    def decode(self,y):
        z=np.asarray(y,float)
        if z.shape!=(64,) or not np.isfinite(z).all():raise ValueError('finite 64D input')
        out=self.center+z+(1/self.gain-1)*float(z@self.direction)*self.direction
        if not np.isfinite(out).all():raise ValueError('nonfinite inverse result')
        return out
    @property
    def pin(self):return digest((self.center.tolist(),self.direction.tolist(),self.gain))
def fit(points,negative,gain=12.):
    p=np.asarray(points,float);n=np.asarray(negative,float)
    if p.ndim!=2 or n.ndim!=2 or p.shape[1]!=64 or n.shape[1]!=64 or min(len(p),len(n))<8 or not np.isfinite(p).all() or not np.isfinite(n).all():raise ValueError('independent fit views')
    z=np.r_[p-p.mean(0),n-n.mean(0)];cov=z.T@z/len(z)
    # Shrinkage for underdetermined physical input observations.
    reg=max(np.trace(cov)/64,1e-6)*1.5
    direction=unit(np.linalg.solve(cov+reg*np.eye(64),p.mean(0)-n.mean(0)))
    return Transport(np.r_[p,n].mean(0),direction,gain)
def run(core,seed,fp):
    group='charge'
    base=[r for r in rows()+fresh_rows() if r.predicate==group]
    extra=[Row(f'chart-fit:{s}:{j}','fit',group,s,t,field(s)) for s,ss in EXTRA_FIT.items() for j,t in enumerate(ss)]
    extra+=[Row(f'chart-negative:{j}','cal_unknown',group,None,t,None) for j,t in enumerate(NEGATIVE)]
    extra+=[Row(f'transport-fit-negative:{j}','negative_fit',group,None,t,None) for j,t in enumerate(NEG_FIT)]
    extra+=[Row(f'transport-held:{s}:{j}','newheld',group,s,t,field(s)) for s,ss in FRESH.items() for j,t in enumerate(ss)]
    extra+=[Row(f'transport-held-negative:{j}','newunknown',group,None,t,None) for j,t in enumerate(FRESH_NEG)]
    # Only new held data determines this stage's generalization.
    assert len({r.text for r in base+extra})==len(base+extra)
    data=[]
    for r in base+extra:
        s,e=observe(core,r);data.append((r,s,e));fp.write(json.dumps(dict(seed=seed,track='chart_source',group=r.group,split=r.split,sense=r.sense,pin=s.pin,source=s.wire(),codec_events=e),allow_nan=False)+'\n')
    f=[(r,s) for r,s,e in data if r.split=='fit'];cal=[(r,s) for r,s,e in data if r.split=='cal'];neg=[(r,s) for r,s,e in data if r.split=='cal_unknown']
    trainneg=[(r,s) for r,s,e in data if r.split=='negative_fit'];test=[(r,s) for r,s,e in data if r.split in ('newheld','newunknown')]
    prior=[(r,s) for r,s,e in data if r.split.startswith(('held','fresh'))]
    assert (len(f),len(cal),len(neg),len(trainneg),len(test))==(24,12,12,16,15)
    context=lambda s:unit(s.native[:64])
    p=np.stack([context(s) for r,s in f]);n=np.stack([context(s) for r,s in trainneg])
    trans=fit(p,n)
    # Matched eigenvalue and center, random direction; no held tuning.
    sham=Transport(trans.center,unit(np.random.default_rng(seed+14611).normal(size=64)),trans.gain)
    err=max(float(np.linalg.norm(trans.decode(trans.encode(context(s)))-context(s))) for r,s,e in data)
    assert err<1e-10
    arm={}
    for mode in ('stock64','context64','transport64','spectrum_sham64'):
        transform={'stock64':lambda s:s.stock,'context64':context,'transport64':lambda s:trans.encode(context(s)),'spectrum_sham64':lambda s:sham.encode(context(s))}[mode]
        pred=predicate(group);names=['sensor']+[identity(group,s) for s in FRESH]+[identity(group,None)]
        owner=ExperienceCore(KnowledgeBody('hmce7-scope-'+mode,names,{pred:('concept','descriptor')}),'hmce7-chart-'+mode,scope=LOCATION[0])
        sensor=mode+('-'+trans.pin[:12] if mode=='transport64' else '-'+sham.pin[:12] if mode=='spectrum_sham64' else '')
        def ex(rows0,part):return tuple(Experience(packet(group,r.sense,r.group,r.annotation,part),sensor,tuple(map(float,transform(s)))) for r,s in rows0)
        acq=owner.acquire(LOCATION[1],sensor,ex(f,'fit'),ex(cal,'validate'),ex(neg,'validate'),expected_digest=owner.digest())
        pin=owner.digest()
        def eval(rows0,partition):
            stats=Counter();correct=unknown_routes=0
            for r,s in rows0:
                # The public search requires a truly observed typed cue.
                # Empty external annotation stays empty; measure route status
                # even if no HKB candidate can be returned.
                cue=r.annotation if r.annotation is not None else Field(())
                x=owner.search(LOCATION,pred,'concept','descriptor',cue,transform(s),predicates=(pred,),width=256,seed=seed,min_coverage=1.,max_score=.01)
                stats[x.status]+=1
                ok=bool(r.sense is not None and x.search and x.search.candidate and x.search.candidate[5]==identity(group,r.sense))
                correct+=ok
                if r.sense is None:
                    # Report actual geometric route independently of HKB
                    # candidate refusal; no empty cue becomes a fact.
                    catalog,_=owner.views();z=catalog.route(transform(s),LOCATION[1]);unknown_routes+=z.status=='routed'
                fp.write(json.dumps(dict(seed=seed,track='chart_owner_read',partition=partition,arm=mode,group=r.group,source_pin=s.pin,status=x.status,correct=ok))+'\n')
            return dict(results=dict(stats),correct=correct,known=sum(r.sense is not None for r,s in rows0),unknown=sum(r.sense is None for r,s in rows0),unknown_routed=unknown_routes)
        arm[mode]=dict(acquisition=acq,held=eval(test,'fresh'),stage6_prior=eval(prior,'prior'),owner_pin=pin)
        assert owner.digest()==pin
    return dict(observations=len(data),tokens=sum(len(s.ids) for r,s,e in data),codec_events=sum(e for r,s,e in data),fit_n=len(f),cal_n=len(cal),contrast_n=len(neg),transport_fit_negative=len(trainneg),gain=trans.gain,transport_pin=trans.pin,sham_pin=sham.pin,roundtrip_error=err,axis_count=64,arms=arm)
