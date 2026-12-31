"""Fresh charge-only shared chart attempt with enough independent groups
for the unchanged default common chart policy. Uses actual observed 64D view
or actual predicate-excluded pre-context mean, no predicted identity in route.
No production owner or threshold relaxation.
"""
from collections import Counter
import json
from ...hkb.body import KnowledgeBody
from ...hkb.lattice import Field
from ...global_merge.experience_core import ExperienceCore,Experience
from .corpus import Row,FIELDS
from .polysemy import observe,unit
from .hkb_bridge import packet,predicate,identity,LOCATION
EXTRA_FIT={
'electric':('Connectors charge the rechargeable battery with direct current.','The charging station will charge a battery pack in the workshop.','A solar regulator can charge the storage cell safely.','Technicians charge power cells using a battery charger.'),
'legal':('The state prosecutor will charge the suspect with a felony.','A police officer may charge a defendant with an offense.','Law enforcement can charge the accused after the crime investigation.','The attorney general may charge the suspect following the indictment.'),
'financial':('The shop will charge each customer a delivery fee.','A hotel may charge booking costs on the invoice.','The carrier can charge a service price to the merchant.','The provider will charge subscribers a monthly fee.')}
NEGATIVE=(
'Nobody knows why they charge anything.','It is unclear when they charge it.','He mentioned that they charge occasionally.',
'We cannot tell whether they charge at all.','They said to charge something but gave no details.',
'The word charge needs a clearer context.','I cannot tell what they charge in that case.','Someone asked when they charge it.')
def run(core,observations,seed,fp):
    group='charge';extra=[];tokens=events=0
    for sense,ss in EXTRA_FIT.items():
        field=Field(tuple(sorted(FIELDS[sense])))
        for i,t in enumerate(ss):
            r=Row(f'chart-fit:{sense}:{i}','fit',group,sense,t,field);s,e=observe(core,r);extra.append((r,s));tokens+=len(s.ids);events+=e
    for i,t in enumerate(NEGATIVE):
        r=Row(f'chart-negative:{i}','cal_unknown',group,None,t,None);s,e=observe(core,r);extra.append((r,s));tokens+=len(s.ids);events+=e
    for r,s in extra:
        fp.write(json.dumps(dict(seed=seed,track='scoped_source_observation',group=r.group,split=r.split,sense=r.sense,predicate=r.predicate,source_pin=s.pin,annotation=None if r.annotation is None else r.annotation.rows,source=s.wire()),allow_nan=False)+'\n')
    original=[(r,s) for r,s in observations if r.predicate==group]
    data=original+extra;fit=[(r,s) for r,s in data if r.split=='fit'];cal=[(r,s) for r,s in data if r.split=='cal'];neg=[(r,s) for r,s in data if r.split=='cal_unknown']
    assert len(fit)==24 and len(cal)==12 and len(neg)==12
    readings=[(r,s) for r,s in original if r.split.startswith(('fresh','held')) and r.sense is not None]
    arms={}
    for mode in ('stock64','context64'):
        body=KnowledgeBody('hmce6-charge-scope',['sensor']+[identity(group,s) for s in FIELDS if s in ('electric','legal','financial')]+[identity(group,None)],{predicate(group):('concept','descriptor')})
        owner=ExperienceCore(body,'hmce6-charge-'+mode,scope=LOCATION[0])
        def view(s):return s.stock if mode=='stock64' else unit(s.native[:64])
        def ex(rows0,part):
            return tuple(Experience(packet(group,r.sense,r.group,r.annotation,part),mode,tuple(map(float,view(s)))) for r,s in rows0)
        acq=owner.acquire(LOCATION[1],mode,ex(fit,'fit'),ex(cal,'validate'),ex(neg,'validate'),expected_digest=owner.digest())
        results=Counter();correct=0
        for r,s in readings:
            # The annotation is the independent external cue, not the model sense.
            f=owner.search(LOCATION,predicate(group),'concept','descriptor',r.annotation,view(s),predicates=(predicate(group),),width=256,seed=seed,min_coverage=1.,max_score=.01)
            results[f.status]+=1
            ok=bool(f.search and f.search.candidate and f.search.candidate[5]==identity(group,r.sense))
            correct+=ok
            fp.write(json.dumps(dict(seed=seed,track='shared_scoped_reference',arm=mode,group=r.group,status=f.status,correct=ok,source_pin=s.pin))+'\n')
        arms[mode]=dict(acquisition=acq,held_n=len(readings),held_status=dict(results),correct=correct,default_policy=True)
    return dict(arms=arms,additional_clauses=len(extra),tokens=tokens,codec_events=events)
