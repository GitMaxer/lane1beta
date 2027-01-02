"""Actual detached source fixture: acquire → fixture author Map.revise → reissue → prove."""
from dataclasses import dataclass,asdict,replace
import pathlib,sys,json,time,hashlib
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'operator_lab'))
sys.path.insert(0,str(ROOT.parent/'joint_c01'))
import joint_c01 as c01
from goa_api import Task,Request,dispatch,verify_positive_witness
from adapters import from_ultimate,from_orange
from factored_count_adapter import CountRequest,CountPurpose,PatternIntent,PatternVariable,PatternAtom,FactorizedBudget,dispatch_count,bind_hkb_read,verify_sources
from experiments.knowledge_core_unification.goa_yellow.left_regular import expand_left_regular_witness
OWNER="d05-fixture-owner";CTX="scope";SOURCE="fixture-authorized-sensor";PROOF_CAP=4096;COUNT_CAP=65536
SEEDS=(27511,27527,27539,27551)

@dataclass(frozen=True)
class Lease:
    owner:str;generation:str;context:str;scope_version:str;case_id:str;subject:str;role:str;candidates:tuple[str,...]
@dataclass(frozen=True)
class Reading:
    observation_id:str;owner:str;generation:str;context:str;scope_version:str;case_id:str;subject:str;role:str;candidate:str;source:str;status:str

class FixtureSensor:
    """Synthetic independent measurement issuer. Truth supplied before ranking.
    No credentials or production/native provenance. Issued records authenticate
    only within this fixture; never treated as authority by ranking itself."""
    def __init__(self,lease,positive):
        self.lease=lease;self._positive=positive;self.issued={};self.calls=0
    def measure(self,candidate):
        if candidate not in self.lease.candidates:raise ValueError("outside declared candidate domain")
        self.calls+=1;l=self.lease
        r=Reading(f"{l.case_id}:measurement:{self.calls}",l.owner,l.generation,l.context,l.scope_version,l.case_id,l.subject,l.role,candidate,SOURCE,
                  "positive" if candidate==self._positive else "negative")
        self.issued[r.observation_id]=r;return r

def lease(w,case,b,pool):
    return Lease(OWNER,w.version,CTX,w.scope_versions[CTX],case,b,"step",tuple(pool))

def author_revision(w,l,reading,sensor):
    """External owner fixture, distinct from GOA. Only explicit current observation
    issued by this fixture may enter actual Ultimate Map; negative cannot be
    converted to a positive fact (pinned Map is observation-positive only)."""
    if l.owner!=OWNER or l.generation!=w.version or l.scope_version!=w.scope_versions.get(l.context) or l.context!=CTX:return w,"stale_lease"
    if (reading.owner,reading.generation,reading.context,reading.scope_version,reading.case_id,reading.subject,reading.role)!=(l.owner,l.generation,l.context,l.scope_version,l.case_id,l.subject,l.role):return w,"wrong_binding"
    if reading.source!=SOURCE or reading.candidate not in l.candidates or sensor.issued.get(reading.observation_id)!=reading:return w,"unissued_or_wrong_source"
    if reading.status!="positive":return w,"not_positive_observation"
    if reading.observation_id in w.records:return w,"duplicate_observation"
    if w.entities.get(reading.subject)!=w.schema[reading.role].domain or w.entities.get(reading.candidate)!=w.schema[reading.role].target:return w,"wrong_type"
    f=c01.core.Fact(reading.observation_id,l.context,l.subject,l.role,reading.candidate,reading.source)
    return w.revise(add=(f,)),"revised"

def logical_fixture(g,qidx=0):
    crosswalk=dict(zip(g["held"],g["candidate_ids"],strict=True))
    pool=tuple(crosswalk[k]for k in g["sets"][qidx]);outer=tuple(k for k in g["candidate_ids"]if k not in pool)
    a,b=outer[:2];q=g["qids"][qidx]
    entities={q:"Q",**{k:"T"for k in g["candidate_ids"]}}
    roles=(c01.core.Role("seed","Q","T",False),c01.core.Role("step","T","T",False),c01.core.Role("reach","Q","T",False),c01.core.Role("next","Q","T",False))
    fs=(c01.core.Fact("seed",CTX,q,"seed",a,"base-seed"),c01.core.Fact("first",CTX,a,"step",b,"base-step"))
    w=c01.core.Map(entities,roles,fs)
    # Caller-authored structural rules, not learned/fit-stale laws.
    laws=(c01.core.Law("seedlaw",("seed",),"reach"),c01.core.Law("advance",("reach","step"),"next"),c01.core.Law("fold",("next",),"reach"))
    return w,q,a,b,pool,laws,crosswalk

def yellow(w,q,laws,cap=PROOF_CAP,pin=None,context=CTX):
    fresh=pin is None
    def do():
        if fresh:cp,pc=c01.caller_catalog_pin(c01.BINDING,w,laws,owner=OWNER,context=context)
        else:cp,pc=pin,0
        if pc>cap:raise ValueError("catalog exceeds cap")
        result=c01.certified_left_regular_read(c01.BINDING,w,cp,c01.Query(q,"reach"),laws,total_work_units=cap-pc,global_suffix=True)
        return cp,pc,result
    (p,pc,r),calls,rows=c01.profile_lookups(do)
    assert pc+r.work<=cap and not r.execution_permitted and not r.write_permitted
    return p,r,dict(status=r.status,reason=r.reason,complete=r.complete,values=tuple(v.object for v in r.result.values)if r.result else (),
                    catalog=pc,producer=r.read_work,verifier=r.verification_work,total=pc+r.work,lookups=calls,rows=rows)

def count(w,q,a,b,pool,cap=COUNT_CAP,pattern=None):
    if pattern is None:
        p=PatternIntent(OWNER,w.version,CTX,w.scope_versions[CTX],(
            PatternVariable("q","Q",(q,)),PatternVariable("a","T",(a,)),PatternVariable("b","T",(b,)),PatternVariable("c","T",pool)),
            (PatternAtom("q","seed","a"),PatternAtom("a","step","b"),PatternAtom("b","step","c")))
    else:p=pattern
    def do():return dispatch_count(bind_hkb_read(c01.core.read),w,CountRequest(p,("a","b"),CountPurpose.COUNT),expected_owner=OWNER,work_budget=cap,limits=FactorizedBudget(),method="separator_adaptive",qualification="support_keys")
    r,calls,rows=c01.profile_lookups(do)
    assert r.work_units<=cap and not r.write_permitted and not r.execution_permitted and not r.logical_proof
    return p,dict(status=r.status,reason=r.reason,count=r.pattern_count,verified=r.count_independently_verified,current=r.current_pin_verified,total=r.work_units,lookups=calls,rows=rows,cost=asdict(r.cost))

def acquire(w,l,sensor,order,cap):
    readings=[];events=[]
    for candidate in order[:cap]:
        r=sensor.measure(candidate);readings.append(r)
        nextw,status=author_revision(w,l,r,sensor);events.append(status)
        if status=="revised":return nextw,readings,events
    return w,readings,events

def run_case(seed):
    g=c01.geometry_world(seed);w,q,a,b,pool,laws,crosswalk=logical_fixture(g)
    # Independent predeclared fixture truth is sampled BEFORE live Orange ranking.
    target=pool[int(np.random.default_rng(seed+70001).integers(len(pool)))]
    l=lease(w,f"case-{seed}",b,pool);sensor=FixtureSensor(l,target)
    before_dump=w.dump();before_version=w.version
    snap=from_ultimate(w,OWNER);rank_req=Request(OWNER,snap.version,CTX,l.case_id,Task.RANK,candidates=pool)
    batch=c01.rank_context_product(g["body"],g["factors"],g["sets"][0],(g["queries"][0],),c01.SHARES[:1],candidate_sets=(g["sets"][0],))
    m=tuple((k,crosswalk[k])for k in g["sets"][0]);chart=from_orange(batch.results[0],rank_req,current_binding=rank_req.binding(),expected_anchor_identity=m,chart_id=f"g32-{seed}")
    ranking=dispatch(snap,rank_req,chart=chart)
    assert ranking.status=="candidate_only" and not ranking.execution_permitted and set(ranking.values)==set(pool)
    assert w.dump()==before_dump
    pin0,z0,y0=yellow(w,q,laws);p0,c0=count(w,q,a,b,pool)
    assert y0["complete"] and set(y0["values"])=={a,b} and target not in y0["values"]
    assert c0["verified"] and c0["count"]==0
    # Positive witness cannot be formed from geometry.
    path0=Request(OWNER,snap.version,CTX,l.case_id,Task.PATH,subject=q,target=target,roles=("seed","step","step"))
    x0=dispatch(snap,path0);assert x0.status=="unknown"
    # Negative-only control, equal admission domain and same number of queries as main actual acquisition.
    updated,rs,ev=acquire(w,l,sensor,ranking.values,len(pool))
    assert ev[-1]=="revised" and sum(v=="revised" for v in ev)==1
    assert len(rs)==ranking.values.index(target)+1
    assert updated.version!=before_version and w.dump()==before_dump
    assert set(updated.records)-set(w.records)=={rs[-1].observation_id}
    assert len(updated.facts)==len(w.facts)+1
    negative=FixtureSensor(l,None);negw,negread,negev=acquire(w,l,negative,ranking.values,len(rs));assert negw.version==before_version
    _,_,yn=yellow(negw,q,laws);_,cn=count(negw,q,a,b,pool)
    assert yn["values"]==y0["values"] and cn["count"]==0
    # same positive world, deliberate sensor cap ends before positive candidate
    cap=max(0,len(rs)-1);small=FixtureSensor(l,target);capw,capread,capev=acquire(w,l,small,ranking.values,cap)
    assert capw.version==before_version and len(capread)==cap
    # Forged context, source, status of actual issued reading cannot enter Map.
    pos=rs[-1]
    refusals=[]
    for bad in (replace(pos,context="wrong"),replace(pos,source="forged"),replace(pos,observation_id="fabricated"),replace(pos,candidate=pool[(pool.index(target)+1)%len(pool)])):
        ww,st=author_revision(w,l,bad,sensor);assert ww.version==before_version and st!="revised";refusals.append(st)
    ww,st=author_revision(updated,l,pos,sensor);assert ww.version==updated.version and st=="stale_lease";refusals.append(st)
    # Reissue actual scope/law pin and independently certify actual current result.
    pin1,z1,y1=yellow(updated,q,laws);p1,c1=count(updated,q,a,b,pool)
    assert y1["complete"] and set(y1["values"])=={a,b,target} and c1["verified"] and c1["count"]==1
    route=expand_left_regular_witness(z1.result,target,max_steps=32)
    ids=[v.id for s in route for v in s.receipts]
    assert pos.observation_id in ids and all(v.version==updated.version for s in route for v in s.receipts)
    # Old leases and chart cannot be replayed as current proof.
    _,_,ys=yellow(updated,q,laws,pin=pin0);_,cs=count(updated,q,a,b,pool,pattern=p0)
    assert not ys["complete"] and cs["count"] is None and not cs["verified"]
    oldcheck,olook,orows=c01.profile_lookups(lambda:c01.verify_left_regular(c01.BINDING,updated,laws,z0.result,pin=pin0,query=c01.Query(q,"reach")))
    assert not oldcheck.ok
    snap1=from_ultimate(updated,OWNER);assert dispatch(snap1,path0).status=="refused"
    x1=dispatch(snap1,replace(path0,version=snap1.version));assert x1.status=="positive_witness" and verify_positive_witness(snap1,replace(path0,version=snap1.version),x1)
    assert dispatch(snap1,replace(rank_req,version=snap1.version),chart=chart).status=="refused"
    # Exact current low-budget read must not claim completion.
    _,_,yl=yellow(updated,q,laws,cap=128);_,cl=count(updated,q,a,b,pool,cap=4)
    assert not yl["complete"] and not cl["verified"] and cl["count"] is None
    _,_,yw=yellow(updated,q,laws,context="wrong");_,cw=count(updated,q,a,b,pool,pattern=replace(p1,context="wrong",scope_version="foreign"))
    assert not yw["values"] and not cw["verified"]
    _,_,ywf=yellow(updated,q,laws,pin=replace(pin1,context="wrong"));assert not ywf["complete"] and not ywf["values"]
    return dict(seed=seed,target=target,rank=ranking.values.index(target)+1,geometry=dict(calls=batch.hkb_calls,rows=batch.hkb_inspected,setup=g["setup"],rank_work=dict(ranking.work)),
                before=dict(version=w.version,scope=w.scope_versions[CTX],facts=len(w.facts),yellow=y0,count=c0,path=x0.status,path_work=dict(x0.work)),
                acquisition=dict(calls=sensor.calls,readings=[asdict(r)for r in rs],events=ev,author_additions=1,author_invocations=len(ev),new_row=pos.observation_id),
                after=dict(version=updated.version,scope=updated.scope_versions[CTX],facts=len(updated.facts),yellow=y1,count=c1,path=x1.status,path_work=dict(x1.work),witness_steps=len(route),witness_ids=ids),
                negative_control=dict(calls=negative.calls,author_invocations=len(negev),unchanged=negw.version==before_version,yellow=yn,count=cn),
                sensor_cap=dict(cap=cap,calls=small.calls,author_invocations=len(capev),unchanged=capw.version==before_version),
                refusals=dict(author=refusals,stale_yellow=ys,stale_count=cs,old_verifier=dict(ok=oldcheck.ok,reason=oldcheck.reason,work=oldcheck.work,lookups=olook,rows=orows),low_yellow=yl,low_count=cl,wrong_context_yellow=yw,forged_context_yellow=ywf,wrong_context_count=cw,old_chart="refused"))

def run():
    return dict(pinned_c01_files=c01.source_check(),pinned_d02_files=verify_sources(),cases=[run_case(s)for s in SEEDS])
if __name__=="__main__":
    r=run();pathlib.Path("result.json").write_text(json.dumps(r,indent=2));print([(x["seed"],x["rank"],x["before"]["yellow"]["values"],x["after"]["yellow"]["values"],x["after"]["count"]["count"])for x in r["cases"]])
