import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .joint import JointNavigator,generation,envelope
from ..purple_vsa2_joint_discourse_p195.joint_roles import JointNavigator as OldJoint
from ..purple_vsa2_trace_hkb_p186.bridge import ObservedTrace
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Memory,Observation,point
from ..purple_vsa2_source_plan_p146.plan import Plan
from ..purple_vsa2_discourse_trace_p177.native import NAMES,REFS
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody
from ..hkb.relation_example import event
from ..hkb.example import vertex
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(11063,11069)
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin);P=Plan(G,L,D,S,J,aware,pins);N=Memory();R=Memory()
    for i,name in enumerate(NAMES):
        for j,b in enumerate(('Frederick','Cassandra')):
            _,v,sp,h=capture(core,name,b,'met','.');a,c=sp[0];N=N.write(Observation(h,f'p195-name-{i}-{j}','predicate',tuple(point(t) for t in v[a:c]),name),expected_digest=N.digest)
    for i,ref in enumerate(REFS):
        for j,b in enumerate(('Benjamin','Seraphina')):
            _,v,sp,h=capture(core,ref,b,'met','.');a,c=sp[0];R=R.write(Observation(h,f'p195-ref-{i}-{j}','predicate',tuple(point(t) for t in v[a:c]),ref.replace('the ','').replace(' ','-')),expected_digest=R.digest)
    def src(a,b,mid,t,context,scope='plain',suffix=None):
        _,v,sp,h=capture(core,a,b,mid,DOMAINS['contact'][1]+'.' if suffix is None else suffix);return (v,sp,ContextReceipt.from_observation(scope,h,v,sp),h),LocationReceipt.from_observation(scope,context,t,h,v,sp)
    pairs=(('Talia','Nora'),('Talia','Nora'),('Talia','Nora'));traces=[]
    for i,pair in enumerate(pairs):
        context=f'episode-{i}';rows=[src(a,b,'called',j,context) for j,(a,b) in enumerate((('Ruth','Otto'),('Iona','Valentin'),('Ari','Zara'),pair))];traces.append(ObservedTrace.create(P,N,R,tuple(rows),context=context,seed=seed))
    sense='call-contact';reg=Registry('p195','semantic-rel',tuple(t.context for t in traces[:2]),(sense,));sch=reg.digest();owner=ExperienceCore(KnowledgeBody('p195',['Talia','Nora','Selena','Mila','replacement'],{reg.family:('agent','patient')}),'p195',scope='plain')
    def packet(i,g,rev=0,change=False):
        a,b=pairs[i];return event('edge-'+str(i),'g-'+str(i)+'-'+str(g),a,reg.family,'replacement' if change else b,partition='fit',revision=rev,scope='plain',context=reg.coordinate(traces[i].context,sense,expected_schema=sch),time=4,after={'trend':vertex((i+rev)%3)},after_levels={'trend':i+rev})
    owner.revise(tuple(packet(i,g) for i in range(2) for g in (0,1)),expected_digest=owner.digest());V=JointNavigator(owner,reg,expected_owner=owner.digest(),expected_schema=sch,expected_generation=generation(traces[0]));old=OldJoint(owner,reg,expected_owner=owner.digest(),expected_schema=sch);ref=Reader.compile(owner,reg,expected_owner=owner.digest(),expected_schema=sch)
    assert traces[0].trace.pin==traces[1].trace.pin==traces[2].trace.pin and len({envelope(t) for t in traces})==3
    tests=[];old_refusals=0;branches=0
    for passive in (False,True):
        a,b=('the previous agent','the previous patient') if not passive else ('the previous patient','the previous agent');mid='called' if not passive else 'was called by';row,_=src(a,b,mid,4,traces[0].context);v,sp,r,h=row
        def alt(i,pin=None):return (traces[i],.5,LocationReceipt.from_observation('plain',traces[i].context,4,h,v,sp),envelope(traces[i]) if pin is None else pin)
        alts=(alt(0),alt(1))
        try:old.read(owner,reg,row,tuple((t,m,l,t.trace.pin) for t,m,l,_ in alts))
        except ValueError:old_refusals+=1
        else:raise AssertionError('old collision not reproduced')
        q=V.read(owner,reg,row,alts);assert q.status=='observed_alternatives' and not q.fact_authority and not q.execution_permitted and q.branches[0].field!=q.branches[1].field
        for i,b in enumerate(q.branches):
            assert (b.actor,b.patient)==pairs[i] and b.mass==.5 and b.trace_pin==envelope(traces[i]);aa,bb=(b.actor,b.patient) if not passive else (b.patient,b.actor);(xv,xs,xr,xh),loc=src(aa,bb,mid,4,traces[i].context);z=ref.read(owner,reg,G,L,D,S,J,aware,N,xv,xs,xr,loc,expected_source=xh,expected_pins=pins,expected_names=N.digest);assert z.status=='observed_in_scope' and z.identity==b.patient and z.frame==b.frame and z.field==b.field;branches+=1
        # Unknown context and legacy raw trace pin must refuse, preserving no branch fields.
        for bad,reason in [((alt(0),alt(2)),'unqualified_schema'),((alt(0),alt(1,traces[1].trace.pin)),'foreign_or_stale_trace'),((alt(0),alt(1,envelope(traces[0]))),'foreign_or_stale_trace')]:
            x=V.read(owner,reg,row,bad);assert x.status=='joint_refused' and x.branches[1].status==reason and all(z.field is None and z.actor is None for z in x.branches)
        try:V.read(owner,reg,row,(alt(0),alt(0)))
        except ValueError:pass
        else:raise AssertionError('duplicate envelope')
        for invalid in (.4,float('nan'),True,-.5):
            t,m,l,k=alt(1)
            try:V.read(owner,reg,row,(alt(0),(t,invalid,l,k)))
            except ValueError:pass
            else:raise AssertionError('invalid mass')
        newer=reg.extend(contexts=('unseen',),expected_schema=sch);assert V.read(owner,newer,row,alts).status=='stale'
        # Independent restored reference generation with extra actual observation.
        _,nv,nsp,nh=capture(core,'the previous agent','Celestina','met','.');c,e=nsp[0];R2=R.write(Observation(nh,'p201-extra-ref','predicate',tuple(point(t) for t in nv[c:e]),'previous-agent'),expected_digest=R.digest)
        T=ObservedTrace.create(P,N,R2,tuple([src(x,y,'called',j,traces[1].context) for j,(x,y) in enumerate((('Ruth','Otto'),('Iona','Valentin'),('Ari','Zara'),pairs[1]))]),context=traces[1].context,seed=seed);assert T.trace.pin==traces[1].trace.pin and envelope(T)!=envelope(traces[1]);x=V.read(owner,reg,row,(alt(0),(T,.5,alt(1)[2],envelope(T))));assert x.status=='joint_refused' and x.branches[1].status=='foreign_or_stale_trace' and all(z.field is None for z in x.branches)
        tests.append((row,alts,q))
    row,alts,q=tests[0];owner.revise((packet(0,0,1,True),),expected_digest=owner.digest());assert V.read(owner,reg,row,alts).status=='stale';W=JointNavigator(owner,reg,expected_owner=owner.digest(),expected_schema=sch,expected_generation=generation(traces[0]));z=W.read(owner,reg,row,alts);assert z.status=='joint_refused' and z.branches[0].status=='conflict' and all(b.field is None for b in z.branches)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,branches=branches,old_collision_refusals=old_refusals,raw_pin=traces[0].trace.pin,envelopes=[envelope(t) for t in traces],unknown_context_refused=True,foreign_reference_generation_refused=True,stale_and_duplicate_refused=True,invalid_mass_refused=True,stale_schema_refused=True,revision_conflict_refused=True,gate=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P201_context_trace_pin',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
