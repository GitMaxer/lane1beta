import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .bridge import ObservedTrace,Navigator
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
SEEDS=(10919,10921)
CONTEXT='discourse'
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin);P=Plan(G,L,D,S,J,aware,pins);N=Memory();R=Memory()
    for i,name in enumerate(NAMES):
        for j,b in enumerate(('Frederick','Cassandra')):
            _,v,sp,h=capture(core,name,b,'met','.');a,c=sp[0];N=N.write(Observation(h,f'p186-name-{i}-{j}','predicate',tuple(point(t) for t in v[a:c]),name),expected_digest=N.digest)
    for i,ref in enumerate(REFS):
        for j,b in enumerate(('Benjamin','Seraphina')):
            _,v,sp,h=capture(core,ref,b,'met','.');a,c=sp[0];R=R.write(Observation(h,f'p186-ref-{i}-{j}','predicate',tuple(point(t) for t in v[a:c]),ref.replace('the ','').replace(' ','-')),expected_digest=R.digest)
    def src(a,b,mid,t,scope='plain',suffix=None):
        _,v,sp,h=capture(core,a,b,mid,DOMAINS['contact'][1]+'.' if suffix is None else suffix);return (v,sp,ContextReceipt.from_observation(scope,h,v,sp),h),LocationReceipt.from_observation(scope,CONTEXT,t,h,v,sp)
    histories=[];actual=[]
    for mode in (0,1):
        pairs=[(NAMES[i%14],NAMES[(i+i//14+5)%14]) for i in range(16)]
        if mode:pairs=list(reversed(pairs))
        rows=[src(a,b,'called',i) for i,(a,b) in enumerate(pairs)];T=ObservedTrace.create(P,N,R,tuple(rows),context=CONTEXT,seed=seed);histories.append(T);actual.append(pairs)
    sense='call-contact';reg=Registry('p186','semantic-rel',(CONTEXT,),(sense,));sch=reg.digest();actors=tuple(sorted({x for p in actual for pair in (p[0],p[-1]) for x in pair}));observed=actors[:-1];owner=ExperienceCore(KnowledgeBody('p186',list(actors)+['replacement']+['target-'+a for a in observed],{reg.family:('agent','patient')}),'p186',scope='plain')
    def packet(a,g,rev=0,change=False):return event('fact-'+a,'g-'+a+'-'+str(g),a,reg.family,'replacement' if change else 'target-'+a,partition='fit',revision=rev,scope='plain',context=reg.coordinate(CONTEXT,sense,expected_schema=sch),time=16,after={'trend':vertex((actors.index(a)+rev)%3)},after_levels={'trend':actors.index(a)+rev})
    owner.revise(tuple(packet(a,g) for a in observed for g in (0,1)),expected_digest=owner.digest());initial=owner.digest();results=[];records=[]
    def nav(T):return Navigator.compile(T,owner,reg,expected_trace=T.trace.pin,expected_owner=owner.digest(),expected_schema=sch)
    def ask(V,T,row,loc,pin=None):return V.read(owner,reg,row,loc,expected_trace=T.trace.pin if pin is None else pin,expected_names=N.digest,expected_refs=R.digest,expected_source_pin=P.digest)
    for mode,T in enumerate(histories):
        V=nav(T);literal=Reader.compile(owner,reg,expected_owner=owner.digest(),expected_schema=sch);q=[]
        for j,ref in enumerate(REFS):
            prior=actual[mode][-1] if j<2 else actual[mode][0];actor=prior[j%2]
            for passive in (False,True):
                a,b=(ref,'Otto') if not passive else ('Otto',ref);mid='called' if not passive else 'was called by';row,loc=src(a,b,mid,16);x=ask(V,T,row,loc)
                aa,bb=(actor,'Otto') if not passive else ('Otto',actor);(v,sp,r,h),lc=src(aa,bb,mid,16);base=literal.read(owner,reg,G,L,D,S,J,aware,N,v,sp,r,lc,expected_source=h,expected_pins=pins,expected_names=N.digest)
                assert x==base;assert x.status==('observed_in_scope' if actor in observed else 'unknown');q.append((x,actor,row,loc));
                assert ask(V,T,row,loc,'0'*64).status=='no_query';bad=LocationReceipt.from_observation('plain',CONTEXT,15,row[3],row[0],row[1]);assert ask(V,T,row,bad).status=='no_query'
        records.append(q);results.append(dict(history=mode,observed=sum(x.status=='observed_in_scope' for x,*_ in q),unknown=sum(x.status=='unknown' for x,*_ in q),trace_pin=T.trace.pin))
    assert all(a[2][3]==b[2][3] and a[1]!=b[1] for a,b in zip(*records));assert owner.digest()==initial
    # Explicit remaining stale/foreign controls before factual revision.
    old_nav=[nav(T) for T in histories];T=histories[0];V=old_nav[0];x,a,row,loc=records[0][0];denials=[]
    z=V.read(owner,reg,row,loc,expected_trace=T.trace.pin,expected_names=N.digest,expected_refs=R.digest,expected_source_pin='foreign');assert z.status=='stale_source';denials.append('stale_source')
    z=V.read(owner,reg,row,loc,expected_trace=T.trace.pin,expected_names='foreign',expected_refs=R.digest,expected_source_pin=P.digest);assert z.status=='no_query';denials.append('stale_identity')
    dead=reg.retire(sense,expected_schema=sch);assert V.read(owner,dead,row,loc,expected_trace=T.trace.pin,expected_names=N.digest,expected_refs=R.digest,expected_source_pin=P.digest).status=='stale_schema';denials.append('stale_schema')
    wrong_loc=LocationReceipt.from_observation('plain','foreign',16,row[3],row[0],row[1]);assert ask(V,T,row,wrong_loc).status=='foreign_location';denials.append('foreign_location')
    row2,loc2=src('the previous agent','Otto','called',16,scope='reported',suffix=DOMAINS['contact'][1]+' according to a report.');assert ask(V,T,row2,loc2).status=='no_query';denials.append('wrong_scope')
    a,b=actual[0][0];pr,pl=src(a,b,'called',1)
    try:ObservedTrace.create(P,N,R,((pr,pl),),context=CONTEXT,seed=seed)
    except ValueError:denials.append('invalid_prior_location')
    else:raise AssertionError('forged prior ordinal')
    # Replay old source with forged new time must be refused.
    T=histories[0];row,loc=src(*actual[0][0],'called',16)
    try:T.append(row,loc,expected_trace=T.trace.pin)
    except ValueError:pass
    else:raise AssertionError('reused source')
    changed=observed[0];owner.revise((packet(changed,0,1,True),),expected_digest=owner.digest());pending=[nav(T) for T in histories];assert ask(old_nav[0],histories[0],records[0][0][2],records[0][0][3]).status=='stale_owner';denials.append('stale_owner')
    for mode,T in enumerate(histories):
        for old,a,row,loc in records[mode]:
            got=ask(pending[mode],T,row,loc);assert got.status=='conflict' if a==changed else got==old
    owner.revise((packet(changed,1,1,True),),expected_digest=owner.digest());current=[nav(T) for T in histories];assert histories[0].trace.pin==results[0]['trace_pin']
    for mode,T in enumerate(histories):
        for old,a,row,loc in records[mode]:
            got=ask(current[mode],T,row,loc);assert got.identity=='replacement' if a==changed else got==old
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,rows=results,parity=16,changed_query_identity=8,owner_revision=True,trace_unchanged=True,denials=denials,gate=len(denials)==7)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P186_trace_hkb_navigation',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
