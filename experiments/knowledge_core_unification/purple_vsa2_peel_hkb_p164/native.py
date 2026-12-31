import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .bridge import Source,FactBatch
from ..purple_vsa2_transactional_p152.snapshot import Snapshot
from ..purple_vsa2_operation_receipts_p153.transaction import Op,transact
from ..purple_vsa2_snapshot_wire_p156.wire import dump,restore
from ..purple_vsa2_joint_demix_p161.demix import demix,Transient
from ..purple_vsa2_stable_sense_pages_p134.stable import Stable
from ..purple_vsa2_adaptive_width_p159.native import ALL,DOMAINS
from ..purple_vsa2_source_plan_p146.fixture import high_fixture
from ..purple_vsa2_source_plan_p146.plan import Plan
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Memory,Observation,segments,point
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody
from ..hkb.relation_example import event
from ..hkb.example import vertex
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10729,10733)
CONTEXT='knowledge-lab'
def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,J,a=high_fixture(core,seed);M=a.memory;aliases=a.aliases;X=Snapshot.create((G,L,D,S,J),M,aliases,256,seed);N=Memory()
    for i,b in enumerate(('Mila','Hector')):
        _,v,sp,h=capture(core,'Talia',b,'met','.');x,y=sp[0];N=N.write(Observation(h,f'p164-identity-{i}','predicate',tuple(point(t) for t in v[x:y]),'actor'),expected_digest=N.digest)
    for offset in range(48,128,16):
        ops=[]
        for i,word in enumerate(ALL[offset:offset+16],offset):
            for j,(a,b) in enumerate((('Mara','Ellis'),('Niko','Jules'))):
                _,v,sp,h=capture(core,a,b,word,'.');r=Observation(h,f'p164-lex-{i}-{j}','predicate',segments(v,sp)[1],word);ops.append(Op('lexical','write',L.digest,r));L=L.write(r,expected_digest=L.digest)
            for d,mark in DOMAINS.items():
                for j,(a,b) in enumerate((('Zara','Otto'),('Ari','Cora'))):
                    _,v,sp,h=capture(core,a,b,word,mark+'.');r=Evidence(h,f'p164-sense-{i}-{d}-{j}',word,d,f'sense-{i}-{d}');ops.append(Op('sense','write',M.digest,r));M=M.write(r,expected_digest=M.digest)
        assert len(ops)==128;X=transact(X,tuple(ops),expected_current=X.pin)
    blob=dump(X);X=restore(blob,G,expected_blob=sha256(blob).hexdigest(),expected_snapshot=X.pin);src=Source(X)
    rows=[];keys=[];locs=[]
    def row(word,d,actor,foreign=False,context=CONTEXT):
        a,b=('Talia','Witness') if actor==0 else ('Witness','Talia');mid=word if actor==0 else 'was '+word+' by';_,v,sp,h=capture(core,a,b,mid,DOMAINS[d]+'.');return (v,sp,ContextReceipt.from_observation('plain',h,v,sp),'0'*64 if foreign else h),LocationReceipt.from_observation('plain',context,0,h,v,sp)
    for i,word in enumerate(ALL):
        for d in DOMAINS:
            for actor in (0,1):
                r,loc=row(word,d,actor);rows.append(r);locs.append(loc);keys.append((i,d))
    S0=Stable(M,256,seed,False,X.plan.aware.base.layout);numeric,_=demix(S0,False);A=Aware(Transient(S0,numeric,False),aliases);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,A.pin);P=Plan(G,L,D,S,J,A,pins);ref=[P.read(v,sp,r,expected_source=h,expected_pins=pins,expected_plan=P.digest) for v,sp,r,h in rows]
    got,_=src.read(rows,expected_current=X.pin,expected_algorithm=src.pin);assert got==ref and all(q.status=='candidate_only' for q in got);assert all(not q.fact_authority and not q.execution_permitted for q in got)
    senses=tuple(sorted({q.sense for q in got}));reg=Registry('p164','semantic-rel',(CONTEXT,),senses);sch=reg.digest();selected=tuple((i,d) for i in (0,17,33,48,63,79,95,127) for d in DOMAINS);observed=set(selected[::2]);selected_s={f'sense-{i}-{d}' for i,d in observed};ids=['actor','replacement']+['target-'+s for s in sorted(selected_s)]
    owner=ExperienceCore(KnowledgeBody('p164',ids,{reg.family:('agent','patient')}),'p164',scope='plain')
    def packet(s,g,rev=0,change=False):return event('fact-'+s,'g-'+s+'-'+str(g),'actor',reg.family,'replacement' if change else 'target-'+s,partition='fit',revision=rev,scope='plain',context=reg.coordinate(CONTEXT,s,expected_schema=sch),time=0,after={'trend':vertex((senses.index(s)+rev)%3)},after_levels={'trend':(senses.index(s)+rev)%63})
    owner.revise(tuple(packet(s,g) for s in selected_s for g in (0,1)),expected_digest=owner.digest());initial=owner.digest()
    chosen=[i for i,k in enumerate(keys) if k in selected];rs=[rows[i] for i in chosen];ls=[locs[i] for i in chosen]
    r,lc=row(ALL[0],'d0',0,foreign=True);rs.append(r);ls.append(lc);r,lc=row(ALL[0],'d0',0,context='foreign');rs.append(r);ls.append(lc)
    def F(src):return FactBatch.compile(src,owner,reg,N,expected_current=src.snapshot.pin,expected_algorithm=src.pin,expected_owner=owner.digest(),expected_schema=sch,expected_names=N.digest)
    def read(F,src):return F.read(owner,reg,rs,ls,expected_current=src.snapshot.pin,expected_algorithm=src.pin,expected_names=N.digest)
    def reference():
        R=Reader.compile(owner,reg,expected_owner=owner.digest(),expected_schema=sch)
        return [R.read(owner,reg,G,L,D,S,J,A,N,v,sp,r,lc,expected_source=h,expected_pins=pins,expected_names=N.digest) for (v,sp,r,h),lc in zip(rs,ls)]
    F0=F(src);before=read(F0,src);assert before==reference();assert sum(q.status=='observed_in_scope' for q in before)==24 and sum(q.status=='unknown' for q in before)==24
    assert before[-2].status=='foreign_location' and before[-1].status=='unqualified_schema'
    # Source conflict and revocation without independently observed HKB change.
    conflict=Evidence(capture(core,'Una','Viktor',ALL[0],DOMAINS['d0']+'.')[-1],'p164-conflicting-sense',ALL[0],'d0','other');Y=transact(X,(Op('sense','write',M.digest,conflict),),expected_current=X.pin);sy=Source(Y);fy=F(sy);changed=read(fy,sy);assert owner.digest()==initial
    affected=[i for i,j in enumerate(chosen) if keys[j]==(0,'d0')];assert len(affected)==2 and all(changed[i].status=='no_query' for i in affected);assert all(changed[i]==before[i] for i in range(len(before)-1) if i not in affected);assert changed[-1].status=='no_query' and changed[-1].candidate_status=='conflict'
    m2=Y.plan.aware.memory;Z=transact(Y,(Op('sense','revoke',m2.digest,conflict.source,conflict.revision),),expected_current=Y.pin);sz=Source(Z);fz=F(sz);assert read(fz,sz)==before
    assert all(q.status=='no_query' and q.candidate_status=='stale_lane' for q in fz.read(owner,reg,rs[:-2],ls[:-2],expected_current=X.pin,expected_algorithm=sz.pin,expected_names=N.digest))
    # Independently revise one actual factual target; same sense snapshot and candidate.
    s='sense-0-d0';assert s in selected_s;owner.revise((packet(s,0,1,True),),expected_digest=owner.digest());assert all(q.status=='stale_owner' for q in read(fz,sz));g=F(sz);c=read(g,sz);assert all(c[i].status=='conflict' for i in affected)
    owner.revise((packet(s,1,1,True),),expected_digest=owner.digest());g=F(sz);c=read(g,sz);assert all(c[i].identity=='replacement' for i in affected);assert all(c[i]==before[i] for i in range(len(c)) if i not in affected)
    assert tuple(sz.read(rows,expected_current=Z.pin,expected_algorithm=sz.pin)[0])==tuple(got)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,source_qualified=len(got),fact_observed=24,fact_unknown=24,foreign_refused=2,source_lifecycle=True,fact_lifecycle=True,source_pin=X.pin,owner_before=initial,owner_after=owner.digest(),gate=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P164_peel_transactional_hkb',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
