import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_conditioned_morph_p173.condition import Model
from ..purple_vsa2_conditioned_morph_p173.native import FIT
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_domain_alias_p139.alias import Evidence as AliasEvidence
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_context_sense_p124.sense import Evidence
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,segments,point
from ..purple_vsa2_transactional_p152.snapshot import Snapshot
from ..purple_vsa2_operation_receipts_p153.transaction import Op,transact
from ..purple_vsa2_peel_hkb_p164.bridge import Source,FactBatch
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody
from ..hkb.relation_example import event
from ..hkb.example import vertex
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(10823,10829)

def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,M,J,A=fixture(core);X=Snapshot.create((G,L,D,S,J),M,A,256,seed);N=Memory()
    domains=('contact','naming');senses=('call-contact','call-name');reg=Registry('p175','semantic-rel',('knowledge-lab',),senses);sch=reg.digest()
    owner=ExperienceCore(KnowledgeBody('p175',['actor','target-contact','target-name'],{reg.family:('agent','patient')}),'p175',scope='plain')
    owner.revise(tuple(event('fact-'+s,'g-'+s+'-'+str(i),'actor',reg.family,'target-'+s.split('-')[1],partition='fit',revision=0,scope='plain',context=reg.coordinate('knowledge-lab',s,expected_schema=sch),time=0,after={'trend':vertex(j)},after_levels={'trend':j}) for j,s in enumerate(senses) for i in (0,1)),expected_digest=owner.digest());owner_pin=owner.digest()
    for i,b in enumerate(('Mila','Hector')):
        _,v,sp,h=capture(core,'Talia',b,'met','.');a,b=sp[0];N=N.write(Observation(h,f'p175-id-{i}','predicate',tuple(point(t) for t in v[a:b]),'actor'),expected_digest=N.digest)
    # Ground canonical base independently in both domains; no generated source accepted.
    ops=[];L1=L;M1=M
    for i,(a,b) in enumerate((('Ruth','Tomas'),('Iona','Valentin'))):
        _,v,sp,h=capture(core,a,b,'call','.');r=Observation(h,f'p175-canonical-lex-{i}','predicate',segments(v,sp)[1],'call');ops.append(Op('lexical','write',L1.digest,r));L1=L1.write(r,expected_digest=L1.digest)
        for d,s in zip(domains,senses):
            c=capture(core,a,b,'call',DOMAINS[d][0]+'.');r=Evidence(c[-1],f'p175-canonical-{d}-{i}','call',d,s);ops.append(Op('sense','write',M1.digest,r));M1=M1.write(r,expected_digest=M1.digest)
    X=transact(X,tuple(ops),expected_current=X.pin)
    rows=[];locs=[]
    for d in domains:
        for mid in ('call','calling','was calling by'):
            a,b=('Talia','Witness') if not mid.startswith('was') else ('Witness','Talia');_,v,sp,h=capture(core,a,b,mid,DOMAINS[d][1]+'.');rows.append((v,sp,ContextReceipt.from_observation('plain',h,v,sp),h));locs.append(LocationReceipt.from_observation('plain','knowledge-lab',0,h,v,sp))
    history=[]
    def evaluate(X,label):
        src=Source(X);F=FactBatch.compile(src,owner,reg,N,expected_current=X.pin,expected_algorithm=src.pin,expected_owner=owner_pin,expected_schema=sch,expected_names=N.digest)
        q=F.read(owner,reg,rows,locs,expected_current=X.pin,expected_algorithm=src.pin,expected_names=N.digest);assert owner.digest()==owner_pin;history.append(dict(label=label,pin=X.pin,status=[(x.status,x.candidate_status,x.identity) for x in q]));return q,src,F
    base,_,_=evaluate(X,'canonical');assert [q.status for q in base]==['observed_in_scope','no_query','no_query']*2
    model=Model(tuple((x[0],x[1:]) for x in FIT));proposal=model.propose('calling',('call',));assert proposal.stem=='call' and proposal.status=='hypothesis_only' and not proposal.fact_authority and not proposal.execution_permitted
    assert evaluate(X,'proposal-only')[0]==base
    # Separate actual lexical surface evidence from later alias pair observations.
    ops=[]
    for i,(a,b) in enumerate((('Yara','Uma'),('Elsa','Pavel'))):
        _,v,sp,h=capture(core,a,b,'calling','.');r=Observation(h,f'p175-surface-{i}','predicate',segments(v,sp)[1],'calling');ops.append(Op('lexical','write',L1.digest,r));L1=L1.write(r,expected_digest=L1.digest)
    X=transact(X,tuple(ops),expected_current=X.pin);assert [q.status for q in evaluate(X,'surface-only')[0]]==['observed_in_scope','no_query','no_query']*2
    AA=X.plan.aware.aliases;all_alias=[]
    for d in domains:
        for i,(a,b) in enumerate((('Lina','Marek'),('Nora','Owen'))):
            a0=capture(core,a,b,'calling',DOMAINS[d][0]+'.');b0=capture(core,a,b,'call',DOMAINS[d][0]+'.');r=AliasEvidence(a0[-1],b0[-1],f'p175-alias-{d}-{i}','calling',d,'call');all_alias.append(r)
            X=transact(X,(Op('alias','write',AA.digest,r),),expected_current=X.pin);AA=AA.write(r,expected_digest=AA.digest);q,src,F=evaluate(X,f'{d}-{i+1}')
            if d=='contact':assert [z.status for z in q]==(['observed_in_scope','no_query','no_query'] if i==0 else ['observed_in_scope']*3)+['observed_in_scope','no_query','no_query']
            else:assert [z.status for z in q]==['observed_in_scope']*3+(['observed_in_scope','no_query','no_query'] if i==0 else ['observed_in_scope']*3)
    assert q[0].identity==q[1].identity==q[2].identity and q[3].identity==q[4].identity==q[5].identity and q[0].identity!=q[3].identity
    old=X;w=all_alias[0];X=transact(X,(Op('alias','revoke',AA.digest,w.group,w.revision),),expected_current=X.pin);q,src,F=evaluate(X,'revoke-contact');assert [z.status for z in q]==['observed_in_scope','no_query','no_query']+['observed_in_scope']*3
    assert all(z.status=='no_query' and z.candidate_status=='stale_lane' for z in F.read(owner,reg,rows,locs,expected_current=old.pin,expected_algorithm=src.pin,expected_names=N.digest))
    try:transact(X,(Op('alias','write',X.plan.aware.aliases.digest,w),),expected_current=X.pin)
    except ValueError:pass
    else:raise AssertionError('retired alias reuse')
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,history=history,owner_pin=owner_pin,proposal_untrusted=True,gate=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P175_morph_witness_bridge',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True)+'\n')
    finally:core.close()
if __name__=='__main__':main()
