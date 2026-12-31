import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .bridge import Transport,Bridge,Receipt
from ..purple_vsa2_alias_common_hkb_p140.bridge import Reader
from ..purple_vsa2_compositional_source_p113.composition import Memory,Observation,point
from ..purple_vsa2_sense_hkb_query_p127.bridge import LocationReceipt
from ..purple_vsa2_compact_semantic_context_p137.compact import Registry
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import KnowledgeBody
from ..hkb.relation_example import event
from ..hkb.example import vertex
from ..purple_vsa2_resonator_p192.resonator import bipolar
from ..purple_vsa2_certified_factor_search_p198.native import NAMES
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_alias_geometry_p143.geometry import project,View
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_domain_alias_p139.native import ALIASES
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_compositional_source_p113.native import capture,SCOPES
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt,input_pin
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(11273,11279)
UNKNOWN=('Taliana','Milar','Hectorine','Luciana','Selenia','Noral','Rutha','Tomasa','Ionara','Valentina','Annalissa','Maximiliana','Genevieva','Zarah','Ottomar','Arian')+tuple(f'Vel{chr(97+i//8)}{chr(105+i%8)}' for i in range(32))
def certify(view,expected_pin,arrays,candidate):
    if type(view) is not View or view.status!='candidate_only' or view.source_pin!=expected_pin or candidate is None or type(candidate) is not tuple or len(candidate)!=5 or any(type(j) is not int or not 0<=j<len(a) for a,j in zip(arrays,candidate)):return False
    v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);return all(np.array_equal(v[k],arrays[k][j]) for k,j in enumerate(candidate))

def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin)
    def capture_view(a,b,action,d,scope,passive=False):
        x,y=(b,a) if passive else (a,b);mid='was '+action+' by' if passive else action;_,v,sp,h=capture(core,x,y,mid,DOMAINS[d][0 if not passive else 1]+SCOPES[scope]);ctx=ContextReceipt.from_observation(scope,h,v,sp);r=project(G,L,D,S,J,aware,v,sp,ctx,expected_source=h,expected_pins=pins);assert r.status=='candidate_only';return r,h,v,sp,ctx
    names=NAMES[:16];labels=(names,names,tuple(sorted({x[1] for x in ALIASES})),tuple(sorted(DOMAINS)),tuple(sorted(SCOPES)));blocks=[{} for _ in labels];N=Memory()
    for i,name in enumerate(names):
        for j,b in enumerate(('Frederick','Cassandra')):
            _,v,sp,h=capture(core,name,b,'met','.');a,c=sp[0];N=N.write(Observation(h,f'p215-name-{i}-{j}','predicate',tuple(point(t) for t in v[a:c]),name),expected_digest=N.digest)
    for i in range(len(names)):
        for fit in (0,1):
            alias,action,d,sense,_=ALIASES[(i+fit*3)%8];scope=tuple(SCOPES)[(i+fit)%3];a=names[i];b=names[(i+3+fit*5)%len(names)];r,h,v,sp,ctx=capture_view(a,b,action,d,scope,bool(fit));x=np.frombuffer(r.canonical,dtype='<f8').reshape(5,64);keys=(a,b,action,d,scope)
            for k,(label,z) in enumerate(zip(keys,x)):
                if label in blocks[k]:assert np.array_equal(blocks[k][label],z)
                else:blocks[k][label]=z.copy()
    assert all(set(m)==set(keys) for m,keys in zip(blocks,labels));queries=[];senses=tuple(sorted({x[3] for x in ALIASES}));registry=Registry('p215','semantic-rel',tuple(f'episode-{i}' for i in range(24)),senses);sch=registry.digest();owner=ExperienceCore(KnowledgeBody('p215',list(names)+['replacement'],{registry.family:('agent','patient')}),'p215',scope='plain');book=Transport(blocks,labels,pins,N.digest,seed,256)
    for i in range(24):
        alias,action,d,sense,_=ALIASES[(i*3+1)%8];scope=tuple(SCOPES)[(i+1)%3];a=names[(i*3+2)%16];b=names[(i*5+5)%16];r,h,v,sp,ctx=capture_view(a,b,alias,d,scope,bool(i%2));loc=LocationReceipt.from_observation(scope,f'episode-{i}',0,h,v,sp);receipt=book.issue(r,h);queries.append((r,h,v,sp,ctx,loc,receipt,a,b,sense,scope))
    def packet(i,j,rev=0,alter=False):
        _,_,_,_,_,loc,_,a,b,sense,scope=queries[i];return event('edge-'+str(i),'g-'+str(i)+'-'+str(j),a,registry.family,'replacement' if alter else b,partition='fit',revision=rev,scope=scope,context=registry.coordinate(loc.context,sense,expected_schema=sch),time=0,after={'trend':vertex((i+rev)%3)},after_levels={'trend':i+rev})
    owner.revise(tuple(packet(i,g) for i in range(12) for g in (0,1)),expected_digest=owner.digest());V=Bridge(book,owner,registry);ref=Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch);original=[];counts=dict(observed=0,unknown=0,negative=0)
    def read(B,i,receipt=None,location=None,p=pins,n=N.digest,source=None,model=aware,reg=registry):
        r,h,v,sp,ctx,loc,rec,*_=queries[i];return B.read(owner,reg,G,L,D,S,J,model,N,v,sp,ctx,loc if location is None else location,rec if receipt is None else receipt,expected_source=h if source is None else source,expected_pins=p,expected_names=n)
    for i,q in enumerate(queries):
        r,h,v,sp,ctx,loc,receipt,a,b,sense,scope=q;z=read(V,i);literal=ref.read(owner,registry,G,L,D,S,J,aware,N,v,sp,ctx,loc,expected_source=h,expected_pins=pins,expected_names=N.digest);assert z==literal;assert z.status==('observed_in_scope' if i<12 else 'unknown');counts['observed' if i<12 else 'unknown']+=1;original.append(z)
        other=queries[(i+1)%24][6];bad=Receipt.seal(h,receipt.view,receipt.generation,receipt.width,other.signal);badloc=LocationReceipt.from_observation(scope,loc.context,0,'0'*64,v,sp)
        for y in (read(V,i,other),read(V,i,bad),read(V,i,location=badloc),read(V,i,p=(*pins[:-1],'0'*64)),read(V,i,n='0'*64),read(V,i,source='0'*64)):
            assert y.status!='observed_in_scope' and y.field is None;counts['negative']+=1
    old=owner.digest();owner.revise((packet(0,0,1,True),),expected_digest=old);assert read(V,0).status=='stale_owner';W=Bridge(book,owner,registry);assert read(W,0).status=='conflict' and read(W,0).field is None
    owner.revise((packet(0,1,1,True),),expected_digest=owner.digest());U=Bridge(book,owner,registry);assert read(U,0).identity=='replacement' and read(U,0).field!=original[0].field;assert all(read(U,i)==original[i] for i in range(1,24));assert book.pin==queries[0][6].generation
    witness=next(r for r in A.rows if r.group=='alias-0-0');rev=A.revoke(witness.group,witness.revision,expected_digest=A.digest);assert read(U,0,model=Aware(Compiled(M,512,seed),rev),p=(*pins[:-1],Aware(Compiled(M,512,seed),rev).pin)).status=='stale_transport'
    dead=registry.extend(contexts=('future',),expected_schema=sch);assert read(U,0,reg=dead).status=='stale_schema'
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,counts=counts,owner_revisions=True,transport_unchanged=True,gate=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P215_packed_hkb_bridge',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
