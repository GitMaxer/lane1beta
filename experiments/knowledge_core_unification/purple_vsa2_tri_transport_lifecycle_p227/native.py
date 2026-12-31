import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .transport import Transport
from ..purple_vsa2_packed_hkb_bridge_p215.bridge import Bridge,Receipt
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
SEEDS=(11453,11459)
UNKNOWN=('Taliana','Milar','Hectorine','Luciana','Selenia','Noral','Rutha','Tomasa','Ionara','Valentina','Annalissa','Maximiliana','Genevieva','Zarah','Ottomar','Arian')+tuple(f'Vel{chr(97+i//8)}{chr(105+i%8)}' for i in range(32))
def certify(view,expected_pin,arrays,candidate):
    if type(view) is not View or view.status!='candidate_only' or view.source_pin!=expected_pin or candidate is None or type(candidate) is not tuple or len(candidate)!=5 or any(type(j) is not int or not 0<=j<len(a) for a,j in zip(arrays,candidate)):return False
    v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);return all(np.array_equal(v[k],arrays[k][j]) for k,j in enumerate(candidate))

def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin)
    def capture_view(a,b,action,d,scope,passive=False):
        x,y=(b,a) if passive else (a,b);mid='was '+action+' by' if passive else action;_,v,sp,h=capture(core,x,y,mid,DOMAINS[d][0 if not passive else 1]+SCOPES[scope]);ctx=ContextReceipt.from_observation(scope,h,v,sp);r=project(G,L,D,S,J,aware,v,sp,ctx,expected_source=h,expected_pins=pins);assert r.status=='candidate_only';return r,h,v,sp,ctx
    names=NAMES[:24];labels=(names,names,tuple(sorted({x[1] for x in ALIASES})),tuple(sorted(DOMAINS)),tuple(sorted(SCOPES)));blocks=[{} for _ in labels];N=Memory()
    N0=None
    for i,name in enumerate(names):
        for j,b in enumerate(('Frederick','Cassandra')):
            _,v,sp,h=capture(core,name,b,'met','.');a,c=sp[0];N=N.write(Observation(h,f'p227-name-{i}-{j}','predicate',tuple(point(t) for t in v[a:c]),name),expected_digest=N.digest)
        if i==15:N0=N
    assert N0 is not None
    for i in range(len(names)):
        for fit in (0,1):
            alias,action,d,sense,_=ALIASES[(i+fit*3)%8];scope=tuple(SCOPES)[(i+fit)%3];a=names[i];b=names[(i+3+fit*5)%len(names)];r,h,v,sp,ctx=capture_view(a,b,action,d,scope,bool(fit));x=np.frombuffer(r.canonical,dtype='<f8').reshape(5,64);keys=(a,b,action,d,scope)
            for k,(label,z) in enumerate(zip(keys,x)):
                if label in blocks[k]:assert np.array_equal(blocks[k][label],z)
                else:blocks[k][label]=z.copy()
    assert all(set(m)==set(keys) for m,keys in zip(blocks,labels));queries=[];senses=tuple(sorted({x[3] for x in ALIASES}));registry=Registry('p227','semantic-rel',tuple(f'episode-{i}' for i in range(24)),senses);sch=registry.digest();owner=ExperienceCore(KnowledgeBody('p227',list(names)+['replacement'],{registry.family:('agent','patient')}),'p227',scope='plain');
    for i in range(24):
        alias,action,d,sense,_=ALIASES[(i*3+1)%8];scope=tuple(SCOPES)[(i+1)%3];a=names[(i*3+2)%16] if i<16 else names[16+i%8];b=names[(i*5+5)%16];r,h,v,sp,ctx=capture_view(a,b,alias,d,scope,bool(i%2));loc=LocationReceipt.from_observation(scope,f'episode-{i}',0,h,v,sp);queries.append((r,h,v,sp,ctx,loc,a,b,sense,scope))
    def packet(i,j):
        _,_,_,_,_,loc,a,b,sense,scope=queries[i];return event('edge-'+str(i),'g-'+str(i)+'-'+str(j),a,registry.family,b,partition='fit',revision=0,scope=scope,context=registry.coordinate(loc.context,sense,expected_schema=sch),time=0,after={'trend':vertex(i%3)},after_levels={'trend':i})
    owner.revise(tuple(packet(i,g) for i in range(8) for g in (0,1)),expected_digest=owner.digest());old_owner=owner.digest();results=[]
    def invoke(bridge,i,N,receipt):
        r,h,v,sp,ctx,loc,*_=queries[i];return bridge.read(owner,registry,G,L,D,S,J,aware,N,v,sp,ctx,loc,receipt,expected_source=h,expected_pins=pins,expected_names=N.digest)
    def lit(ref,i,N):
        r,h,v,sp,ctx,loc,*_=queries[i];return ref.read(owner,registry,G,L,D,S,J,aware,N,v,sp,ctx,loc,expected_source=h,expected_pins=pins,expected_names=N.digest)
    for w in (256,512):
        # Facts for new names introduced only after source generation has been separately checked.
        book0=Transport(blocks,(names[:16],names[:16],*labels[2:]),pins,N0,seed,w);V0=Bridge(book0,owner,registry);ref0=Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch);r0=[book0.issue(q[0],q[1]) for q in queries];old=[]
        for i in range(16):z=invoke(V0,i,N0,r0[i]);assert z==lit(ref0,i,N0);assert z.status==('observed_in_scope' if i<8 else 'unknown');old.append(z)
        for i in range(16,24):assert invoke(V0,i,N0,r0[i]).status=='transport_refused' and lit(ref0,i,N0).status=='unknown_identity'
        book=Transport(blocks,labels,pins,N,seed,w,previous=book0);V=Bridge(book,owner,registry);ref=Reader.compile(owner,registry,expected_owner=owner.digest(),expected_schema=sch);r1=[book.issue(q[0],q[1]) for q in queries];assert all(a.signal==b.signal for a,b in zip(r0,r1));assert all(invoke(V,i,N,r0[i]).status=='transport_refused' for i in range(24));assert all(invoke(V,i,N,r1[i])==old[i] for i in range(16));assert all(invoke(V,i,N,r1[i])==lit(ref,i,N) for i in range(24));assert owner.digest()==old_owner
        # First width uses no new facts yet; the second generation fact transition is shared across widths.
        results.append((w,book,V,r1,old));
    for w,book,V,r1,old in results:assert all(invoke(V,i,N,r1[i]).status=='unknown' for i in range(16,24))
    owner.revise(tuple(packet(i,g) for i in range(16,24) for g in (0,1)),expected_digest=owner.digest());now=owner.digest();out=[];victim=queries[16][6];obs=next(x for x in N.rows if x.label==victim);dead=N.revoke(obs.source,obs.revision,expected_digest=N.digest)
    for w,book,V,r1,old in results:
        assert invoke(V,16,N,r1[16]).status=='stale_owner';W=Bridge(book,owner,registry);ref=Reader.compile(owner,registry,expected_owner=now,expected_schema=sch);assert all(invoke(W,i,N,r1[i])==lit(ref,i,N) for i in range(24));assert all(invoke(W,i,N,r1[i])==old[i] for i in range(16));assert all(invoke(W,i,N,r1[i]).status=='observed_in_scope' for i in range(16,24))
        replaced=Receipt.seal(r1[16].source,r1[16].view,r1[16].generation,w,r1[17].signal);assert invoke(W,16,N,replaced).status=='transport_refused'
        tomb=Transport(blocks,labels,pins,dead,seed,w,previous=book);Z=Bridge(tomb,owner,registry);refs=[tomb.issue(q[0],q[1]) for q in queries];assert refs[16].signal==r1[16].signal and invoke(Z,16,dead,r1[16]).status=='transport_refused';assert invoke(Z,16,dead,refs[16]).status=='transport_refused' and invoke(Z,16,dead,refs[16]).field is None;assert owner.digest()==now and invoke(W,16,N,r1[16]).status=='observed_in_scope';assert all(invoke(Z,i,dead,refs[i])==invoke(W,i,N,r1[i]) for i in range(24) if victim not in queries[i][6:8]);out.append(dict(width=w,old_parity=16,new_unknown_then_observed=8,old_and_future_signal_exact=24,stale_rejections=24,revoked_fact_still_stored=True,resealed_refused=True,gate=True))
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,rows=out,gate=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P227_tri_transport_lifecycle',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
