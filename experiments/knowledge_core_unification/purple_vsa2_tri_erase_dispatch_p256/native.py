import argparse,json,random,time,statistics
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_streamed_factor_search_p200.search import Search
from .search import Dispatch
from ..purple_vsa2_tri_dispatch_p252.search import Dispatch as OldDispatch
from ..purple_vsa2_certified_tri_exit_p245.search import Search as Early
from ..purple_vsa2_specialized_tri_kernel_p229.search import Shared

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
SEEDS=(11951,11957)
KNOWN=NAMES[:16]+tuple(f'Vel{chr(97+i//16)}{chr(97+i%16)}' for i in range(240))
UNKNOWN=('Taliana','Milar','Hectorine','Luciana','Selenia','Noral','Rutha','Tomasa','Ionara','Valentina','Annalissa','Maximiliana','Genevieva','Zarah','Ottomar','Arian')+tuple(f'Vel{chr(97+i//10)}{chr(113+i%10)}' for i in range(80))
def certify(view,expected_pin,arrays,candidate):
    if type(view) is not View or view.status!='candidate_only' or view.source_pin!=expected_pin or candidate is None or type(candidate) is not tuple or len(candidate)!=5 or any(type(j) is not int or not 0<=j<len(a) for a,j in zip(arrays,candidate)):return False
    v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);return all(np.array_equal(v[k],arrays[k][j]) for k,j in enumerate(candidate))

def check_code(v,width,seed,role):
    h=sha256(seed.to_bytes(8,'little')+role.to_bytes(2,'little')+np.asarray(v,dtype='<f8').tobytes()).digest();bits=np.unpackbits(np.frombuffer(h,dtype=np.uint8),bitorder='little')[:width].astype(np.int16);return 1-2*bits

def segment_code(v,width,seed,role):
    rng=np.random.default_rng(seed+role*1007123);offset=rng.random(64);z=np.floor(np.asarray(v)*16+offset).astype('<i4');out=[]
    for i in range(8):
        h=sha256(seed.to_bytes(8,'little')+role.to_bytes(2,'little')+i.to_bytes(2,'little')+z[i*8:(i+1)*8].tobytes()).digest();out.extend(np.unpackbits(np.frombuffer(h,dtype=np.uint8),bitorder='little')[:width//8].tolist())
    return 1-2*np.asarray(out,dtype=np.int16)

def fine_code(v,width,seed,role):
    rng=np.random.default_rng(seed+role*1007123);offset=rng.random(64);z=np.floor(np.asarray(v)*8+offset).astype('<i4');out=[]
    for i in range(16):
        h=sha256(seed.to_bytes(8,'little')+role.to_bytes(2,'little')+i.to_bytes(2,'little')+z[i*4:(i+1)*4].tobytes()).digest();out.extend(np.unpackbits(np.frombuffer(h,dtype=np.uint8),bitorder='little')[:width//16].tolist())
    return 1-2*np.asarray(out,dtype=np.int16)

def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin)
    def capture_view(a,b,action,d,scope,passive=False):
        x,y=(b,a) if passive else (a,b);mid='was '+action+' by' if passive else action;_,v,sp,h=capture(core,x,y,mid,DOMAINS[d][0 if not passive else 1]+SCOPES[scope]);r=project(G,L,D,S,J,aware,v,sp,ContextReceipt.from_observation(scope,h,v,sp),expected_source=h,expected_pins=pins);assert r.status=='candidate_only';return r,h,input_pin(v,sp)
    names=KNOWN;labels=(names,names,tuple(sorted({x[1] for x in ALIASES})),tuple(sorted(DOMAINS)),tuple(sorted(SCOPES)));blocks=[{} for _ in labels];assert not set(UNKNOWN)&set(names)
    for i in range(len(names)):
        for fit in (0,1):
            alias,action,d,sense,_=ALIASES[(i+fit*3)%8];scope=tuple(SCOPES)[(i+fit)%3];a=names[i];b=names[(i+3+fit*5)%len(names)];r,h,pin=capture_view(a,b,action,d,scope,bool(fit));v=np.frombuffer(r.canonical,dtype='<f8').reshape(5,64);keys=(a,b,action,d,scope)
            for k,(label,x) in enumerate(zip(keys,v)):
                if label in blocks[k]:assert np.array_equal(blocks[k][label],x)
                else:blocks[k][label]=x.copy()
    assert all(set(m)==set(keys) for m,keys in zip(blocks,labels));rows=[]
    for i in range(24):
        alias,action,d,sense,_=ALIASES[(i*3+1)%8];scope=tuple(SCOPES)[(i+1)%3];a=names[(i*3+2)%256];b=names[(i*5+5)%256];r,h,pin=capture_view(a,b,alias,d,scope,bool(i%2));rows.append((r,h,pin,(a,b,action,d,scope),'known'))
    for i,n in enumerate(UNKNOWN):
        alias,action,d,sense,_=ALIASES[(i*5+2)%8];scope=tuple(SCOPES)[(i+2)%3];a=n if i%3!=1 else names[(i*3+2)%256];b=n if i%3==1 else UNKNOWN[(i+11)%96] if i%3==2 else names[(i*5+5)%256];r,h,pin=capture_view(a,b,alias,d,scope,bool(i%2));rows.append((r,h,pin,(a,b,action,d,scope),'unknown'))
    # Add fixed latest-half cohort from P216 and old cohort to general known.
    for cohort,base,count in [('old',0,32),('new',128,128)]:
        for i in range(24):
            alias,action,d,sense,_=ALIASES[((i+(24 if cohort=='new' else 0))*3+1)%8];scope=tuple(SCOPES)[(i+(24 if cohort=='new' else 0)+1)%3];a=names[base+(i*3+2)%count];b=names[base+(i*5+5)%count];r,h,pin=capture_view(a,b,alias,d,scope,bool(i%2));rows.append((r,h,pin,(a,b,action,d,scope),cohort))
    rows=[r for r in rows if r[-1]!='unknown']+[r for r in rows if r[-1]=='unknown'][:48];result=[]
    for w in (256,512):
        g=w*3//4;hwidth=w-g;gg=w//2;hh=w//4;rng=np.random.default_rng(seed+w);R=[rng.normal(size=(64,w)) for _ in labels];arrays=tuple(np.stack([m[k] for k in keys]) for m,keys in zip(blocks,labels));pure_books=tuple(bipolar(a@r) for a,r in zip(arrays,R));books=tuple(np.concatenate((b[:,:g],np.stack([fine_code(v,hwidth,seed,k) for v in a])),axis=1) for k,(b,a) in enumerate(zip(pure_books,arrays)));base=Search(books);rob=tuple(np.concatenate((b[:,:gg],np.stack([fine_code(v,hh,seed,k) for v in a])),axis=1) for k,(b,a) in enumerate(zip(pure_books,arrays)));exa=tuple(np.concatenate((b[:,:gg],np.stack([check_code(v,hh,seed,k) for v in a])),axis=1) for k,(b,a) in enumerate(zip(pure_books,arrays)));rs,es=Search(rob),Search(exa);full=tuple(np.concatenate((a,b[:,gg:]),axis=1) for a,b in zip(rob,exa));shared=Shared(full);early=Early(full);dispatch=Dispatch(full);old_dispatch=OldDispatch(full)
        def qualified(S,B,q,ngeom):
            c,hi,lo=S.solve(q)
            if c is not None:
                bound=np.prod(np.stack([b[j] for b,j in zip(B,c)]),axis=0,dtype=np.int16)
                if int(bound[:ngeom]@q[:ngeom])<.5*ngeom or int(bound[ngeom:]@q[ngeom:])<.5*(len(q)-ngeom):return None
            return c
        for mode in ('shared','early','old_dispatch','dispatch'):
            stats={};timings=[];route_times={};counts=[];routes=dict(geometry_refusal=0,positive_certificate=0,exact_score_refusal=0,fallback=0,direct_weighted=0)
            def encode(v):
                b=np.stack([bipolar(x@r) for x,r in zip(v,R)]);
                if mode=='bound':b=np.concatenate((b[:,:g],np.stack([fine_code(x,hwidth,seed,k) for k,x in enumerate(v)])),axis=1)
                else:b=np.concatenate((b[:,:gg],np.stack([fine_code(x,hh,seed,k) for k,x in enumerate(v)]),np.stack([check_code(x,hh,seed,k) for k,x in enumerate(v)])),axis=1)
                return np.prod(b,axis=0,dtype=np.int16)
            query=[np.frombuffer(view.canonical,dtype='<f8').reshape(5,64) for view,*_ in rows];clean=[encode(v) for v in query]
            for i,(view,source,pin,keys,kind) in enumerate(rows):
                types=('clean','noise10','drift1e-3','ambiguous','stress-erasure','stress-mixed') if kind=='known' else ('clean','noise10','drift1e-3') if kind in ('old','new') else ('unknown',)
                for condition in types:
                    q=clean[i].copy();target=tuple(l.index(k) for l,k in zip(labels,keys)) if kind!='unknown' and condition not in ('ambiguous','stress-erasure','stress-mixed') else None
                    if condition=='noise10':q[np.random.default_rng(seed+w+i).choice(w,w//10,replace=False)]*=-1
                    if condition=='ambiguous':q=q+clean[(i+1)%24]
                    if condition=='stress-erasure':q[np.random.default_rng(seed+w+i+919).choice(w,w//8,replace=False)]=0
                    if condition=='stress-mixed':
                        q=q+clean[(i+2)%24];q[np.random.default_rng(seed+w+i+929).choice(w,w//8,replace=False)]=clean[i][np.random.default_rng(seed+w+i+929).choice(w,w//8,replace=False)]
                    if condition=='drift1e-3':v=query[i]+np.random.default_rng(seed+w+i+444).normal(0,.001,query[i].shape);v=v/np.linalg.norm(v,axis=1,keepdims=True);q=encode(v)
                    t0=time.perf_counter()
                    if mode=='shared':
                        raw=shared.raw(q);a,b=shared.qualified(q,raw);route='full';candidate=None if a is not None and b is not None and a!=b else a if a is not None else b
                    elif mode=='early':
                        candidate,route=early.solve_certified(q)
                    else:
                        candidate,route=(old_dispatch if mode=='old_dispatch' else dispatch).solve_certified(q)
                    elapsed=time.perf_counter()-t0;timings.append(elapsed);route_times.setdefault(route,[]).append(elapsed)
                    if mode!='shared':
                        refraw=shared.raw(q);a,b=shared.qualified(q,refraw);reference=None if a is not None and b is not None and a!=b else a if a is not None else b;assert candidate==reference
                        routes[route]+=1
                    z=stats.setdefault(kind+'-'+condition,dict(correct=0,wrong=0,refused=0,n=0));z['n']+=1
                    if condition.startswith('stress-'):
                        z['accepted_numeric']=z.get('accepted_numeric',0)+int(candidate is not None);z['refused']+=int(candidate is None)
                    elif candidate is None:z['refused']+=1
                    elif candidate==target:z['correct']+=1
                    else:z['wrong']+=1
            result.append(dict(width=w,mode=mode,stats=stats,routes=routes,query_median_seconds=statistics.median(timings),p95=float(np.quantile(timings,.95)),p99=float(np.quantile(timings,.99)),routes_timing={k:dict(n=len(v),median=statistics.median(v),p95=float(np.quantile(v,.95))) for k,v in route_times.items()},evaluated=counts,hypotheses=base.pairs if mode=='bound' else rs.pairs+es.pairs,codebook_bytes=shared.bytes));print(seed,w,mode,stats,routes,flush=True)
    gates=[]
    for w in (256,512):
        a,b,o,c=[r for r in result if r['width']==w];assert a['stats']==b['stats']==o['stats']==c['stats'];c['median_speedup']=b['query_median_seconds']/c['query_median_seconds'];c['p95_speedup']=a['p95']/c['p95'];c['old_p95_ratio']=o['p95']/c['p95'];gates.append(c['median_speedup']>=1/1.05 and c['p95_speedup']>=1/1.05 and c['routes']['fallback']<b['routes']['fallback'])
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,rows=result,gate=all(gates))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P256_tri_erase_dispatch',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
