import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_streamed_factor_search_p200.search import Search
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
SEEDS=(11197,11201)
UNKNOWN=('Taliana','Milar','Hectorine','Luciana','Selenia','Noral','Rutha','Tomasa','Ionara','Valentina','Annalissa','Maximiliana','Genevieva','Zarah','Ottomar','Arian')+tuple(f'Vel{chr(97+i//8)}{chr(105+i%8)}' for i in range(32))
def certify(view,expected_pin,arrays,candidate):
    if type(view) is not View or view.status!='candidate_only' or view.source_pin!=expected_pin or candidate is None or type(candidate) is not tuple or len(candidate)!=5 or any(type(j) is not int or not 0<=j<len(a) for a,j in zip(arrays,candidate)):return False
    v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);return all(np.array_equal(v[k],arrays[k][j]) for k,j in enumerate(candidate))

def check_code(v,width,seed,role):
    h=sha256(seed.to_bytes(8,'little')+role.to_bytes(2,'little')+np.asarray(v,dtype='<f8').tobytes()).digest();bits=np.unpackbits(np.frombuffer(h,dtype=np.uint8),bitorder='little')[:width].astype(np.int16);return 1-2*bits

def run(core,seed):
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin)
    def capture_view(a,b,action,d,scope,passive=False):
        x,y=(b,a) if passive else (a,b);mid='was '+action+' by' if passive else action;_,v,sp,h=capture(core,x,y,mid,DOMAINS[d][0 if not passive else 1]+SCOPES[scope]);r=project(G,L,D,S,J,aware,v,sp,ContextReceipt.from_observation(scope,h,v,sp),expected_source=h,expected_pins=pins);assert r.status=='candidate_only';return r,h,input_pin(v,sp)
    names=NAMES;labels=(names,names,tuple(sorted({x[1] for x in ALIASES})),tuple(sorted(DOMAINS)),tuple(sorted(SCOPES)));blocks=[{} for _ in labels];assert not set(UNKNOWN)&set(names)
    for i in range(len(names)):
        for fit in (0,1):
            alias,action,d,sense,_=ALIASES[(i+fit*3)%8];scope=tuple(SCOPES)[(i+fit)%3];a=names[i];b=names[(i+3+fit*5)%len(names)];r,h,pin=capture_view(a,b,action,d,scope,bool(fit));v=np.frombuffer(r.canonical,dtype='<f8').reshape(5,64);keys=(a,b,action,d,scope)
            for k,(label,x) in enumerate(zip(keys,v)):
                if label in blocks[k]:assert np.array_equal(blocks[k][label],x)
                else:blocks[k][label]=x.copy()
    assert all(set(m)==set(keys) for m,keys in zip(blocks,labels));rows=[]
    for i in range(24):
        alias,action,d,sense,_=ALIASES[(i*3+1)%8];scope=tuple(SCOPES)[(i+1)%3];a=names[(i*3+2)%64];b=names[(i*5+5)%64];r,h,pin=capture_view(a,b,alias,d,scope,bool(i%2));rows.append((r,h,pin,(a,b,action,d,scope),'known'))
    for i,n in enumerate(UNKNOWN):
        alias,action,d,sense,_=ALIASES[(i*5+2)%8];scope=tuple(SCOPES)[(i+2)%3];a=n if i%3!=1 else names[(i*3+2)%64];b=n if i%3==1 else UNKNOWN[(i+11)%48] if i%3==2 else names[(i*5+5)%64];r,h,pin=capture_view(a,b,alias,d,scope,bool(i%2));rows.append((r,h,pin,(a,b,action,d,scope),'unknown'))
    result=[]
    for w in (256,512):
        g=w*3//4;hwidth=w-g;rng=np.random.default_rng(seed+w);R=[rng.normal(size=(64,w)) for _ in labels];arrays=tuple(np.stack([m[k] for k in keys]) for m,keys in zip(blocks,labels));pure_books=tuple(bipolar(a@r) for a,r in zip(arrays,R));hybrid_books=tuple(np.concatenate((b[:,:g],np.stack([check_code(v,hwidth,seed,k) for v in a])),axis=1) for k,(b,a) in enumerate(zip(pure_books,arrays)));solvers={'pure':Search(pure_books),'hybrid':Search(hybrid_books)};queries=[]
        for view,source,pin,keys,kind in rows:
            v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);q0=np.stack([bipolar(x@r) for x,r in zip(v,R)]);q1=np.concatenate((q0[:,:g],np.stack([check_code(x,hwidth,seed,k) for k,x in enumerate(v)])),axis=1);queries.append((np.prod(q0,axis=0,dtype=np.int16),np.prod(q1,axis=0,dtype=np.int16),keys,kind,source))
        for mode,solver in solvers.items():
            column=0 if mode=='pure' else 1;books=pure_books if mode=='pure' else hybrid_books;stats={k:dict(correct=0,wrong=0,refused=0,n=0) for k in ('clean','noise10','ambiguous','unknown')};receipts=[]
            for i,rec in enumerate(queries):
                keys,kind,source=rec[2:];types=('clean','noise10','ambiguous') if kind=='known' else ('unknown',)
                for condition in types:
                    q=rec[column].copy();target=tuple(l.index(k) for l,k in zip(labels,keys)) if kind=='known' and condition!='ambiguous' else None
                    if condition=='noise10':q[np.random.default_rng(seed+w+i).choice(w,w//10,replace=False)]*=-1
                    if condition=='ambiguous':q=q+queries[(i+1)%24][column]
                    candidate,hi,lo=solver.solve(q);rail=None;pre=bool(candidate is not None)
                    if mode=='hybrid' and candidate is not None:
                        bound=np.prod(np.stack([b[j] for b,j in zip(books,candidate)]),axis=0,dtype=np.int16);rail=(int(bound[:g]@q[:g]),int(bound[g:]@q[g:]));
                        if rail[0]<.5*g or rail[1]<.5*hwidth:candidate=None
                    z=stats[condition];z['n']+=1
                    if candidate is None:z['refused']+=1
                    elif candidate==target:z['correct']+=1
                    else:z['wrong']+=1
                    if condition=='unknown':receipts.append(dict(source=source,pre=pre,accepted=candidate is not None,top=hi,margin=hi-lo,rail=rail))
            result.append(dict(width=w,mode=mode,split=(g,hwidth) if mode=='hybrid' else (w,0),stats=stats,unknown_rows=receipts));print(seed,w,mode,stats,flush=True)
    gates=[]
    for w in (256,512):
        p,z=[x for x in result if x['width']==w];s=z['stats'];gates.append(s['clean']['correct']==24 and s['noise10']['correct']==24 and s['ambiguous']['refused']==24 and not s['unknown']['wrong'] and s['unknown']['wrong']<=p['stats']['unknown']['wrong'])
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,rows=result,gate=all(gates))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P211_dual_rail_factor',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
