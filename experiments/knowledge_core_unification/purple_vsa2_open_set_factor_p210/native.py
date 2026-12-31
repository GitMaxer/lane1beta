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
SEEDS=(11179,11183)
UNKNOWN=('Taliana','Milar','Hectorine','Luciana','Selenia','Noral','Rutha','Tomasa','Ionara','Valentina','Annalissa','Maximiliana','Genevieva','Zarah','Ottomar','Arian')+tuple(f'Vel{chr(97+i//8)}{chr(105+i%8)}' for i in range(32))
def certify(view,expected_pin,arrays,candidate):
    if type(view) is not View or view.status!='candidate_only' or view.source_pin!=expected_pin or candidate is None or type(candidate) is not tuple or len(candidate)!=5 or any(type(j) is not int or not 0<=j<len(a) for a,j in zip(arrays,candidate)):return False
    v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);return all(np.array_equal(v[k],arrays[k][j]) for k,j in enumerate(candidate))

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
        rng=np.random.default_rng(seed+w);R=[rng.normal(size=(64,w)) for _ in labels];arrays=tuple(np.stack([m[k] for k in keys]) for m,keys in zip(blocks,labels));books=tuple(bipolar(a@r) for a,r in zip(arrays,R));solver=Search(books);known=unknown=wrong=cert_unknown=cert_known=first_loss=project_collision=0;unknown_rows=[]
        for view,h,pin,keys,kind in rows:
            v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);vq=np.stack([bipolar(x@r) for x,r in zip(v,R)]);q=np.prod(vq,axis=0,dtype=np.int16);candidate,hi,lo=solver.solve(q);bound=candidate is not None;certificate=certify(view,pin,arrays,candidate)
            if kind=='known':
                target=tuple(l.index(k) for l,k in zip(labels,keys));known+=candidate==target;cert_known+=certificate and candidate==target;wrong+=bound and candidate!=target
            else:
                unknown+=bound;cert_unknown+=certificate
                for k in (0,1):
                    if keys[k] not in labels[k]:
                        raw=bool(np.any(np.all(arrays[k]==v[k],axis=1)));quant=bool(np.any(np.all(books[k]==vq[k],axis=1)));first_loss+=raw;project_collision+=quant and not raw
                unknown_rows.append(dict(source=h,bound=bound,certificate=bool(certificate),top=hi,margin=hi-lo))
            assert not certify(view,'0'*64,arrays,candidate)
        result.append(dict(width=w,known=known,cert_known=cert_known,known_wrong=wrong,unknown_bound=unknown,unknown_cert=cert_unknown,raw_unknown_collisions=first_loss,quantized_unknown_collisions=project_collision,unknown_rows=unknown_rows,gate=known==cert_known==24 and not wrong and not cert_unknown));print(seed,w,{k:v for k,v in result[-1].items() if k!='unknown_rows'},flush=True)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,rows=result,gate=all(r['gate'] for r in result))
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P210_open_set_factor',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
