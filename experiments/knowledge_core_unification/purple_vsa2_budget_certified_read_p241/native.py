import argparse,json,random,time,statistics
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_streamed_factor_search_p200.search import Search
from ..purple_vsa2_revocation_factor_p219.search import Search as PairSearch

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
SEEDS=(11669,11681)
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
    names=KNOWN[:128];labels=(names,names,tuple(sorted({x[1] for x in ALIASES})),tuple(sorted(DOMAINS)),tuple(sorted(SCOPES)));blocks=[{} for _ in labels];assert not set(UNKNOWN)&set(names)
    for i in range(len(names)):
        for fit in (0,1):
            alias,action,d,sense,_=ALIASES[(i+fit*3)%8];scope=tuple(SCOPES)[(i+fit)%3];a=names[i];b=names[(i+3+fit*5)%len(names)];r,h,pin=capture_view(a,b,action,d,scope,bool(fit));v=np.frombuffer(r.canonical,dtype='<f8').reshape(5,64);keys=(a,b,action,d,scope)
            for k,(label,x) in enumerate(zip(keys,v)):
                if label in blocks[k]:assert np.array_equal(blocks[k][label],x)
                else:blocks[k][label]=x.copy()
    assert all(set(m)==set(keys) for m,keys in zip(blocks,labels));rows=[]
    for i in range(24):
        alias,action,d,sense,_=ALIASES[(i*3+1)%8];scope=tuple(SCOPES)[(i+1)%3];a=names[(i*3+2)%128];b=names[(i*5+5)%128];r,h,pin=capture_view(a,b,alias,d,scope,bool(i%2));rows.append((r,h,pin,(a,b,action,d,scope),'known'))
    for i,n in enumerate(UNKNOWN):
        alias,action,d,sense,_=ALIASES[(i*5+2)%8];scope=tuple(SCOPES)[(i+2)%3];a=n if i%3!=1 else names[(i*3+2)%128];b=n if i%3==1 else UNKNOWN[(i+11)%96] if i%3==2 else names[(i*5+5)%128];r,h,pin=capture_view(a,b,alias,d,scope,bool(i%2));rows.append((r,h,pin,(a,b,action,d,scope),'unknown'))
    rows=[r for r in rows if r[-1]=='known'];result=[]
    for w in (256,512):
        gg=w//2;hh=w//4;rng=np.random.default_rng(seed+w);R=[rng.normal(size=(64,gg)) for _ in labels];arrays=tuple(np.stack([m[k] for k in keys]) for m,keys in zip(blocks,labels));geoms=tuple(bipolar(a@r) for a,r in zip(arrays,R));rob=tuple(np.concatenate((b,np.stack([fine_code(v,hh,seed,k) for v in a])),axis=1) for k,(b,a) in enumerate(zip(geoms,arrays)));exa=tuple(np.concatenate((b,np.stack([check_code(v,hh,seed,k) for v in a])),axis=1) for k,(b,a) in enumerate(zip(geoms,arrays)));rs,es=PairSearch(rob),PairSearch(exa);full=tuple(np.concatenate((a,b[:,gg:]),axis=1) for a,b in zip(rob,exa))
        def evaluate(q):
            c=[];rscores=[]
            for k,(S,B,Q) in enumerate(((rs,rob,q[:gg+hh]),(es,exa,np.concatenate((q[:gg],q[-hh:]))))):
                receipt=S.full(Q);candidate=S.result(receipt);p=receipt.top
                if candidate is not None:
                    code=np.prod(np.stack([b[j] for b,j in zip(B,candidate)]),axis=0,dtype=np.int16);gscore=int(code[:gg]@Q[:gg]);hscore=int(code[gg:]@Q[gg:]);
                    if gscore<.5*gg or hscore<.5*hh:candidate=None
                else:gscore=hscore=0
                radius=-1 if candidate is None else int(np.floor(min((p.hi-.5*len(Q))/2,(p.hi-p.lo-.15*len(Q))/4,(gscore-.5*gg)/2,(hscore-.5*hh)/2)));c.append(candidate);rscores.append((radius,p))
            a,b=c;out=None if a is not None and b is not None and a!=b else a if a is not None else b;return out,c,rscores
        rows_out=[];counts={}
        for i,(view,h,pin,keys,kind) in enumerate(rows):
            v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);q=np.prod(np.stack([np.concatenate((bipolar(x@r),fine_code(x,hh,seed,k),check_code(x,hh,seed,k))) for k,(x,r) in enumerate(zip(v,R))]),axis=0,dtype=np.int16);target=tuple(l.index(k) for l,k in zip(labels,keys));base,c,z=evaluate(q);assert base==target;targets=[]
            for _,p in z:
                runner=p.runner if p.winner==target else p.winner;rr=np.prod(np.stack([b[j] for b,j in zip(full,runner)]),axis=0,dtype=np.int16);targets.append(np.flatnonzero(rr!=q))
            tests=[]
            for k in (0,w//40,w//20,w//10,w//5):
                for mode in ('random','toward_robust','toward_exact'):
                    rng2=np.random.default_rng(seed+w+i+k);idx=rng2.permutation(w) if mode=='random' else np.concatenate((targets[0 if mode=='toward_robust' else 1],np.setdiff1d(np.arange(w),targets[0 if mode=='toward_robust' else 1])));qq=q.copy();qq[idx[:k]]*=-1;ans,c,z=evaluate(qq);radii=[r for r,p in z];guaranteed=ans if ans is not None and max(radii)>=k else None
                    assert guaranteed is None or guaranteed==target
                    key=str(k)+'-'+mode;d=counts.setdefault(key,dict(n=0,unguarded_correct=0,unguarded_wrong=0,certified_correct=0,certified_wrong=0));d['n']+=1;d['unguarded_correct']+=ans==target;d['unguarded_wrong']+=ans is not None and ans!=target;d['certified_correct']+=guaranteed==target;d['certified_wrong']+=guaranteed is not None and guaranteed!=target
                    tests.append(dict(k=k,mode=mode,standard_correct=ans==target,standard_wrong=ans is not None and ans!=target,certified_correct=guaranteed==target,certified_refused=guaranteed is None,radii=radii))
            rows_out.append(dict(source=h,tests=tests))
        # Unknown source origin is not covered by the theorem. Check independent open-set behavior.
        unknown=0;unknown_cert=0;source_refused=0
        for i,n in enumerate(UNKNOWN[:24]):
            alias,action,d,sense,_=ALIASES[i%8];scope=tuple(SCOPES)[i%3]
            try:view,_,_=capture_view(n,names[i%len(names)],alias,d,scope,bool(i%2))
            except ValueError as exc:
                if 'ambiguous mention boundary' not in str(exc):raise
                source_refused+=1;continue
            v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);q=np.prod(np.stack([np.concatenate((bipolar(x@r),fine_code(x,hh,seed,k),check_code(x,hh,seed,k))) for k,(x,r) in enumerate(zip(v,R))]),axis=0,dtype=np.int16);ans,c,z=evaluate(q);unknown+=ans is not None;unknown_cert+=ans is not None and max(r for r,p in z)>=w//40
        result.append(dict(width=w,rows=rows_out,counts=counts,unknown_total=24,unknown_source_refused=source_refused,unknown_standard=unknown,unknown_certified_2_5pct=unknown_cert,gate=True));print(seed,w,counts,unknown,unknown_cert,flush=True)
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));return dict(seed=seed,physical_ticks=0,rows=result,gate=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P241_budget_certified_read',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
