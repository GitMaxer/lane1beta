import argparse,json,random,time,statistics
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_revocation_factor_p219.search import Search,Receipt
from .veto import Veto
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
SEEDS=(11329,11351,11363,11369)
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
    results=[]
    def source(a,b,i):
        alias,action,d,sense,_=ALIASES[(i*3+1)%8];scope=tuple(SCOPES)[(i+1)%3];r,h,pin=capture_view(a,b,alias,d,scope,bool(i%2));return np.frombuffer(r.canonical,dtype='<f8').reshape(5,64),(a,b,action,d,scope),h,pin
    known=[source(names[(i*3+2)%256],names[(i*5+5)%256],i) for i in range(48)];unknown=[source(UNKNOWN[i],names[(i*5+5)%256],i+48) for i in range(8)];retired_groups=((2,5,8,251),(11,14,17,255));
    for w in (256,512):
        g=w*3//4;hwidth=w-g;rng=np.random.default_rng(seed+w);R=[rng.normal(size=(64,w)) for _ in labels];arrays=tuple(np.stack([m[k] for k in keys]) for m,keys in zip(blocks,labels));pure=tuple(bipolar(a@r) for a,r in zip(arrays,R));books=tuple(np.concatenate((b[:,:g],np.stack([fine_code(v,hwidth,seed,k) for v in a])),axis=1) for k,(b,a) in enumerate(zip(pure,arrays)))
        def encode(v):
            b=np.stack([bipolar(x@r) for x,r in zip(v,R)]);b=np.concatenate((b[:,:g],np.stack([fine_code(x,hwidth,seed,k) for k,x in enumerate(v)])),axis=1);return np.prod(b,axis=0,dtype=np.int16)
        qq=[(encode(v),keys,source_sha,'known') for v,keys,source_sha,_ in known]+[(encode(v),keys,source_sha,'unknown') for v,keys,source_sha,_ in unknown];qq.extend((qq[i][0]+qq[(i+1)%48][0],None,str(i),'ambiguous') for i in range(8));prev=None;cache=None;history=None;historical=None
        for stage,removed in enumerate(((),*retired_groups)):
            S=Search(books if prev is None else None,prev=prev,removed=removed);history=S if prev is None else history;V=Veto(history,S,books);oh=[];out=[];times={'full':[],'refresh':[],'veto':[]};live_wrong=0;counts={k:dict(correct=0,wrong=0,refused=0,n=0) for k in ('known','retired','unknown','ambiguous')};affected=0
            for i,(q,keys,source_sha,kind) in enumerate(qq):
                t=time.perf_counter();ref=S.full(q);times['full'].append(time.perf_counter()-t)
                if prev is None:r=ref
                else:
                    t=time.perf_counter();r,recalc=S.refresh(q,cache[i]);times['refresh'].append(time.perf_counter()-t);affected+=recalc;assert r==ref
                    try:S.refresh(-q,cache[i])
                    except ValueError:pass
                    else:raise AssertionError('foreign query reused')
                    forged=Receipt(cache[i].generation,cache[i].query_sha,cache[i].top)
                    try:S.refresh(q,forged)
                    except ValueError:pass
                    else:raise AssertionError('unminted receipt reused')
                    try:S.result(cache[i])
                    except ValueError:pass
                    else:raise AssertionError('stale winner accepted')
                out.append(r);k=S.result(r)
                if k is not None:
                    bound=np.prod(np.stack([b[j] for b,j in zip(books,k)]),axis=0,dtype=np.int16)
                    if int(bound[:g]@q[:g])<.5*g or int(bound[g:]@q[g:])<.5*hwidth:k=None
                    else:assert k[0] in S.live_a and k[1] in S.live_b
                target=tuple(l.index(k) for l,k in zip(labels,keys)) if kind=='known' else None;category=kind
                if target is not None and (target[0] not in S.live_a or target[1] not in S.live_b):category='retired';target=None
                live_wrong+=k is not None and k!=target
                t=time.perf_counter();z,status,hist=V.read(q,None if historical is None else historical[i]);times['veto'].append(time.perf_counter()-t);oh.append(hist)
                if prev is not None:
                    # Cold historical full recomputation gives the same decision.
                    zz,st,_=V.read(q);assert (z,status)==(zz,st)
                    forged=Receipt(hist.generation,hist.query_sha,hist.top)
                    for bad,bq in ((forged,q),(hist,-q)):
                        try:V.read(bq,bad)
                        except ValueError:pass
                        else:raise AssertionError('unqualified historical witness')
                if z is not None:assert z[0] in S.live_a and z[1] in S.live_b
                c=counts[category];c['n']+=1
                if z is None:c['refused']+=1
                elif z==target:c['correct']+=1
                else:c['wrong']+=1
            med={k:sum(v) if v else None for k,v in times.items()};results.append(dict(width=w,stage=stage,removed=removed,live=len(S.live_a),counts=counts,seconds=med,ratio=med['full']/med['refresh'] if med['refresh'] else None,parity=True,queries=len(qq),recomputed=affected,logical_identity_preserved=True,live_wrong=live_wrong,veto_ratio=med['full']/med['veto']));print(seed,results[-1],flush=True);prev=S;cache=out;historical=oh
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));gate=all(all(v['wrong']==0 and (v['correct']==v['n'] if k=='known' else v['refused']==v['n']) for k,v in r['counts'].items()) and (r['ratio'] is None or r['ratio']>=1.2) for r in results);return dict(seed=seed,physical_ticks=0,rows=results,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P221_revocation_veto',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
