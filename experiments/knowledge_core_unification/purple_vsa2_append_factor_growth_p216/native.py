import argparse,json,random,time,statistics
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
SEEDS=(11287,11299)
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
    # All catalogue observations are admitted into separate immutable prefixes;
    # no future row can supply a prior-generation codebook.
    result=[];stages=(32,64,128,256)
    def source(a,b,i):
        alias,action,d,sense,_=ALIASES[(i*3+1)%8];scope=tuple(SCOPES)[(i+1)%3];r,h,pin=capture_view(a,b,alias,d,scope,bool(i%2));return np.frombuffer(r.canonical,dtype='<f8').reshape(5,64),(a,b,action,d,scope),h,pin
    old=[source(names[(i*3+2)%32],names[(i*5+5)%32],i) for i in range(24)];new={};upcoming={}
    for size in stages:
        startidx=0 if size==32 else size//2;count=size-startidx
        new[size]=[source(names[startidx+(i*3+2)%count],names[startidx+(i*5+5)%count],i+24) for i in range(24)]
        if size!=256:
            upcoming[size]=[source(names[size+i],names[(i*5+5)%size],i+48) for i in range(8)]
        else:upcoming[size]=[source(UNKNOWN[i],names[(i*5+5)%size],i+48) for i in range(8)]
    for w in (256,512):
        g=w*3//4;hwidth=w-g;rng=np.random.default_rng(seed+w);R=[rng.normal(size=(64,w)) for _ in labels];old_signal={};old_arrays={};old_pins={};prev_stage=None
        for size in stages:
            stage_labels=(names[:size],names[:size],*labels[2:]);arrays=tuple(np.stack([m[k] for k in keys]) for m,keys in zip(blocks,stage_labels));pure=tuple(bipolar(a@r) for a,r in zip(arrays,R));fine=tuple(np.concatenate((b[:,:g],np.stack([fine_code(v,hwidth,seed,k) for v in a])),axis=1) for k,(b,a) in enumerate(zip(pure,arrays)))
            for mode,books in (('pure',pure),('fine',fine)):
                solver=Search(books);gen=sha256(repr((stage_labels,seed,w,mode,tuple(sha256(a.astype('<f8').tobytes()).hexdigest() for a in arrays))).encode()).hexdigest();prev=old_pins.get(mode);assert prev!=gen;old_pins[mode]=gen
                if mode in old_arrays:
                    before=old_arrays[mode];assert all(np.array_equal(a[:len(b)],b) for a,b in zip(books,before))
                old_arrays[mode]=tuple(b.copy() for b in books)
                def encoded(v):
                    b=np.stack([bipolar(x@r) for x,r in zip(v,R)]);
                    if mode=='fine':b=np.concatenate((b[:,:g],np.stack([fine_code(x,hwidth,seed,k) for k,x in enumerate(v)])),axis=1)
                    return np.prod(b,axis=0,dtype=np.int16)
                def read(q,expected):
                    if expected!=gen:return None,'stale',None
                    k,hi,lo=solver.solve(q)
                    if mode=='fine' and k is not None:
                        bound=np.prod(np.stack([b[j] for b,j in zip(books,k)]),axis=0,dtype=np.int16)
                        if int(bound[:g]@q[:g])<.5*g or int(bound[g:]@q[g:])<.5*hwidth:k=None
                    return k,'candidate_only' if k is not None else 'refused',hi-lo
                stats={};allsets=[('old',old,True),('new',new[size],True),('unknown',upcoming[size],False)]
                if prev_stage is not None:allsets.append(('newly_registered',upcoming[prev_stage],True))
                for name,rows,known in allsets:
                    correct=wrong=refused=0;margins=[]
                    for i,(v,keys,source_sha,view_pin) in enumerate(rows):
                        q=encoded(v);t=tuple(l.index(k) for l,k in zip(stage_labels,keys)) if known else None
                        code_key=(mode,source_sha)
                        if code_key in old_signal:assert q.tobytes()==old_signal[code_key]
                        old_signal[code_key]=q.tobytes()
                        if prev is not None:assert read(q,prev)[1]=='stale'
                        k,status,margin=read(q,gen);margins.append(margin)
                        if k is None:refused+=1
                        elif k==t:correct+=1
                        else:wrong+=1
                    stats[name]=dict(n=len(rows),correct=correct,wrong=wrong,refused=refused,min_margin=min(margins),median_margin=float(np.median(margins)))
                result.append(dict(width=w,stage=size,mode=mode,stats=stats,generation=gen,previous_generation=prev,signal_exact=True,codebook_bytes=solver.bytes,hypotheses=solver.pairs));print(seed,w,size,mode,stats,flush=True)
            prev_stage=size
    assert start==(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));gate=all(all(v['wrong']==0 and (v['refused']==v['n'] if k=='unknown' else v['correct']==v['n']) for k,v in x['stats'].items()) for x in result if x['mode']=='fine');return dict(seed=seed,physical_ticks=0,rows=result,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed);a.out.write_text(json.dumps(dict(scope='P216_append_factor_growth',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
