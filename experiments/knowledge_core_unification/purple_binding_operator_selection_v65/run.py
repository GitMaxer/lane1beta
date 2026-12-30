"""P65 detached actual native source projections + D64 operator selection."""
from __future__ import annotations
import argparse,collections,gzip,hashlib,itertools,json
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import sdr
from ziwago.cognition.language import role_vsa as native
from operators import *

PINS={'archive':'218071e21e0f1b307dab67011cd00fcd25d23bccb6a716b6e40b2c82f8ed8b6a',
      'native_role':'aeb74f2ed92a85225a600cb8bff7c874d5b8c861715481a435b5f32885a962ed',
      'native_encoder':'d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b',
      'vocab':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783',
      'merges':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
ROLE_IDS=(5797,2223,17800,2134);ROLE_NAMES=('Ġagent','Ġaction','Ġrecipient','Ġobject')
ACT=(5679,11864,17555);PASS=(3940,8672,17455)
PANELS=('bipolar','actual_role_literal')
TOL=1e-6


def sha(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()
def native_signature(e):return [sha(getattr(e,k).detach().numpy().tobytes()) for k in ('base_active_bins','w_proj','module_offsets')]+[sha(canon(e.bpe_children)),sha(canon(e.vocab))]


def parse(ids,f):
    require(ids[0]==383 and ids[-1]==13,'grammar')
    body=ids[1:-1]
    if ACT[f] in body:
        i=body.index(ACT[f]);require(body[i+1]==262,'active separator');a,p=body[:i],body[i+2:]
    else:
        i=body.index(318);require(body[i:i+4]==[318,PASS[f],416,262],'passive separator');p,a=body[:i],body[i+4:]
    require(bool(a)and bool(p),'nonempty native span')
    return (tuple(a),(ACT[f],),tuple(p),(13,))


def native_source(e,span):
    code=torch.stack([e.encode_token_id(i).detach().float() for i in span]).amax(dim=0)
    require(code.shape==(2048,) and bool(((code==0)|(code==1)).all()),'actual native binary code')
    idx=torch.nonzero(code>0,as_tuple=False).flatten()
    require(idx.numel()>0,'nonempty native source')
    raw=e.w_proj[:,idx].sum(dim=-1).detach().numpy().copy()
    if len(span)==1:require(raw.tobytes()==e.project_token_to_cortex(span[0]).detach().numpy().tobytes(),'native single-token projection')
    require(raw.shape==(64,) and np.all(np.isfinite(raw)),'actual native D64 projection')
    return code,raw,unit(raw)


def load(archive,assets):
    files={'archive':archive,'native_role':Path(native.__file__),'native_encoder':Path(sdr.__file__),'vocab':assets/'vocab.json','merges':assets/'merges.txt'}
    for k,p in files.items():require(sha(p.read_bytes())==PINS[k],k+' hash')
    torch.set_num_threads(1)
    enc={s:CompositionalVSABPEEncoder(str(files['vocab']),str(files['merges']),seed=s) for s in (71,72)}
    for e in enc.values():require(tuple(e.vocab[n] for n in ROLE_NAMES)==ROLE_IDS,'exact native role-name literals')
    cases={s:[] for s in enc};count=0
    with gzip.open(archive) as f:
        for i,row in enumerate(json.load(f)['results']):
            if row['kind']!='replacement':continue
            for j,r in enumerate(row['raw_guard']['rows']):
                f0=parse(r['ids'],row['family']);cases[row['seed']].append((i,j,f0))
            count+=1
    require(count==60 and [len(cases[s]) for s in enc]==[60,60],'frozen actual replacement cases')
    return enc,cases


def stats(x):
    if not len(x):return None
    a=np.asarray(x,dtype=np.float64)
    require(np.all(np.isfinite(a)),'finite result statistics')
    return {k:float(v) for k,v in zip(('min','p05','median','p95','max'),np.quantile(a,[0,.05,.5,.95,1]))}


def cleanup(q,book,target):
    q=vec(q).astype(np.float64);n=np.linalg.norm(q)
    if n==0:return False,None,False
    score=book@q/n
    target=int(target);rival=np.max(np.delete(score,target));margin=float(score[target]-rival)
    return bool(margin>TOL),margin,bool(abs(margin)<=TOL)


def top2(q,book,a,b):
    if a==b:return False,None
    q=vec(q).astype(np.float64);n=np.linalg.norm(q)
    if n==0:return False,None
    score=book@q/n;target=min(score[a],score[b]);m=float(target-np.max(np.delete(score,[a,b])))
    return bool(m>TOL),m


class Acc:
    def __init__(self):self.c=collections.Counter();self.v=collections.defaultdict(list)
    def value(self,key,v):
        if v is not None:self.v[key].append(v)
        else:self.c[key+'_unavailable']+=1
    def read(self,key,q,book,target):
        ok,m,tie=cleanup(q,book,target);self.c[key+'_n']+=1;self.c[key+'_correct']+=int(ok);self.c[key+'_ties']+=int(tie);self.value(key+'_margin',m);return ok
    def summary(self):return {'counts':dict(self.c),'stats':{k:stats(x) for k,x in self.v.items()}}


def book_for(e,frames):
    spans=tuple(sorted({t for _,_,frame in frames for t in frame}))
    sources={s:native_source(e,s) for s in spans}
    book=np.stack([sources[s][2] for s in spans]).astype(np.float64)
    # No exact aliases removed: strict cleanup will penalize them.
    raw_hashes={s:sha(sources[s][1].tobytes()) for s in spans}
    return spans,sources,book,raw_hashes


def make_keys(e,seed,panel):
    if panel=='bipolar':
        rng=np.random.default_rng(20261230+seed)
        return (rng.integers(0,2,size=(4,64),dtype=np.int8).astype(np.float32)*2-1)/8
    return np.stack([native_source(e,(i,))[2] for i in ROLE_IDS])


def source_inventory(e,frames,spans,sources,book,raw_hashes):
    c=collections.Counter();actual_pairs=set();ag=set();re=set()
    for _,_,f in frames:
        c['stock_frames']+=1;codes={r:sources[s][0] for r,s in zip(ROLES,f)}
        for r in ROLES:
            got=native.role_trace(codes,r);target=native.k_wta_by_block(codes[r]).reshape_as(got)
            c['stock_2048_known_frame_role_exact']+=int(torch.equal(got,target));c['stock_2048_role_reads']+=1
        ag.add(f[0]);re.add(f[2]);actual_pairs.add((f[0],f[2]))
    held=sorted((x,y) for x in ag for y in re if x!=y and (x,y) not in actual_pairs)
    c['observed_unique_directed_pairs']=len(actual_pairs);c['held_directed_conjunctions']=len(held)
    c['book_spans']=len(spans);c['exact_raw_projection_unique']=len(set(raw_hashes.values()))
    c['exact_normalized_projection_unique']=len({sources[s][2].tobytes() for s in spans})
    c['actual_agent_spans']=len(ag);c['actual_recipient_spans']=len(re)
    return dict(c),held,actual_pairs


def norm(x):return float(np.linalg.norm(vec(x).astype(np.float64)))


def audit_arm(mode,keys,frames,spans,sources,book,held,e):
    a=Acc();lookup_idx={s:i for i,s in enumerate(spans)};data={s:sources[s][2] for s in spans}
    # Same exact actual data, same role-key inventory/panel, no fitted matrix.
    def b(x,j):return bind(mode,x,keys[j],j)
    def u(c,j):return adjoint(mode,c,keys[j],j)
    def source(s):return data[s]
    for j,key in enumerate(keys):
        sv=spectrum(mode,key,j);a.value('role_sigma_min',float(sv.min()));a.value('role_sigma_max',float(sv.max()))
        a.value('role_condition',float(sv.max()/sv.min()) if sv.min()>0 else None)
        a.value('role_orthogonality_error',float(np.max(np.abs(sv**2-1))))
        if mode=='orthogonal_vtb':
            q=orth_matrix(key).astype(np.float64);a.value('measured_QtQ_error',float(np.linalg.norm(q.T@q-np.eye(8),ord=2)))
    def pair_read(x,y,prefix):
        q=b(source(x),0)+b(source(y),2)
        r0=a.read(prefix+'_agent',u(q,0),book,lookup_idx[x]);r2=a.read(prefix+'_recipient',u(q,2),book,lookup_idx[y])
        a.c[prefix+'_pairs_n']+=1;a.c[prefix+'_pairs_both']+=int(r0 and r2)
        return q
    # Complete same-book relation/filler collision panel. Normalize only for
    # cosine measurements, never replace the actual bound term in a bundle.
    raw_grid=np.stack([np.stack([b(source(s),j)for s in spans])for j in range(4)]).astype(np.float64)
    rn=np.linalg.norm(raw_grid,axis=-1,keepdims=True)
    require(np.all(rn>0),'nonzero grid bound')
    g=raw_grid/rn;orig=book@book.T;N=len(spans);tri=np.triu_indices(N,1)
    for i in range(4):
        same=g[i]@g[i].T
        a.value('within_role_max_gram_drift',float(np.max(np.abs(same-orig))))
        for co in same[tri]:
            a.value('within_role_cosine',float(co));a.c['within_role_pairs']+=1;a.c['within_role_near985']+=int(co>=.985)
        for j in range(i):
            cross=g[i]@g[j].T
            for co in cross.diagonal():
                a.value('cross_role_same_filler_cosine',float(co));a.c['cross_role_same_filler_pairs']+=1
                a.c['cross_role_same_filler_near985']+=int(co>=.985)
            for co in cross[~np.eye(N,dtype=bool)]:
                a.value('cross_role_different_filler_cosine',float(co));a.c['cross_role_different_filler_pairs']+=1
                a.c['cross_role_different_filler_near985']+=int(co>=.985)
    for i,_,f in frames:
        vals=[source(s) for s in f];terms=[b(x,j) for j,x in enumerate(vals)]
        full=np.sum(np.stack(terms),axis=0,dtype=np.float32)
        ok=[]
        for j,(s,x,z) in enumerate(zip(f,vals,terms)):
            q=u(z,j);a.value('single_adj_relative_error',relative_error(q,x));a.value('single_bound_norm',norm(z))
            a.read('single_adj',q,book,lookup_idx[s])
            inv=guarded_inverse(mode,z,keys[j],j);a.c['single_guarded_inverse_n']+=1
            if inv is None:a.c['single_guarded_inverse_refused']+=1
            else:
                a.value('single_guarded_relative_error',relative_error(inv,x));a.read('single_guarded',inv,book,lookup_idx[s])
            r=a.read('full4',u(full,j),book,lookup_idx[s]);ok.append(r)
        a.c['full4_frames_n']+=1;a.c['full4_all_roles']+=int(all(ok))
        q=pair_read(f[0],f[2],'observed2')
        swapped=list(f);swapped[0],swapped[2]=f[2],f[0]
        swapfull=np.sum(np.stack([b(source(s),j)for j,s in enumerate(swapped)]),axis=0,dtype=np.float32)
        a.c['swap_n']+=1;a.c['swap_exact_equal']+=int(full.tobytes()==swapfull.tobytes())
        co=cosine(full,swapfull);a.value('swap_cosine',co);a.c['swap_near_alias']+=int(co is not None and co>=.999999)
        p0=a.read('swap_agent',u(swapfull,0),book,lookup_idx[swapped[0]])
        p2=a.read('swap_recipient',u(swapfull,2),book,lookup_idx[swapped[2]])
        a.c['swap_pair_both']+=int(p0 and p2)
        # Same role and two different source spans: top2 both required against
        # all distractor spans; no forced candidate count in primary cleanup.
        if f[0]!=f[2]:
            mixed=b(vals[0],0)+b(vals[2],0)
            same,m=top2(u(mixed,0),book,lookup_idx[f[0]],lookup_idx[f[2]])
            a.c['same_role_distinct_n']+=1;a.c['same_role_distinct_top2']+=int(same);a.value('same_role_two_margin',m)
            a.c['same_role_reverse_order_alias']+=int(mixed.tobytes()==(b(vals[2],0)+b(vals[0],0)).tobytes())
        repeat=terms[0]+terms[0]
        a.c['same_role_repeat_n']+=1;a.c['raw_repeat_twice_exact']+=int(repeat.tobytes()==(2*terms[0]).tobytes())
        a.value('repeat_vs_single_cosine',cosine(repeat,terms[0]))
    for x,y in held:pair_read(x,y,'held2')
    # Real variable×variable pairs: one vote per observed directed span pair,
    # not repeated archive rows. No arbitrary role vector in native-style map.
    for x,y in sorted({(f[0],f[2]) for _,_,f in frames}):
        if mode=='native_style':continue
        xx,yy=source(x),source(y);z=bind(mode,xx,yy);swap=bind(mode,yy,xx)
        a.c['arbitrary_order_n']+=1;a.c['arbitrary_order_equal']+=int(z.tobytes()==swap.tobytes());co=cosine(z,swap);a.value('arbitrary_order_cosine',co)
        a.c['arbitrary_order_near_alias']+=int(co is not None and co>=.999999)
        q=adjoint(mode,z,yy);a.read('arbitrary_forward_adj',q,book,lookup_idx[x]);a.value('arbitrary_forward_error',relative_error(q,xx))
        inv=guarded_inverse(mode,z,yy);a.c['arbitrary_guarded_inv_n']+=1
        if inv is None:a.c['arbitrary_guarded_inv_refused']+=1
        else:a.value('arbitrary_guarded_error',relative_error(inv,xx));a.read('arbitrary_guarded',inv,book,lookup_idx[x])
        if mode in ('map','octonion','vtb'):
            q=reverse_adjoint(mode,z,xx);a.read('arbitrary_reverse_adj',q,book,lookup_idx[y]);a.value('arbitrary_reverse_error',relative_error(q,yy))
    # Each source span, fixed depth path 1–8. Exact known key at every step,
    # only reverse adjoints, no cleanup between steps to hide amplification.
    path=(0,1,2,0,3,1,0,2)
    for s in spans:
        x=source(s);q=x
        for depth,j in enumerate(path,1):
            q=b(q,j);key='depth'+str(depth);a.value(key+'_bound_norm',norm(q));r=q
            for k in reversed(path[:depth]):r=u(r,k)
            a.value(key+'_terminal_inverse_error',relative_error(r,x));a.read(key+'_cleanup',r,book,lookup_idx[s])
            if depth>1:
                rev=x
                for k in reversed(path[:depth]):rev=b(rev,k)
                co=cosine(q,rev);a.value(key+'_reverse_cosine',co);a.c[key+'_reversal_n']+=1
                a.c[key+'_reversal_near_alias']+=int(co is not None and co>=.999999)
        # Parentheses differ for continuous vector-binding arms; no direct
        # native-style counterpart. Distinguish from learned order.
        if mode!='native_style':
            left=bind(mode,bind(mode,x,keys[0]),keys[1]);right=bind(mode,x,bind(mode,keys[0],keys[1]));a.value('parenthesization_cosine',cosine(left,right));a.c['parenthesization_n']+=1
            a.c['parenthesization_near_alias']+=int(cosine(left,right)>=.999999)
    # Exact upstream native union ordering alias; same q under each deterministic map.
    _,raw0,x0=native_source(e,(1097,26419));_,raw1,x1=native_source(e,(26419,1097))
    require(raw0.tobytes()==raw1.tobytes(),'upstream union alias fixture')
    for j in range(4):
        a.c['known_upstream_alias_n']+=1;a.c['known_upstream_alias_retained']+=int(b(x0,j).tobytes()==b(x1,j).tobytes())
    return a.summary()


def run(enc,cases):
    out={'scope':'detached actual native 64D BPE union projection inputs; exact arithmetic comparison only; no owner/SLL/answer authority or mutation',
         'pins':PINS,'torch':torch.__version__,'native_role_operator_sha':native.operator_sha256(),'seeds':{},
         'storage':{'D64_fp32_term_bundle_bytes':256,'role_vector_inventory_per_panel_bytes':1024,
                    'octonion_shared_sparse_table_bytes':int(J.nbytes+Z.nbytes),'fixed_native_style_masks_bytes':sum(x.nbytes for x in MASK),
                    'orthogonal_per_call_matrix_bytes':256,'vtb_per_call_matrix_bytes':256,
                    'scope':'no extra persistent learned matrices or enlarged tensor representation; candidate book same per seed; fixed recipe/shared table overhead separate; arithmetic and transient buffers differ'}}
    enc_prior={s:native_signature(e) for s,e in enc.items()}
    for s,e in enc.items():
        frames=cases[s];spans,sources,book,hashes=book_for(e,frames);info,held,observed=source_inventory(e,frames,spans,sources,book,hashes)
        result={'inventory':info,'book_spans':[list(x) for x in spans],'raw_projection_sha256':[hashes[x]for x in spans],
                'held_pairs_sha256':sha(canon(held)),'observed_pairs_sha256':sha(canon(sorted(observed))),
                'book_fp32_logical_bytes':len(spans)*64*4,'book_audit_float64_bytes':int(book.nbytes),'panels':{}}
        for panel in PANELS:
            keys=make_keys(e,s,panel);result['panels'][panel]={'key_sha256':[sha(k.tobytes()) for k in keys],
                'arms':{mode:audit_arm(mode,keys,frames,spans,sources,book,held,e) for mode in ARMS}}
        out['seeds'][str(s)]=result
    out['encoder_static_tables_exact']=sum(native_signature(enc[s])==sig for s,sig in enc_prior.items());require(out['encoder_static_tables_exact']==2,'source mutation')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('assets',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();enc,cases=load(a.archive,a.assets);a.out.write_text(json.dumps(run(enc,cases),sort_keys=True,indent=2,allow_nan=False)+'\n')
