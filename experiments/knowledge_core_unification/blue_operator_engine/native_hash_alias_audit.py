"""Read-only algebraic audit of archived native TensorSketch/HKB paths.
No native core, physical tick, outcome scoring, training, or candidate tuning.
Reconstruct immutable hash tables and assess structural role CountSketch rank.
Finite archived source galleries only independently describe observed subspace.
"""
from __future__ import annotations
import argparse,collections,json,lzma
from pathlib import Path
from hashlib import sha256
import numpy as np
from .native_operator_bank import OperatorKernel,KernelReader
from .native_operator import WIDTH,K
from .engine import OperatorBank,KnowledgeFrame
from .tensor_sketch import TensorSketch
from ..blue_zone_activation.geometry import Geometry

SEEDS=(12149,12157,13843,13853)
SPEC={'p01':(24,24,3),'p02':(24,16,6),'p12':(24,16,26),'abc':(64,16,123)}
PAGES={3:('p01',),4:('p02',),5:('p12',),7:('p01','abc')}
ROLE={'p01':(0,1),'p02':(0,2),'p12':(1,2)}
NAMES=('object','relation','context')

def req(x,msg):
    if not x:raise RuntimeError(msg)

def filehash(p):return sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(lzma.decompress(Path(p).read_bytes()))
def matrix(h,s,width):
    m=np.zeros((width,len(h)));m[np.asarray(h),np.arange(len(h))]=s;return m

def side(h,s,width):
    h=np.asarray(h);s=np.asarray(s);groups={}
    for i,(b,v)in enumerate(zip(h,s)):groups.setdefault(int(b),[]).append((i,int(v)))
    duplicate={str(b):rows for b,rows in groups.items()if len(rows)>1}
    pairs=sum(len(v)*(len(v)-1)//2 for v in duplicate.values())
    same=sum(sum(n*(n-1)//2 for n in collections.Counter(z[1]for z in v).values())for v in duplicate.values())
    rank=int(np.linalg.matrix_rank(matrix(h,s,width)));req(rank==len(groups),'CountSketch rank must equal occupied buckets')
    return dict(dim=len(h),width=width,occupied=len(groups),rank=rank,nullity=len(h)-rank,duplicate_bucket_count=len(duplicate),duplicate_buckets=duplicate,
        same_bucket_pairs=pairs,same_sign_positive_basis_alias_pairs=same,opposite_sign_alias_pairs=pairs-same,hash=h.tolist(),sign=s.tolist())

def archive_reads(p,seed):
    logs=[]
    if seed<13000:
        req(p['status']=='complete' and p['restored_exact'],'completed archived native owner')
        for a in p['arms'].values():
            for st in a['stages'].values():
                logs.extend((key,st[key])for key in ('train_transport','eval_transport'))
    else:
        req(p['status']=='complete' and p['rollback_exact'],'completed archived native owner')
        logs=[('train_transport',p['training_transport']),('eval_transport',[r for c in p['cases']for r in c['arms']['reference']['logs']])]
    result=collections.Counter();n=collections.Counter();stages=collections.Counter()
    for kind,rs in logs:
        for r in rs:
            if r.get('kind')!='post_read' or r.get('plan')not in ('tensor','hybrid'):continue
            n[(kind,r['plan'])]+=1
            for i in r['pages']:
                if i not in PAGES:continue
                result[(kind,r['plan'],i)]+=1
                stages.update((kind,r['plan'],name)for name in PAGES[i])
    flat=lambda c:[dict(stage=k[0],plan=k[1],count=v,**({'page':k[2]}if len(k)>2 and isinstance(k[2],int)else {'operator':k[2]}if len(k)>2 else {}))for k,v in sorted(c.items())]
    return dict(physical_read_rows=flat(n),selected_bridge_pages=flat(result),logical_bind_page_incidence=flat(stages),selected_bridge_count=sum(result.values()),scope='actual archived train/eval post_read rows, no causal or cache duplicate; logical incidence may exceed execution when DAG shares p01')

def unique(x):
    d={}
    for a in x:d.setdefault(a.tobytes(),a)
    return np.stack(list(d.values()))

def finite_rank(X,Y):
    X=unique(np.asarray(X,float));Y=np.asarray(Y,float)
    # Separate distinct output count; input duplicate rows may appear in Y,
    # but rank and distinct counts have the same diagnostic interpretation.
    return dict(unique_inputs=len(X),input_rank=int(np.linalg.matrix_rank(X)),output_rank=int(np.linalg.matrix_rank(Y)),unique_output_bytes=len(unique(Y)))

def gallery_audit(kernel,pool):
    h=np.asarray(pool,float);req(h.ndim==2 and h.shape[1]==64,'actual C gallery shape')
    fields=list(np.split(h,[24,48],axis=1));out={}
    for plan in ('tensor','hybrid'):
        f=fields if plan=='tensor'else [np.stack([kernel.bank.phases[n].apply_real(x)for x in a])for n,a in zip(NAMES,fields)]
        r={}
        for sk,(a,b)in ROLE.items():
            t=kernel.bank.sketches[sk];x,y=f[a],f[b]
            r[sk]={'left':finite_rank(x,x@matrix(t.left_hash,t.left_sign,t.width).T),'right':finite_rank(y,y@matrix(t.right_hash,t.right_sign,t.width).T)}
        p=kernel.bank.sketches['p01'];t=kernel.bank.sketches['abc']
        xy=np.stack([p.bind(a,b,'dense')for a,b in zip(f[0],f[1])])
        if plan=='hybrid':xy=np.stack([kernel.bank.phases['bridge'].apply_real(a)for a in xy])
        r['abc']={'left':finite_rank(xy,xy@matrix(t.left_hash,t.left_sign,t.width).T),'right':finite_rank(f[2],f[2]@matrix(t.right_hash,t.right_sign,t.width).T)}
        out[plan]=r
    return out

def audit(folder):
    folder=Path(folder);archive=read(folder/'native_evidence_source_12149_12157.json.xz')
    for n in ('native_operator_bank.py','tensor_sketch.py'):
        req(sha256(archive[n]['source'].encode()).hexdigest()==archive[n]['sha256'],'exact archived source hash')
    req('seed+20*a+3*b' in archive['native_operator_bank.py']['source'] and "TensorSketch.create(64,16,64,seed+123)"in archive['native_operator_bank.py']['source'] and 'rng.integers(0,m,p),rng.integers(0,m,q)'in archive['tensor_sketch.py']['source'],'exact archived hash constructor formula')
    c=read(folder/'collision_hash_injective_evidence_native_c.json.xz')
    result=dict(scope='algebraic audit only, no core, no physical ticks, no learned hash fit or HELD outcome selection',new_physical_ticks=0,archived_source_sha256={k:archive[k]['sha256']for k in ('native_operator_bank.py','tensor_sketch.py')},
        source_gallery_archive_sha=filehash(folder/'collision_hash_injective_evidence_native_c.json.xz'),layout=dict(h_fields=[24,24,16],h_total=64,hkb_width=WIDTH,pages=8,page_width=WIDTH//8,k=K,resonance_per_page=3,transport_dimensions=24,logical_bind_pages=PAGES,backend='dense',hash_bytes_per_kernel=1872),owners=[])
    for owner in SEEDS:
        seed=owner+278;f=folder/(f'native_evidence_native_bank_{owner}.json.xz' if owner<13000 else f'native_query_session_evidence_{owner}.json.xz');p=read(f)
        if owner<13000:req(all(p['source_pins'][k]==archive[k]['sha256']for k in ('native_operator_bank.py','tensor_sketch.py')),'receipt uses exact archived hash source')
        kernel=OperatorKernel(Geometry(owner+12150),seed);stock=kernel.bank.sketches;sk={};injective={}
        for name,(a,b,off)in SPEC.items():
            t=stock[name];rng=np.random.default_rng(seed+off)
            h1,h2=rng.integers(0,64,a),rng.integers(0,64,b);s1,s2=rng.choice((-1,1),a),rng.choice((-1,1),b)
            req(np.array_equal(h1,t.left_hash)and np.array_equal(h2,t.right_hash)and np.array_equal(s1,t.left_sign)and np.array_equal(s2,t.right_sign),'exact archived hash reconstruction')
            sk[name]=dict(seed=seed+off,left=side(h1,s1,64),right=side(h2,s2,64),bytes=t.nbytes,
                pair_sum_buckets=len(np.unique((h1[:,None]+h2[None,:])%64)),reachable_pair_basis_count=a*b)
            # Dimensions/immutability/cap feasibility only. This table is not
            # selected by, or evaluated on, any source/gallery outcome.
            q=np.random.default_rng(seed+off+911777)
            u=TensorSketch(q.permutation(64)[:a],q.permutation(64)[:b],s1,s2,64)
            req(u.nbytes==t.nbytes and not u.left_hash.flags.writeable and not u.right_hash.flags.writeable,'equal immutable hash storage')
            req(len(set(u.left_hash))==a and len(set(u.right_hash))==b,'role injective candidate')
            injective[name]=u
        bank=OperatorBank(kernel.bank.phases,injective);frame=KnowledgeFrame(np.zeros(64));top=[]
        for key,prog in kernel.programs.items():
            req(kernel.bank.compile(frame,prog)==bank.compile(frame,prog)==(64,True),'same compiled dimensions/lossy topology')
            top.append(dict(plan=key[0],page=key[1],steps=len(prog.steps),output_width=64))
        # Structural prepared layout/bytes using neutral memory only, no learned
        # source fitting and no physical simulation. Both exact same program.
        z=np.zeros((8,64,3));g=np.zeros((65,8));base_readers={p:KernelReader(kernel,p,z,g)for p in ('tensor','hybrid')}
        oldbank=kernel.bank;kernel.bank=bank
        new_readers={p:KernelReader(kernel,p,z,g)for p in ('tensor','hybrid')};kernel.bank=oldbank
        layout={p:dict(old_bytes=base_readers[p].nbytes,new_bytes=new_readers[p].nbytes,old_nodes=base_readers[p].prepared.node_count,new_nodes=new_readers[p].prepared.node_count,
            old_compiled_bytes=base_readers[p].prepared_bytes,new_compiled_bytes=new_readers[p].prepared_bytes)for p in base_readers}
        req(all(v['old_bytes']==v['new_bytes']and v['old_nodes']==v['new_nodes']and v['old_compiled_bytes']==v['new_compiled_bytes']for v in layout.values()),'equal prepared storage and DAG topology')
        r=dict(owner=owner,kernel_seed=seed,archive_sha=filehash(f),sketches=sk,hash_bytes=sum(x.nbytes for x in stock.values()),injective_hash_bytes=sum(x.nbytes for x in injective.values()),
               fixed_program_topology=top,prepared_layout=layout,actual_exposure=archive_reads(p,owner))
        if owner>=13000:
            src=c['new_owners'][f'owner{owner}'];req(src['source_info']['source_hash']==p['source']['input_hash'],'actual archived C gallery source pin')
            q=folder/f'native_query_changing_mask_evidence_{owner}.json.xz'
            if q.exists():
                chk=read(q);req(chk['restored_prior_exact']and chk['model_generation_digest']==p['model_generation_digest'] and chk['page_weight_hashes']==p['page_weight_hashes'],'independent exact prior reader generation reconstruction')
                r['exact_previous_reader_reconstruction']=dict(model_generation_digest=chk['model_generation_digest'],page_weight_hashes=chk['page_weight_hashes'],receipt_sha=filehash(q))
            r['finite_observed_gallery_rank_diagnostic']=gallery_audit(kernel,src['pool']);r['gallery_n']=len(src['pool'])
        result['owners'].append(r)
    all_sides=[s[v]for o in result['owners']for s in o['sketches'].values()for v in ('left','right')]
    result['totals']=dict(countsketch_sides=len(all_sides),deficient_sides=sum(s['nullity']>0 for s in all_sides),total_input_coords=sum(s['dim']for s in all_sides),
        total_nullity=sum(s['nullity']for s in all_sides),same_bucket_pairs=sum(s['same_bucket_pairs']for s in all_sides),same_sign_positive_basis_alias_pairs=sum(s['same_sign_positive_basis_alias_pairs']for s in all_sides),
        opposite_sign_alias_pairs=sum(s['opposite_sign_alias_pairs']for s in all_sides),actual_selected_bridge_count=sum(o['actual_exposure']['selected_bridge_count']for o in result['owners']))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=audit(a.folder);a.out.write_text(json.dumps(r,indent=2));print(r['totals'])
