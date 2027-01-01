"""Equal total width role-field predicate benchmark, actual archived chemistry panel."""
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
from bent_predicate_field import PredicateField
def direct(rows,role_names,p):
    z=np.ones(len(rows),bool)
    for name,value,neg in p:
        x=rows[:,role_names.index(name)]==value;z&=~x if neg else x
    return z
def build_queries(r,rows,roles,card):
    p=[]
    for i in range(64):
        sample=rows[r.integers(len(rows))];n=(1+i%4);ids=r.choice(len(roles),n,replace=False)
        predicates=tuple((roles[j],int(sample[j] if i%3==0 else r.integers(card)),bool((i+j)%3==1))for j in ids)
        if i%8==7:predicates=((roles[0],int(sample[0]),False),(roles[0],int(sample[0]),True))
        p.append(predicates)
    return p
def run(seed,rows,roles,card,kind):
    r=np.random.default_rng(seed+991);q=build_queries(r,rows,roles,card)
    oracle=[];start=time.perf_counter()
    for p in q:oracle.append(direct(rows,roles,p))
    direct_s=time.perf_counter()-start
    # Inverted exact baseline, bitmap boolean masks; includes construction separately.
    start=time.perf_counter();index={(name,v):rows[:,i]==v for i,name in enumerate(roles)for v in range(card)};index_build_s=time.perf_counter()-start
    start=time.perf_counter()
    for p,e in zip(q,oracle):
        z=np.ones(len(rows),bool)
        for name,value,neg in p:z&=~index[name,value] if neg else index[name,value]
        assert np.array_equal(z,e)
    index_s=time.perf_counter()-start
    out=[]
    for g in (1,4):
        t=time.perf_counter();b=PredicateField(seed,roles,4096,g,card);code_build_s=time.perf_counter()-t
        t=time.perf_counter();z=b.encode(rows);encode_s=time.perf_counter()-t
        max_damage=b.width//2-1-(b.per-1)*int(np.sqrt(b.width))
        zz=z.copy();damage=min(128,max_damage)
        # Exact L1 per row/group: distinct coordinates, independent ±1, same budget.
        for i in range(len(rows)):
            for j in range(g):
                coords=r.choice(b.width,damage,replace=False);zz[i,j,coords]+=r.choice(np.array([-1,1],np.int16),damage)
        random_atoms=r.choice(np.array([-1,1],np.int8),(len(roles),card,b.width));random_z=np.zeros_like(z)
        for i in range(len(roles)):random_z[:,i//b.per]+=random_atoms[i,rows[:,i]]
        exact_n=0;bad_random=0;bad_joint=0;bad_joint_noise=0;clean_s=noise_s=0
        for p,e in zip(q,oracle):
            t=time.perf_counter();clean=b.filter(z,p);clean_s+=time.perf_counter()-t
            t=time.perf_counter();noisy=b.filter(zz,p,damage);noise_s+=time.perf_counter()-t
            assert np.array_equal(clean,e)and np.array_equal(noisy,e);exact_n+=len(rows)
            pred=np.ones(len(rows),bool);combined=np.zeros(len(rows),np.int32);combined_noisy=np.zeros_like(combined);offset=0
            for name,value,neg in p:
                i=roles.index(name);score=random_z[:,i//b.per].astype(np.int32)@random_atoms[i,value].astype(np.int32);bit=score>b.width//2;pred&=~bit if neg else bit
                atom=b.atoms[i][value].astype(np.int32);ss=z[:,i//b.per].astype(np.int32)@atom;sn=zz[:,i//b.per].astype(np.int32)@atom
                if neg:offset+=b.width;combined-=ss;combined_noisy-=sn
                else:combined+=ss;combined_noisy+=sn
            bad_random+=int(np.sum(pred!=e));bad_joint+=int(np.sum((combined+offset>(len(p)-.5)*b.width)!=e));bad_joint_noise+=int(np.sum((combined_noisy+offset>(len(p)-.5)*b.width)!=e))
        try:b.filter(z,q[0],max_damage+1)
        except ValueError:refuse=True
        else:raise AssertionError('unsafe bound')
        out.append(dict(seed=seed,kind=kind,groups=g,rows=len(rows),queries=len(q),exact_decisions_each=exact_n,empty_queries=sum(not x.any()for x in oracle),damage_l1=damage,max_certified_damage=max_damage,unsafe_refused=refuse,random_clean_wrong=bad_random,joint_clean_wrong=bad_joint,joint_damaged_wrong=bad_joint_noise,encode_s=encode_s,code_build_s=code_build_s,clean_s=clean_s,noisy_s=noise_s,direct_s=direct_s,index_build_s=index_build_s,index_s=index_s,field_rows_bytes=z.nbytes,atom_cache_bytes=sum(a.nbytes for a in b.atoms),packed_basis_bytes=b.packed_basis_bytes,direct_rows_bytes=rows.astype(np.uint8).nbytes,index_bytes=sum(x.nbytes for x in index.values()),config_sha=b.code_sha))
    return out
if __name__=='__main__':
    dest=Path(sys.argv[1]);src=Path(sys.argv[2]);result=dict(status='in_progress',native_source_sha=hashlib.sha256(src.read_bytes()).hexdigest(),rows=[])
    def save():p=dest.with_suffix('.tmp');p.write_text(json.dumps(result,indent=2));p.replace(dest)
    for seed in (12201,12203,12205,12207):
        r=np.random.default_rng(seed);roles=tuple('field'+str(i)for i in range(24));x=r.integers(0,64,(512,24));x[:,1]=x[:,0];x[:,2]=(x[:,0]+x[:,3])%64
        result['rows']+=run(seed,x,roles,64,'correlated_declared_fixture');save()
    d=json.loads(src.read_bytes());assert d['status']=='complete'
    for row in d['rows']:
        # Values in [0,2] mapped to integer 0..64, physical role metadata preserved.
        x=np.clip(np.rint(np.asarray(row['samples'])*32),0,64).astype(np.int16)
        result['rows']+=run(row['seed'],x,tuple(row['roles']),65,'observed_archived_physical_chemistry');save()
    result['status']='complete';save()
