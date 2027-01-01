import sys,json,time,hashlib
from pathlib import Path
import numpy as np
from bent_predicate_field import PredicateField
from bent_full_recovery import recover

def stress(atoms,per,width,groups,seed,max_damage):
    r=np.random.default_rng(seed);card=atoms[0].shape[0];m=len(atoms);rows=[]
    for i in range(m):
        j0=i//per*per;query=int(r.integers(card));a=atoms[i][query].astype(np.int32);target_true=bool(i%2)
        row=r.integers(card,size=m);direction=-1 if target_true else 1
        for j in range(j0,j0+per):
            score=atoms[j].astype(np.int32)@a
            if j==i:
                if target_true:row[j]=query
                else:score[query]=np.iinfo(np.int32).min;row[j]=score.argmax()
            else:row[j]=(direction*score).argmax()
        z=np.zeros((groups,width),np.int16)
        for j,val in enumerate(row):z[j//per]+=atoms[j][val]
        s=int(z[i//per].astype(np.int32)@a)
        noisy=z.copy();pos=r.choice(width,max_damage,replace=False);noisy[i//per,pos]+=direction*a[pos].astype(np.int16)
        sn=int(noisy[i//per].astype(np.int32)@a)
        rows.append(dict(role=i,truth=target_true,clean_score=s,damaged_score=sn,clean_wrong=(s>width//2)!=target_true,damage_wrong=(sn>width//2)!=target_true,row=row.tolist(),noise_coordinates=pos.tolist(),query=query))
    return rows

if __name__=='__main__':
    dest=Path(sys.argv[1]);src=Path(sys.argv[2]);result=dict(status='in_progress',native_source_sha=hashlib.sha256(src.read_bytes()).hexdigest(),stress=[],native=[])
    def save():p=dest.with_suffix('.tmp');p.write_text(json.dumps(result,indent=2));p.replace(dest)
    for seed in (12301,12303,12305,12307):
        r=np.random.default_rng(seed);roles=tuple('f'+str(i)for i in range(24))
        for g in (1,4):
            b=PredicateField(seed,roles,4096,g,64);e=b.width//2-1-(b.per-1)*int(np.sqrt(b.width));random=tuple(r.choice(np.array([-1,1],np.int8),(64,b.width))for _ in roles)
            a=stress(b.atoms,b.per,b.width,g,seed,128);c=stress(random,b.per,b.width,g,seed,128);maxa=stress(b.atoms,b.per,b.width,g,seed,e)
            assert not any(x['clean_wrong']or x['damage_wrong']for x in a+maxa)
            result['stress'].append(dict(seed=seed,groups=g,max_damage=e,bent=a,random=c,max_bent=maxa));save()
    d=json.loads(src.read_bytes());assert d['status']=='complete'
    for row in d['rows']:
        vals=np.clip(np.rint(np.asarray(row['samples'])*32),0,64).astype(np.int16);roles=tuple(row['roles']);r=np.random.default_rng(row['seed']+123)
        for g in (1,4):
            b=PredicateField(row['seed'],roles,4096,g,65);z=b.encode(vals);zz=z.copy()
            for i in range(len(zz)):
                for j in range(g):
                    p=r.choice(b.width,128,replace=False);zz[i,j,p]+=r.choice(np.array([-1,1],np.int16),128)
            timings={}
            for mode in ('walsh','dense'):
                start=time.perf_counter();v=recover(b,z,0,mode);timings[mode+'_clean_s']=time.perf_counter()-start;assert np.array_equal(v,vals)
                start=time.perf_counter();v=recover(b,zz,128,mode);timings[mode+'_damage_s']=time.perf_counter()-start;assert np.array_equal(v,vals)
            result['native'].append(dict(seed=row['seed'],groups=g,exact_role_values_each=int(vals.size),**timings));save()
    result['status']='complete';save()
