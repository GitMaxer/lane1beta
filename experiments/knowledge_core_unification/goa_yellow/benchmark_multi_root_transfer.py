"""Independent actual partial-overlap/depth-shift multi-root transfer."""
import argparse,json,random
from itertools import product
from pathlib import Path
from dataclasses import replace
from .benchmark_proofs_hkb import load_core
from .benchmark_recursive_reasoning import S
from .benchmark_regular_recursive import mixed
from .benchmark_multi_root_regular import run
from .proofs import Query


def cluster(c,seed,count,reg,root_type):
    rng=random.Random(seed);V=[f'v{i}' for i in range(18)];C=max(2,count//8);A=[];B=[];rows=[];roots=[]
    for i in range(C):
        n=4+rng.randrange(5);aa=[f'ac{i}_{j}' for j in range(n)];bb=[f'bc{i}_{j}' for j in range(n)];A+=aa;B+=bb
        for j in range(n):
            rows.extend(((aa[j],'e',bb[j],'actual-core'),(bb[j],'f',aa[(j+1)%n],'actual-local-cycle')))
            if j%2==0:rows.append((bb[j],'u',rng.choice(V),'actual-terminal'))
            if reg=='dense':
                for k in range(n):
                    if rng.random()<.20:rows.append((aa[j],'e',bb[k],'actual-inner-dense'))
        if reg!='clusters' and i+1<C:rows.append((aa[-1],'e',f'bc{i+1}_0','actual-one-way-cross-cluster'))
        if reg=='dense' and i>0:rows.append((bb[-1],'f',f'ac{i-1}_0','actual-back-cross'))
    for i in range(count):
        g=rng.randrange(C);r=f'root{i}';roots.append(r);delay=rng.randrange(0,4) if reg in ('staggered','dense') else 0
        if root_type=='A':
            A.append(r);a=r
            for j in range(delay):
                b=f'entryB{i}_{j}';z=f'entryA{i}_{j}';B.append(b);A.append(z);rows.extend(((a,'e',b,'actual-entry'),(b,'f',z,'actual-entry')));a=z
            rows.append((a,'e',f'bc{g}_0','actual-to-cluster'))
            if i%4==0:rows.append((r,'h',rng.choice(V),'actual-root-direct'))
        else:
            B.append(r);b=r
            for j in range(delay):
                a=f'entryA{i}_{j}';z=f'entryB{i}_{j}';A.append(a);B.append(z);rows.extend(((b,'f',a,'actual-entry'),(a,'e',z,'actual-entry')));b=z
            rows.append((b,'f',f'ac{g}_0','actual-to-cluster'))
            if i%4==0:rows.append((r,'k',rng.choice(V),'actual-root-direct'))
    if reg=='guarded':
        rows.extend((a,'g','yes' if i%13 else 'no','actual-g') for i,a in enumerate(A) if i%17)
        rows.extend((b,'w','yes' if i%11 else 'no','actual-w') for i,b in enumerate(B) if i%19)
    entities={a:'A' for a in A}|{b:'B' for b in B}|{v:'V' for v in V}|{'yes':'Flag','no':'Flag'}
    roles=(c.Role('h','A','V',False),c.Role('k','B','V',False),c.Role('e','A','B',False),c.Role('f','B','A',False),c.Role('t','A','V',False),c.Role('u','B','V',False),c.Role('g','A','Flag',True),c.Role('w','B','Flag',True))
    laws=(c.Law('AtoB',('e','k'),'h',guard=('g','yes') if reg=='guarded' else None),c.Law('BtoA',('f','h'),'k',guard=('w','yes') if reg=='guarded' else None),c.Law('Aterm',('t',),'h'),c.Law('Bterm',('u',),'k'))
    w=c.Map(entities,roles,tuple(c.Fact(f'f{i}',S,a,p,z,s) for i,(a,p,z,s) in enumerate(rows)))
    if seed%3==0:
        roles=tuple(c.Role(f'other{i}','A','A',False) for i in range(17));w=c.Map(w.entities,w.roles+roles,w.facts);laws+=tuple(c.Law('other-law'+str(i),(f'other{i+1}',),f'other{i}') for i in range(16))
    if seed%5==0:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) if l.key=='BtoA' else l for l in laws)
    return w,tuple(Query(r,'h' if root_type=='A' else 'k') for r in roots),laws


def protocol(c):
    cases=[]
    for i in range(24):
        seed=28172411+373*i;w,q,laws=mixed(c,seed);rng=random.Random(seed+1);pred=rng.choice(sorted({l.head for l in laws}));roots=tuple(Query(a,pred) for a,k in w.entities.items() if k==w.schema[pred].domain);cases.append((seed,'shifted_small',w,roots,laws))
    for i,(count,reg,typ) in enumerate(product((8,24,64),('clusters','staggered','dense','guarded'),('A','B'))):
        seed=29133719+i*311;cases.append((seed,reg,*cluster(c,seed,count,reg,typ)))
    return cases

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();c=load_core(a.hkb_core);r=run(c,protocol(c));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
