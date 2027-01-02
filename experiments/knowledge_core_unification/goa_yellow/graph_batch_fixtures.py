"""Exact reproducible actual HKB fixtures for detached dual-objective batch.

Consolidated prior research fixtures; no runtime dependency on negative graph
operator experiments. Schema/fact/ID/seed/role/row order retained bytewise.
"""
import random


def make_fixture(h,Request,Budget,extract,n,f,seed):
    rng=random.Random(seed*1000+n);obs=[]
    if f=='directed_path':
        obs=[(f'a{i}','r',f'a{i+1}','s')for i in range(n)];role_names=('f','r')
    elif f=='sparse_multisource':
        obs=[(f'a{i}','r',f'a{i+1}',f's{i}')for i in range(n)];role_names=('f','r')
    elif f=='hard_conflict_articulation':
        i=0
        while len(obs)<n:
            obs.append((f'a{i}','r',f'a{i+1}','s'))
            for j in range(2):
                if len(obs)>=n:break
                obs.append((f'a{i}','f',f'z{i}_{j}','s'))
            i+=1
        role_names=('f','r')
    elif f=='dense_cycle':
        # Used by the boundary/tamper regression as a triangle-bearing case.
        obs=[(f'a{i%4}','r',f'a{(i+1)%4}','s')for i in range(n)];role_names=('f','r')
    elif f=='functional_bipartite':
        obs=[('hub','f'if i%2==0 else'g',f'z{i}','same')for i in range(n)];role_names=('f','g','r')
    elif f in ('connected_odd_tail_first','dense_bip_odd_last'):
        k=rng.choice((5,7));m=n-k;dense=[('hub','f'if j%2==0 else'g',f'z{j}','dense')for j in range(m)]
        if f=='connected_odd_tail_first':
            path=['hub','z0']+[f'tail{i}'for i in range(k-2)]
            tail=[('hub','f','z0','tail')]+[(path[i],'r',path[(i+1)%k],'tail')for i in range(1,k)]
            obs=tail+dense
        else:
            tail=[(f'tail{i}','r',f'tail{(i+1)%k}','tail')for i in range(k)];obs=dense+tail
        role_names=('f','g','r')
    elif f=='tripartite_dense':
        names=('f','g','h');obs=[('hub',names[j%3],f'z{j}','same')for j in range(n)];role_names=('f','g','h','r')
    elif f=='clustered_mixed':
        hubs=max(4,n//8)
        for j in range(n):
            a=f'a{rng.randrange(hubs)}';b=f'a{rng.randrange(hubs)}';p=rng.choice(('f','g','r'));s=f's{rng.randrange(max(2,hubs//4))}';obs.append((a,p,b,s))
        role_names=('f','g','h','r')
    else:raise ValueError(f)
    assert len(obs)==n
    roles=tuple(h.Role(p,'T','T',p!='r')for p in role_names)
    entities={x:'T'for a,p,b,s in obs for x in (a,b)}
    rows=list(enumerate(obs));rng.shuffle(rows)
    w=h.Map(entities,roles,tuple(h.Fact(f'r{i:05d}','C',a,p,b,s)for i,(a,p,b,s)in rows));subjects=tuple(sorted({a for a,p,b,s in obs}))
    req=Request('owner',w.version,'C',tuple(r.name for r in roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
    eb=Budget(max_work_units=100_000_000,max_edges=n,max_nodes=2*n+8,max_seeds=len(subjects)+4,max_roles=8,max_lookups=max(16,len(subjects)*len(roles)),max_rows=n,max_role_checks=max(16,len(subjects)*len(roles)))
    v=extract(w,req,eb,owner='owner');assert v.complete and len(v.edges)==n
    return w,v,eb
