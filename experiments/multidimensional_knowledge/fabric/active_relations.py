"""Research-only active acquisition of conditional relation coordinates."""
from itertools import combinations, product
from collections import defaultdict, Counter
import json
import numpy as np

AXES=(4,5,3)
SUBSETS=tuple(s for k in range(4) for s in combinations(range(3),k))
SEEDS=(5551,5557,5563,5569,5573,5581,5587,5591)
BUDGETS=(0,4,8,12,16,20)
N_REL=6

def key(x,s): return tuple(x[i] for i in s)
def world(seed):
    rng=np.random.default_rng(seed)
    X=list(product(*(range(n) for n in AXES)))
    perm=rng.permutation(len(X))
    perm_a=rng.permutation(4); perm_b=rng.permutation(5); perm_c=rng.permutation(3)
    def endpoint(x,source):
        a,b,c=x
        return (int(perm_a[a]),int((perm_a[a]+perm_b[b])%5),
            int((a%2)^(c%2)),int((b+2*c)%5 if a==0 else b),
            int(perm_c[1]),int((a+source)%4))
    labels={x:tuple(endpoint(x,s) for s in range(2)) for x in X}
    splits=tuple(tuple(X[i] for i in p) for p in (perm[:12],perm[12:32],perm[32:42],perm[42:]))
    return splits,labels

def observe(x, labels):
    return [(x,s,tuple(y)) for s,y in enumerate(labels[x])]

def fit(rows):
    bank=[]
    for r in range(N_REL):
        rs=[]
        for subset in SUBSETS:
            table=defaultdict(list)
            for x,source,y in rows: table[key(x,subset)].append((x,source,y[r]))
            # Reject heterogeneous observed outcomes. Witnesses are independent source events,
            # and at least two distinct coordinates needed for genuine generalization.
            valid={k: vals[0][2] for k,vals in table.items()
                   if len({v[0] for v in vals})>=2 and len({v[2] for v in vals})==1}
            contradict=any(len({v[2] for v in vals})>1 for vals in table.values())
            if not contradict: rs.append((subset,valid))
        bank.append(rs)
    return bank

def predict(bank,x):
    out=[]
    for hypotheses in bank:
        available=[(len(s),m[key(x,s)]) for s,m in hypotheses if key(x,s) in m]
        if not available: out.append(None); continue
        lo=min(k for k,v in available); vals={v for k,v in available if k==lo}
        out.append(next(iter(vals)) if len(vals)==1 else None)
    return tuple(out)

def select(pool, rows, mode, rng):
    if mode=='random': return pool[int(rng.integers(len(pool)))]
    unique={x for x,s,y in rows}
    pairs=SUBSETS[1:7] # all singleton and pair subsets
    counts={(s,key(x,s)):sum(key(z,s)==key(x,s) for z in unique) for x in pool for s in pairs}
    bank=fit(rows)
    def score(x):
        coverage=sum(1/(1+counts[(s,key(x,s))]) for s in pairs)
        uncertainty=0.
        for hypotheses in bank:
            vals=[m.get(key(x,s)) for s,m in hypotheses]
            known={v for v in vals if v is not None}
            uncertainty+=(len(known)>1)+.5*(not known)+.1*sum(v is None for v in vals)
        return coverage if mode=='coverage' else uncertainty+coverage
    return max(pool,key=lambda x:(score(x),tuple(-i for i in x)))

def dense(rows,x):
    d=min(sum(a!=b for a,b in zip(x,z)) for z,s,y in rows)
    ys=[y for z,s,y in rows if sum(a!=b for a,b in zip(x,z))==d]
    # Majority of observed neighbors with explicit rejection of ties.
    result=[]
    for r in range(N_REL):
        counts=Counter(y[r] for y in ys); common=counts.most_common(2)
        result.append(common[0][0] if len(common)==1 or common[0][1]>common[1][1] else None)
    return tuple(result)

def checked_bank(rows, validation):
    bank=fit(rows)
    return [[(s,m) for s,m in hs if all(key(x,s) not in m or m[key(x,s)]==y[r] for x,_,y in validation)]
            for r,hs in enumerate(bank)]

def measure(predictor, xs, labels):
    counts=np.zeros((N_REL,3),dtype=int); complete=[0,0,0]; stable=[0,0,0]
    for x in xs:
        p=predictor(x)
        for true in labels[x]:
            for r,(a,b) in enumerate(zip(p,true)): counts[r,0 if a==b else 2 if a is None else 1]+=1
            q=p[:5]; t=true[:5]
            stable[2 if None in q else 0 if q==t else 1]+=1
            complete[2 if None in p else 0 if p==true else 1]+=1
    return {'relation':counts.tolist(),'stable_complete':stable,'all_complete':complete}

def sequence(seed,mode,labels,splits):
    initial,pool,val,test=splits; pool=list(pool); rng=np.random.default_rng(seed+991)
    rows=[row for x in initial for row in observe(x,labels)]; selected=[]; snapshots={0:tuple(rows)}
    while pool:
        x=select(pool,rows,mode,rng); pool.remove(x); selected.append(x)
        rows.extend(observe(x,labels))
        if len(selected) in BUDGETS: snapshots[len(selected)]=tuple(rows)
    return selected,snapshots

def run(seed):
    splits,labels=world(seed); initial,pool,val,test=splits
    assert len(set(initial+pool+val+test))==60
    result=[]
    for mode in ('random','coverage','active'):
        selected,snapshots=sequence(seed,mode,labels,splits)
        # Intervene on all validation/test labels: acquisition sequence must stay identical.
        changed=dict(labels)
        for x in val+test: changed[x]=((99,)*6,(98,)*6)
        assert selected==sequence(seed,mode,changed,splits)[0]
        validation=[row for x in val for row in observe(x,labels)]
        for budget,rows in snapshots.items():
            assert len(rows)==2*(12+budget) and len({(x,s) for x,s,y in rows})==len(rows)
            assert not ({x for x,s,y in rows}&set(val+test))
            bank=checked_bank(rows,validation)
            result.append(dict(seed=seed,mode=mode,budget=budget,selection=selected[:budget],
                source_events=len(rows),conditional=measure(lambda x:predict(bank,x),test,labels),
                dense=measure(lambda x:dense(rows,x),test,labels)))
    return result

if __name__=='__main__':
    for seed in SEEDS:
        for record in run(seed): print(json.dumps(record,separators=(',',':'),sort_keys=True))
