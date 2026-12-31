"""Actual source batches and separately labeled repeated-record scale fixture."""
import argparse,json,time,statistics
from pathlib import Path
from collections import Counter
import numpy as np
from ..y276.bank import Bank,canonical
from ..y277.trie import proof,put,tree_root,independent_root
from ..y277.indexed_measure import groups
from .multi import multiproof,apply,update_existing

def actual(path):
    c,g=groups(path);o=c['owner_pin'];e=c['encoder']['sha256']
    a=Bank(o,e,commitment='patricia-v1');b=Bank(o,e,commitment='patricia-v1')
    ops=[('replace',s,0,m,r) for s,(m,r) in g.items()]
    a.transact(ops,expected_root=a.root)
    for op in ops:b.replace(*op[1:],expected_root=b.root)
    assert a.root==b.root
    names=list(g);edited=stale=protected=0;single_bytes=multi_bytes=0;snapshots=0
    # Mixed source lifecycle: alternating replace and revoke; exact old receipts, no fabricated facts.
    for i in range(0,len(names),8):
        chunk=names[i:i+8];ops=[]
        for j,s in enumerate(chunk):
            sm,rr=g[s];ops.append(('revoke',s,0) if j%2==0 else ('replace',s,1,sm,rr))
        old={s:a._sources[s] for s in chunk};root=a.root;p=multiproof(a._tree,old)
        single_bytes+=sum(len(canonical(proof(a._tree,s))) for s in old);multi_bytes+=len(canonical(p))
        a.transact(ops,expected_root=root)
        for op in ops:
            if op[0]=='replace':b.replace(*op[1:],expected_root=b.root)
            else:b.revoke(*op[1:],expected_root=b.root)
        new={s:a._sources[s] for s in chunk};r,npf=apply(o,e,root,p,old,new)
        assert r==a.root==b.root==independent_root(b._sources,o,e) and a.counts()==b.counts()
        try:apply(o,e,a.root,p,old,new)
        except ValueError:stale+=1
        else:raise AssertionError('stale proof accepted')
        edited+=len(chunk)
    for s,(sm,rr) in g.items():
        state=a._sources[s]
        if state['active']:
            for rm,x,w in rr:
                q,v=a.read(s,state['revision'],rm,expected_root=a.root,expected_meta=sm)
                np.testing.assert_array_equal(q.view('<u4'),x.view('<u4'));np.testing.assert_array_equal(v,w);protected+=x.size
    rebuilt=Bank.load(a.serialize(),expected_owner=o,expected_encoder=e,expected_root=a.root);assert rebuilt.serialize()==a.serialize();snapshots+=1
    # Atomic failure after staging revocation of a valid source.
    live=next(s for s in names if a._sources[s]['active']);root=a.root;old=a.counts()
    try:a.transact([('revoke',live,a._sources[live]['revision']),('revoke','unknown',0)],expected_root=root)
    except ValueError:assert a.root==root and a.counts()==old
    else:raise AssertionError('partial batch accepted')
    return dict(seed=c['seed'],sources=len(g),edits=edited,stale_batch_proofs=stale,protected_coordinates=protected,individual_proof_bytes=single_bytes,multiproof_bytes=multi_bytes,snapshot_checks=snapshots,atomic_failure_refused=1)

def scaled(template):
    sm,rr=template;n=32768;o='batch-synthetic-owner';e='batch-synthetic-encoder'
    orig=Bank(o,e,commitment='patricia-v1');orig.replace('template',0,sm,rr,expected_root=orig.root)
    one=orig._sources['template'];base={f'synthetic:{i:06d}':one for i in range(n)}
    node=None
    for s,v in base.items():node,_=put(node,s,v)
    root=tree_root(node,o,e)
    def clone():
        b=Bank(o,e,commitment='patricia-v1')
        b._sources=base.copy();b._blocks=orig._blocks.copy();b._refs=Counter({h:c*n for h,c in orig._refs.items()});b._tree=node;b._root=root
        return b
    names=list(base);out=[]
    for count in (16,64,256,1024):
        chunk=[names[(i*7919)%n] for i in range(count)];ops=[('revoke',s,0) if i%2==0 else ('replace',s,1,sm,rr) for i,s in enumerate(chunk)]
        old={s:base[s] for s in chunk};p=multiproof(node,old);individual=sum(len(canonical(proof(node,s))) for s in old)
        a,b=clone(),clone()
        t=time.perf_counter()
        for op in ops:
            if op[0]=='replace':a.replace(*op[1:],expected_root=a.root)
            else:a.revoke(*op[1:],expected_root=a.root)
        seq=time.perf_counter()-t;t=time.perf_counter();b.transact(ops,expected_root=b.root);batch=time.perf_counter()-t
        assert a.root==b.root==independent_root(b._sources,o,e) and a.counts()==b.counts()
        changes={s:b._sources[s] for s in chunk};r,_=apply(o,e,root,p,old,changes);assert r==b.root
        _,alloc=update_existing(node,changes)
        out.append(dict(sources=n,batch=count,sequential_s=seq,batch_s=batch,individual_proof_bytes=individual,multiproof_bytes=len(canonical(p)),allocated_nodes=alloc,individual_path_nodes=sum(len(proof(node,s)['steps'])+1 for s in chunk)))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[actual(p) for p in a.paths];_,g=groups(a.paths[0]);scale=scaled(next(iter(g.values())));out=dict(actual=rows,scales=scale)
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
