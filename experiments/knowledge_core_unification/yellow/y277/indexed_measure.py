"""Integrated optional commitment in actual exact bank and explicit scaling fixture."""
import argparse,json,time,statistics
from pathlib import Path
from collections import Counter
import numpy as np
from ..y276.bank import Bank,canonical
from ..y268.audit import decode
from .trie import put,tree_root,independent_root,verify,update_root

def groups(path):
    c=json.loads(path.read_text())['capture'];g={}
    for r in c['rows']:
        src=r['source'];sm=dict(pins=r['pins'],cue=r['cue'],ids=r['ids'],split=r['split']);rm=dict(clock=c['clock'],gains=r['gains'],sign=r.get('sign'))
        g.setdefault(src,(sm,[]))[1].append((rm,decode(r['vectors']),np.array(r['winners'],dtype='u1')))
    return c,g

def actual(path):
    c,g=groups(path);o=c['owner_pin'];e=c['encoder']['sha256']
    a=Bank(o,e);b=Bank(o,e,commitment='patricia-v1')
    for s,(sm,rr) in g.items():
        for z in (a,b):z.replace(s,0,sm,rr,expected_root=z.root)
    assert a._sources==b._sources and a.counts()==b.counts() and b.root==independent_root(a._sources,o,e)
    v=Bank.load(b.serialize(),expected_owner=o,expected_encoder=e,expected_root=b.root);assert v.serialize()==b.serialize()
    checks=0;edits=0;stale=0
    for i,(s,(sm,rr)) in enumerate(g.items()):
        for rm,x,w in rr:
            q,ww=v.read(s,0,rm,expected_root=v.root,expected_meta=sm)
            np.testing.assert_array_equal(q.view('<u4'),x.view('<u4'));np.testing.assert_array_equal(ww,w);checks+=x.size
        # exact source replacement then verify a local proof update, followed by logical revoke.
        old=v.root;p=v.source_proof(s,expected_root=old);oval=v._sources[s]
        for z in (a,v):z.replace(s,1,sm,rr,expected_root=z.root)
        pr,_=update_root(o,e,old,s,p,oval,a._sources[s]);assert pr==v.root==independent_root(a._sources,o,e)
        if verify(o,e,v.root,s,p,oval):raise AssertionError('stale proof accepted')
        stale+=1;edits+=1
        old=v.root;p=v.source_proof(s,expected_root=old);oval=v._sources[s]
        for z in (a,v):z.revoke(s,1,expected_root=z.root)
        pr,_=update_root(o,e,old,s,p,oval,a._sources[s]);assert pr==v.root==independent_root(a._sources,o,e) and a.counts()==v.counts()
        stale+=1;edits+=1
    assert a._sources==v._sources and v.counts()['blocks']==0
    return dict(seed=c['seed'],sources=len(g),edits=edits,stale_rejections=stale,bitwise_checks=checks)

def scale(n,template):
    sm,rr=template
    # Setup one actual observed trajectory under synthetic identities, sharing exact same bytes.
    # Setup uses test-only state initialization; timed replace/revoke use real Bank API.
    o='scaled-test-owner';e='scaled-test-encoder';orig=Bank(o,e)
    orig.replace('template',0,sm,rr,expected_root=orig.root)
    one=orig._sources['template'];base={f'synthetic:{i:06d}':one for i in range(n)}
    def setup(indexed):
        b=Bank(o,e,commitment='patricia-v1' if indexed else 'flat-v1')
        b._sources=base.copy();b._blocks=orig._blocks.copy();b._refs=Counter({h:count*n for h,count in orig._refs.items()})
        if indexed:
            node=None
            for s,v in base.items():node,_=put(node,s,v)
            b._tree=node;b._root=tree_root(node,o,e)
        else:b._root=b._seal(base)
        return b
    a,b=setup(False),setup(True);names=list(base);times={'flat_replace':[],'indexed_replace':[],'flat_revoke':[],'indexed_revoke':[]}
    for i in range(12):
        s=names[(i*7919)%n];op='replace' if i%2==0 else 'revoke'
        for z,label in ((a,'flat'),(b,'indexed')):
            t=time.perf_counter()
            if op=='replace':z.replace(s,1,sm,rr,expected_root=z.root)
            else:z.revoke(s,0,expected_root=z.root)
            times[label+'_'+op].append(time.perf_counter()-t)
        assert a._sources[s]==b._sources[s] and a.counts()==b.counts()
    assert a._sources==b._sources and b.root==independent_root(a._sources,o,e)
    return dict(sources=n,operations=12,**{k+'_median_s':statistics.median(v) for k,v in times.items()})
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows=[actual(p) for p in a.paths];_,g=groups(a.paths[0]);sm,rr=next(iter(g.values()));scales=[scale(n,(sm,rr)) for n in (1024,4096,16384,32768)]
    out=dict(actual=rows,scales=scales);print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
