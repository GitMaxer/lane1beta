"""A84 strict vs experimental prepared immutable source owner.
Exact same input states, full wire parity and independent strict
verification after each prepared update. Component timing, not runtime.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_typed_neighborhood_atlas import source,groups
from .benchmark_hierarchical_atlas import PIN
from .benchmark_nested_typed_lifecycle import W,refuse
from .nested_typed_geometry import verify
from .nested_typed_owner import NestedTypedOwner
from .prepared_typed_owner import PreparedTypedOwner

def run(seed,ids,edges):
    g=groups(edges);rng=np.random.default_rng(seed);eligible=sorted(h for h,z in g.items()if 3<=len(z)<=24);sample=rng.choice(eligible,128,replace=False)
    O=[NestedTypedOwner(),PreparedTypedOwner()]
    times={k:[[],[]]for k in ('read','verify_packet','revision')}
    counters=dict(charts=0,exact_post_revision=0,external_rebuild=0,exact_read=0,exact_packet=0,stale_refused=0,wrong_wire_refused=0,protected_refresh=0)
    extra=[]
    def measure(k,i,fn):
        t=time.perf_counter_ns();v=fn();times[k][i].append(time.perf_counter_ns()-t);return v
    for h in sample:
        allr=g[int(h)];roles=sorted(allr);edit,protect=map(int,rng.choice(roles,2,replace=False));identity=ids[int(h)] if isinstance(ids,list)else str(h)
        a=W(identity,0,allr);L=[o.register(a,seed)for o in O];L=[o.extend(o.extend(l))for o,l in zip(O,L)];base=[o.read(l)for o,l in zip(O,L)]
        assert base[0].wire()==base[1].wire();extra.append(len(base[1].wire()))
        other=[o.issue_role(l,protect)for o,l in zip(O,L)]
        # Alternate trial order to reduce systematic warm/cache bias.
        for _ in range(8):
            for i in rng.permutation(2):
                v=measure('read',i,lambda:O[i].read(L[i]));assert v.wire()==base[0].wire()
                p=measure('verify_packet',i,lambda:O[i].verify_packet(L[i],base[i].wire()));assert p==base[0]
            counters['exact_read']+=1;counters['exact_packet']+=1
        alt={r:set(z)for r,z in allr.items()if r!=edit}
        for epoch,obs in ((1,alt),(2,allr),(3,alt),(4,allr)):
            w=W(identity,epoch,obs);nexts=[None,None]
            for i in rng.permutation(2):nexts[i]=measure('revision',i,lambda:O[i].revise(L[i],w,edit))
            v=[o.read(l)for o,l in zip(O,nexts)]
            assert v[0].wire()==v[1].wire();counters['exact_post_revision']+=1
            assert verify(v[1],w);counters['external_rebuild']+=1
            for i,o in enumerate(O):
                counters['stale_refused']+=refuse(lambda:o.read(L[i]))
                counters['wrong_wire_refused']+=refuse(lambda:o.verify_packet(nexts[i],v[i].wire()+b'\0'))
                assert o.refresh_role(nexts[i],other[i]).local_pin==other[i].local_pin;counters['protected_refresh']+=1
            L=nexts
        for o,l in zip(O,L):o.retire(l)
        assert not O[1]._prepared;counters['charts']+=1
    med={k:dict(strict_us=float(np.median(v[0]))/1e3,prepared_us=float(np.median(v[1]))/1e3,samples=len(v[0]))for k,v in times.items()}
    for k in med:med[k]['speedup']=med[k]['strict_us']/med[k]['prepared_us']
    return dict(seed=seed,count=counters,median=med,extra_cached_wire_bytes=float(np.median(extra)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--xml',type=Path,required=True);a=p.parse_args()
    ids,rels,edges=source(a.xml);out=[]
    for seed in (13601,13602,13603):
        out.append(run(seed,ids,edges));print(out[-1],flush=True)
        Path(__file__).with_name('A84_RESULTS.json').write_text(json.dumps(dict(scope='Fresh real OEWN staged observations strict vs prepared immutable source owner, full wire and independent strict reconstruction parity, component timings only',archive=PIN,source='https://en-word.net/static/english-wordnet-2025.xml.gz',rows=out,complete=len(out)==3),indent=2,sort_keys=True)+'\n')
