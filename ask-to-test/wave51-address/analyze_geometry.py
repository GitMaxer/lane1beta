"""Independent integer bitset recomputation of the full actual sign panel."""
import gzip,json,itertools
from collections import Counter
from pathlib import Path
CYCLES=(17,19,23,5)
def permute(bits,mode,d):
    if mode=='stock':
        k=(d*7)%64;return ((bits<<k)|(bits>>(64-k))) & ((1<<64)-1)
    out=0;offset=0
    for n in CYCLES:
        k=d%n;mask=(1<<n)-1;s=(bits>>offset)&mask
        out|=(((s<<k)|(s>>(n-k)))&mask)<<offset
        offset+=n
    return out
out={}
for p in sorted(Path(__file__).parent.glob('geometry*.jsonl.gz')):
    data=json.load(gzip.open(p,'rt'))
    bits=[sum((x<0)<<j for j,x in enumerate(v)) for v in data['signs']]
    products=[a^b for a,b in itertools.combinations(bits,2)]
    assert len(products)==data['total_pairs']
    assert products.count(0)==data['identical_primitive_sign_pairs']
    mode_summary={}
    for mode,rates in data['rates'].items():
        hist={}
        for d,row in rates.items():
            ds=[(permute(x,mode,int(d))^x).bit_count() for x in products]
            h=Counter(ds);assert dict(h)=={int(k):v for k,v in row['distance_histogram'].items()}
            assert row['alias_pairs']==h[0] and row['minimum_hamming']==min(ds)
            hist[int(d)]=h
        tall=Counter()
        for h in hist.values():tall.update(h)
        mode_summary[mode]={'tested_pair_separations':sum(tall.values()),
            'alias_count':tall[0],'alias_by_distance':{d:h[0] for d,h in hist.items() if h[0]},
            'min_nonzero_hamming':min(k for k in tall if k>0),
            'min_hamming_except64':min(k for d,h in hist.items() if d!=64 for k in h),
            'mean_hamming':sum(k*v for k,v in tall.items())/sum(tall.values()),
            'distance_histogram':dict(sorted(tall.items()))}
    out[str(data['seed'])]={'pairs':len(products),'identical_primitive_sign_pairs':products.count(0),'modes':mode_summary}
print(json.dumps(out,indent=2))
