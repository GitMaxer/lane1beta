"""Fresh fixed-seed validation after lexical context-span disambiguation.
No changed chart thresholds, relation data, panel, noise, or intervention law.
"""
import collections,json
from run_wave3 import run,NOISES
FRESH=(163,167,173)

def main():
    rows=[run(s,n)for s in FRESH for n in NOISES];totals=collections.defaultdict(collections.Counter)
    for r in rows:
        pre=str(r['noise_sigma'])
        for a,p in r['comparison'].items():
            for k,v in p.items():totals[pre+'/'+a+'/'+k].update({x:y for x,y in v.items()if isinstance(y,int)})
    print(json.dumps(dict(scope='fixed fresh synthetic context validation; no native model',seeds=FRESH,fixed_noise_levels=NOISES,results=rows,totals={k:dict(v)for k,v in totals.items()}),sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':main()
