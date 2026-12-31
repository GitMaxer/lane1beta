"""Publish only aggregate counts, never raw native states or token sequences."""
import argparse,json,re
from pathlib import Path
from collections import Counter

def sums(rows,keys):return {k:sum(r[k] for r in rows) for k in keys}
def native(r):
    s=r['speech'];return {**{k:r[k] for k in ('seed','runtime','physical_ticks','gram_error','rollback_exact')},
        'training':{arm:dict(recurrent_delta=a['recurrent_delta'],retention_exact=a['retention_exact'],native_updates=sum(x['learning']['updates'] for x in a['rows']),receipts=sum(x['learning']['receipts'] for x in a['rows']),dendritic_updates=sum(x['dendritic_updates'] for x in a['rows'])) for arm,a in r['training'].items()},
        'arms':{arm:dict(exposures=len(a['rows']),**sums(a['rows'],('eligible_ticks','dose','cf_l2','cf_sources','contacts')),max_mass_error=max(x['max_mass_error'] for x in a['rows']),
           diagnostic={k:a['diagnostic'][k] for k in ('n','correct','wrong','refused')}) for arm,a in r['arms'].items()},
        'speech':{**{k:s[k] for k in ('physical_ticks','registered_vocab','projector_delta','retained_projector','rollback_exact','gram_error','source_reference_only')},
                  'native_lessons':len(s['lessons']),'native_updates':sum(x['native_updated'] for x in s['lessons']),
                  'arms':{a:dict(exposures=len(x),literal_hits=sum(z['literal_hit'] for z in x),generated=sum(z['n_tokens'] for z in x),actual_ticks=sum(z['actual_ticks'] for z in x),finish=dict(Counter(z['finish'] for z in x))) for a in sorted({z['arm'] for z in s['rows']}) for x in [[z for z in s['rows'] if z['arm']==a]]}}}
def main():
    p=argparse.ArgumentParser();p.add_argument('--prefix',default='stage10-');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    physical=json.load(open(a.prefix+'physical.json'));semantic=json.load(open(a.prefix+'semantic.json'));assert [r['seed'] for r in physical]==[8311,8317]==[r['seed'] for r in semantic]
    tests=Path(a.prefix+'tests.log').read_text();assert 'FAILED' not in tests and tests.strip().endswith('OK')
    n=sum(int(x) for x in re.findall(r'Ran (\d+) tests in',tests))
    result=dict(source='71b25377522fa0ae8b27dd7034582876d52f50f7',physical=[native(r) for r in physical],semantic=semantic,regression=dict(executions=n,passed=True),
         native_ticks=sum(r['physical_ticks']+r['speech']['physical_ticks'] for r in physical)+sum(r['bridge']['physical_ticks'] for r in semantic),
         source_observations=sum(sum(r[x]['observations'] for x in ('axes','factors','chart')) for r in semantic))
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
