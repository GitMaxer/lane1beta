"""Post-campaign analytic expectation for label-blind matched downgrade.

Labels are used only to score the probability distribution of random
assignments, never to choose which outputs are downgraded.
"""
import json
from pathlib import Path
import numpy as np
def compare(path):
    r=json.loads(Path(path).read_text());out={}
    for label in ('held','drift','alias_correlated','hidden_correlated'):
        totals=dict(queries=0,expected_utility=0.,expected_false_proofs=0.,
                    independent_utility=0.,independent_false_proofs=0)
        diffs=[]
        for row in r[label]['worlds'].values():
            z=row['policies']['guarded_none'];a=row['policies']['guarded_independent_one']
            n=z['extra_trigger'];p=z['extra_proof_correct'];f=z['extra_false_proof']
            h=a['extra_correct_hypothesis']+a['extra_wrong_hypothesis'];ab=a['extra_abstain']
            if n:
                retained=n-h-ab
                expected=z['utility']-(p-2*f)+retained*(p-2*f)/n+h*(.4*p-.5*f)/n
                expected_fp=z['false_proof']-f+retained*f/n
            else:
                expected=z['utility'];expected_fp=z['false_proof']
            totals['queries']+=z['queries'];totals['expected_utility']+=expected;totals['expected_false_proofs']+=expected_fp
            totals['independent_utility']+=a['utility'];totals['independent_false_proofs']+=a['false_proof']
            diffs.append((a['utility']-expected)/z['queries'])
        totals['expected_mean_utility']=totals['expected_utility']/totals['queries']
        totals['independent_mean_utility']=totals['independent_utility']/totals['queries']
        totals['delta_mean']=totals['independent_mean_utility']-totals['expected_mean_utility']
        v=np.asarray(diffs);rng=np.random.default_rng(2027010227)
        totals['world_bootstrap_95ci']=np.quantile(v[rng.integers(len(v),size=(10000,len(v)))].mean(axis=1),[.025,.975]).tolist()
        out[label]=totals
    return out
if __name__=='__main__':
    r={p:compare(p)for p in ('confirm.json','scale.json')}
    Path('quota_expectation.json').write_text(json.dumps(r,sort_keys=True,indent=2)+'\n')
    print(json.dumps(r,indent=2))
