"""Aggregate-only export; no per-event states, source utterances or token hashes."""
import argparse,json,re
from pathlib import Path
COLUMNS=('correct','wrong','refused','unknown_admit','complete_correct','complete_wrong','partial_correct','partial_wrong','empty')+tuple(p+'_'+k for p in ('time','role','causal','epistemic') for k in ('correct','wrong','refused','unknown_admit'))
def compact(r):
    return {**r,'arms':{a:{**v,'readout':{k:[x.get(c,0) for c in COLUMNS] for k,x in v['readout'].items()}} for a,v in r['arms'].items()}}
def gate_summary(path):
    # Return counts only, never individual physical states or traces.
    out={}
    with open(path) as f:
        for line in f:
            r=json.loads(line)
            if r['track']!='margin_challenge':continue
            v=out.setdefault(r['seed'],{}).setdefault(r['arm'],dict(
                ticks=0,near_cells=0,near_recurrent=0,near_zonal=0,
                near_other=0,eligible_contacts=0,nonzero_credit_cells=0,
                changed_activity_ticks=0))
            for m in r['mesh']:
                v['ticks']+=1
                finals=[x for n,x in zip(m['near'],m['final']) if n]
                v['near_cells']+=len(finals)
                v['near_recurrent']+=sum(x==-2 for x in finals)
                v['near_zonal']+=sum(x>=0 for x in finals)
                v['near_other']+=sum(x<0 and x!=-2 for x in finals)
                v['eligible_contacts']+=sum(x>0 for row in m['eligibility'] for x in row)
                v['nonzero_credit_cells']+=sum(x!=0 for x in m['credit'])
                v['changed_activity_ticks']+=int(m['l2']>0)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--prefix',default='stage11-');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    s=json.load(open(a.prefix+'semantic.json'));n=json.load(open(a.prefix+'native.json'));q=json.load(open(a.prefix+'qualification.json'))
    assert [r['seed'] for r in s]==[r['seed'] for r in n]==[r['seed'] for r in q]==[8311,8317]
    assert all(r['runtime']==['87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233] for z in (s,n,q) for r in z)
    tests=Path(a.prefix+'tests.log').read_text();assert 'FAILED' not in tests and tests.strip().endswith('OK')
    native=[]
    for r in n:
        c=compact(r);name=f"native_readout_{r['seed']}.json"
        data=dict(seed=r['seed'],columns=COLUMNS,arms={a:v['readout'] for a,v in c['arms'].items()})
        assert all(set(x)<=set(COLUMNS) for v in r['arms'].values() for x in v['readout'].values())
        a.out.with_name(name).write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
        native.append({**r,'readout_file':name,'arms':{a:{**v,'readout':{k:v['readout'][k] for k in ('selected','agreement')}} for a,v in r['arms'].items()}})
    # The qualification diagnostic also records per-exposure predictions and
    # margins in the private summary; publish only cohort-level counts.
    for r in q:
        for v in r['challenge']['arms'].values():
            d=v['diagnostic']
            v['diagnostic']={k:d[k] for k in ('n','correct','wrong','refused')}
    gates=gate_summary(a.prefix+'qualification.jsonl')
    for r in q:
        g=gates[r['seed']]
        assert all(g[k]['near_cells']==v['near_cells'] for k,v in r['challenge']['arms'].items())
        r['challenge']['gate_counts']=g
    out=dict(source='71b25377522fa0ae8b27dd7034582876d52f50f7',semantic=s,native=native,qualification=q,
         regression=dict(executions=sum(int(x) for x in re.findall(r'Ran (\d+) tests in',tests)),passed=True),
         semantic_source_observations=sum(r['axes']['observations']+r['composition']['observations'] for r in s),
         repeat_source_observations=sum(r['source_observations'] for r in n)+sum(r['cohort']['observations'] for r in q),
         native_ticks=sum(r['physical_ticks']+r['speech']['physical_ticks'] for r in n)+sum(r['challenge']['physical_ticks'] for r in q))
    a.out.write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
