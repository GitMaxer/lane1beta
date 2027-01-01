"""Reconstruct the native diagnostic ledger from captured raw fields.

This verifies internal evidence consistency, not authenticity from JSON alone.
Run on the actual CI artifact; native source and runtime must also be reviewed.
"""
import argparse
import json
from pathlib import Path

SEEDS=(13007,13009)
ARMS=('stock','B','C','hybrid','early_mix')
FIELDS=('train_ticks','eval_ticks','n','exact','natural_eos','content','held_combo_exact','branch_passes','native_readout_changes','no_mesh_event')


def require(condition, label):
    if not condition: raise ValueError(label)


def verify_row(r, free):
    require(r['ticks']>=0 and r['elapsed_ns']>0, 'clock/resources invalid')
    require(r['token_physical_ticks']==sum(x['ticks'] for x in r['physical'])<=r['ticks'],'physical ledger inconsistent')
    for x in r['physical']:
        require(x['ticks']==x['tick_end']-x['tick_start']>0, 'noncausal clock')
        require([f['tick'] for f in x['frames']]==list(range(x['tick_start']+1,x['tick_end']+1)),'frame clock mismatch')
        require(x['vocabulary']==list(range(9)),'restricted vocabulary')
    require(r['branch_passes']==sum(x['passes'] for x in r['readout']), 'readout work mismatch')
    require(r['actual_changed_reads']==sum(x['base']!=x['effective'] for x in r['readout']), 'effective readout mismatch')
    if free:
        require(r['rollback'] is True, 'native held mutation')
        require(r['content']==(r['tokens']==[r['expected']]), 'content not raw')
        require(r['natural_eos']==(r['finish_reason']=='learned_eos') and r['exact']==(r['content'] and r['natural_eos']), 'EOS/exact mismatch')
    return len(r['physical']), r['token_physical_ticks']


def verify(d):
    require(d['origin']=='actual_cpu_flat' and d['production_enabled'] is False and d['qualified_native_skills']==0,'scope changed')
    groups=d['groups']; require(d['owner_instances']==len(groups)==10,'missing owners')
    require({(g['seed'],g['mode']) for g in groups}=={(s,a) for s in SEEDS for a in ARMS},'missing or duplicated arm')
    identities=[]; initial=[]; frames=ticks=paired=0
    for seed in SEEDS:
        arms=[g for g in groups if g['seed']==seed]
        for f,arr in [('weight_sha', identities),('initial_sha',initial)]:
            v={g[f] for g in arms}; require(len(v)==1,'birth mismatch'); arr.extend(v)
    require(len(set(identities))==len(set(initial))==2,'identical seed owners')
    for g in groups:
        prev=set()
        for stage in ('A','B'):
            r=g['stages'][stage]; tr=r['training']; ev=r['evaluation']
            require(len(tr)==(6 if stage=='A' else 4) and len(ev)==(4 if stage=='A' else 8),'lesson count')
            for row in tr+ev:
                n,t=verify_row(row, row in ev); frames+=n;ticks+=t
            for field,computed in dict(train_ticks=sum(x['ticks'] for x in tr), eval_ticks=sum(x['ticks'] for x in ev), n=len(ev),
              exact=sum(x['exact'] for x in ev),natural_eos=sum(x['natural_eos'] for x in ev),content=sum(x['content'] for x in ev),
              branch_passes=sum(x['branch_passes'] for x in tr+ev),native_readout_changes=sum(x['actual_changed_reads'] for x in tr+ev),
              no_mesh_event=sum(x['finish_reason']=='no_mesh_event' for x in ev)).items():
                require(r[field]==computed,'stage scalar '+field)
            success={x['prompt'] for x in ev if x['exact']}
            if stage=='B': require(r['prior_correct']==len(prev) and r['prior_correct_retained']==len(prev&success),'retention mismatch')
            prev=success
        if g['mode']=='hybrid':
            runs=g['paired_first_read']['raw_runs']; require(len(runs)==2,'missing paired control')
            for r in runs:
                n,t=verify_row(r,True);frames+=n;ticks+=t;paired+=r['ticks']
    primary=0
    for arm in ARMS:
        for stage in ('A','B'):
            rows=[g['stages'][stage] for g in groups if g['mode']==arm]; agg=d['metrics'][arm][stage]
            for field in FIELDS+ (('prior_correct','prior_correct_retained') if stage=='B' else ()):
                require(agg[field]==sum(r[field] for r in rows),'aggregate mismatch: '+field)
            primary+=agg['train_ticks']+agg['eval_ticks']
    require(d['primary_ticks']==primary and d['paired_ticks']==paired and d['total_ticks']==primary+paired,'total tick ledger')
    return {'verified_owner_instances':len(groups),'independent_seed_weight_fingerprints':2,'token_frame_windows':frames,'captured_token_ticks':ticks,
            'total_physical_ticks':d['total_ticks'],'production_enabled':False,'qualification':'native diagnostic receipt consistency, not skill proof'}


def main():
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);a=p.parse_args()
    print(json.dumps(verify(json.loads(a.receipt.read_text())),indent=2))

if __name__=='__main__':main()
