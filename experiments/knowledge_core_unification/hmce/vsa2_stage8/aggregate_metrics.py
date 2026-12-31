"""Publish aggregate Stage8 metrics only; keep raw per-episode data private."""
import argparse,json,re
from pathlib import Path
from collections import Counter
def counts(rows,ks):return {k:sum(r[k] for r in rows) for k in ks}
def sumcounts(rows):return counts(rows,('ticks','raw_spikes','raw_proposal','winners','event_ticks','recurrent_cells','adaptive_ticks','eligible_cells'))
def phys(r):
    s=r['speech'];return {
        'seed':r['seed'],'runtime':r['runtime'],'physical_ticks':r['physical_ticks'],'fit_policy':r['fit_policy'],'gram_error':r['gram_error'],'flat_exact':r['flat_exact'],'rollback_exact':r['rollback_exact'],
        'arms':{k:sumcounts(v) for k,v in r['summary'].items()},
        'training':{k:{'parameter_delta_l2':v['delta'],'updates':sum(x['updated_calls'] for x in v['rows']),'retained_after_reset':v['retained_after_reset']} for k,v in r['training'].items()},
        'diagnostic':{k:{f:{a:x[a] for a in ('n','correct','wrong','refused')} for f,x in v.items()} for k,v in r['diagnostic'].items()},
        'speech':{'physical_ticks':s['physical_ticks'],'registered_vocab':s['registered_vocab'],'lessons':len(s['lessons']),'native_updates':sum(x['native_updated'] for x in s['lessons']),'lesson_ticks':sum(x['actual_ticks'] for x in s['lessons']),'projector_delta_l2':s['projector_delta'],'retained_projector':s['retained_projector'],'gram_error':s['gram_error'],'rollback_exact':s['rollback_exact'],'source_reference_only':s['source_reference_only'],
                  'arms':{arm:{'trials':len(xs),'literal_hits':sum(x['literal_hit'] for x in xs),'generated_tokens':sum(x['n_tokens'] for x in xs),'finishes':dict(Counter(x['finish'] for x in xs)),**sumcounts([x['counts'] for x in xs])} for arm in sorted({x['arm'] for x in s['rows']}) for xs in [[x for x in s['rows'] if x['arm']==arm]]},
                  'stock_equal_event_outputs':all(x['output_sha']==y['output_sha'] for x,y in zip([x for x in s['rows'] if x['arm']=='stock'],[x for x in s['rows'] if x['arm']=='event'],strict=True))}}
def acq(r):
    f=r['factorization'];b=r['candidate_bridge'];c=r['charts'];return {'seed':r['seed'],'runtime':r['runtime'],'sources':r['sources'],'tokens':r['tokens'],'codec_events':r['codec_events'],'sensory_no_clock_advance':r['clock_before']==r['clock_after'],
      'factorization':{**{k:f[k] for k in ('external_writes','factor_fields','axes','allocation','owner_unchanged')},'correction':{k:v for k,v in f['correction'].items() if k not in ('cloned_owner_pin','removed_component')},'arms':{k:{**{a:v[a] for a in ('counts','joint_diagnostic','raw')},'regions':{a:{k:x[k] for k in ('n','centers','adaptive','calibration')} for a,x in v['regions'].items()}} for k,v in f['arms'].items()}},
      'charts':{**{k:c[k] for k in ('observations','tokens','codec_events')},'arms':{k:{**{a:x[a] for a in ('known','unknown','correct','unknown_routed','status')},'acquisition':{a:x['acquisition'][a] for a in ('fact_writes','geometry_changed','status')}} for k,x in c['arms'].items()}},
      'candidate_bridge':{**{k:b[k] for k in ('status','available','selected','physical_ticks','rollback_exact','execution_permitted')},'arms':{k:sumcounts([x['counts'] for x in b['rows'] if x['arm']==k]) for k in sorted({x['arm'] for x in b['rows']})}}}
def phase(r):
    def group(xs):
        factors=[f for x in xs for f in x['eligible_factors']]
        return {'exposures':len(xs),'whole':sumcounts([x['whole'] for x in xs]),'after_switch':sumcounts([x['after_switch'] for x in xs]),'counterfactual':counts([x['counterfactual'] for x in xs],('ticks','newly_zonal','lost_zonal','changed_sources','activity_l2')),'eligible_ticks':len(factors),'mean_eligible_factor':sum(factors)/len(factors) if factors else None}
    return {'seed':r['seed'],'runtime':r['runtime'],'physical_ticks':r['physical_ticks'],'fit':group([r['fit']]),'policy':r['policy'],'gram_error':r['gram_error'],'arms':{k:group(v) for k,v in r['arms'].items()},'rollback_exact':r['rollback_exact']}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prefix',default='stage8-')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    data={}
    for name,fn in [('physical',phys),('acquisition',acq),('phase',phase)]:
        rr=json.load(open(f'{args.prefix}{name}.json'));assert [r['seed'] for r in rr]==[8311,8317]
        data[name]=[fn(r) for r in rr]
    tests=Path(args.prefix+'tests.log').read_text();n=int(re.search(r'Ran (\d+) tests in',tests)[1]);assert tests.strip().endswith('OK')
    data['regression']={'tests':n,'unique_tests':len({line.split(' ... ')[0] for line in tests.splitlines() if line.startswith('test_')}),'passed':True}
    data['native_ticks']=sum(r['physical_ticks']+r['speech']['physical_ticks'] for r in data['physical'])+sum(r['physical_ticks'] for r in data['phase'])+sum(r['candidate_bridge']['physical_ticks'] for r in data['acquisition'])
    args.out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print('native_ticks',data['native_ticks'],'regressions',n)
