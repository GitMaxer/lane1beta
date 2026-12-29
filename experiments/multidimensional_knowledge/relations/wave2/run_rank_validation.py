"""C2b fixed local-rank hypothesis, original seeds exploratory and fresh validation seeds."""
import collections,json
from run_wave2 import run,SEEDS,NOISES
from local_rank_chart import learn_local_rank_chart,MIN_LOCAL_RADIUS_RATIO
from sensory_chart import learn_chart
FRESH=(127,131,137)

def main():
    rs=[]
    for phase,seeds in (('exploratory',SEEDS),('fresh_validation',FRESH)):
        for seed in seeds:
            for geometry,noise in [('product',n)for n in NOISES]+[('interaction',.02),('random',.02)]:
                for name,method in (('global_gap',learn_chart),('local_rank',learn_local_rank_chart)):
                    r=run(seed,noise,geometry,method);r.update(phase=phase,chart_method=name);rs.append(r)
    t=collections.defaultdict(collections.Counter)
    for r in rs:
        key=f"{r['phase']}/{r['geometry']}/{r['noise_sigma']}/{r['chart_method']}";t[key]['runs']+=1;t[key]['charts_admitted']+=r['chart']['status']=='learned_chart';t[key]['posthoc_correct_charts']+=r['chart']['posthoc_oracle_pair_geometry_matches']==120
        for m,panel in r['comparison']['learned_chart'].items():
            for k,v in panel.items():
                if k!='by_status':t[key+'/'+m][k]+=v
    print(json.dumps(dict(scope='separate synthetic local rank chart design, no native semantics or owner',fixed_min_local_radius_ratio=MIN_LOCAL_RADIUS_RATIO,fresh_validation_seeds=FRESH,original_seeds_exploratory=SEEDS,runs=rs,totals={k:dict(v)for k,v in t.items()}),sort_keys=True,indent=2,allow_nan=False))
if __name__=='__main__':main()
