"""Reproducible compact report from locked R17 raw JSON or gzip."""
import argparse,collections,gzip,json,statistics
from pathlib import Path
from .gtdb_navigation import METHODS
from .benchmark_gtdb_navigation import REGIMES,MODES

def load_json(path):
    if str(path).endswith('.gz'):
        with gzip.open(path,'rt')as f:return json.load(f)
    return json.loads(Path(path).read_text())

def aggregate(depth_rows,method,mode,regime):
    zs=[d['methods'][method]['modes'][mode]['regimes'][regime]for d in depth_rows]
    if not zs:return {}
    n=sum(z['count']for z in zs)
    out={k:sum(z[k]for z in zs)for k in ('count','top1','top5','top1_qualified','top5_qualified','abstained','wrong_candidates_rejected','false_accepted','logical_score_coordinate_bytes')}
    out.update(top1_rate=out['top1']/n,top5_rate=out['top5']/n,top5_qualified_rate=out['top5_qualified']/n,mrr=sum(z['mrr']*z['count']for z in zs)/n,
               score_cpu_ms=sum(z['score_cpu_ms']for z in zs),rank_cpu_ms=sum(z['rank_cpu_ms']for z in zs),qualification_cpu_ms=sum(z['qualification_cpu_ms']for z in zs),relative_geometry_delta_max=max(z['relative_geometry_delta_max']for z in zs))
    return out

def summarize_panel(ps):
    depths=[d for p in ps for d in p['depths']]
    methods={}
    for m in METHODS:
        methods[m]={mode:{reg:aggregate(depths,m,mode,reg)for reg in REGIMES if reg in depths[0]['methods'][m]['modes'][mode]['regimes']}for mode in MODES}
        methods[m]['code_duplicate_rows']=sum(d['methods'][m]['exact_code_duplicate_rows']for d in depths)
        methods[m]['source_encode_cpu_ms']=sum(d['methods'][m]['source_encode_cpu_ms']for d in depths)
        methods[m]['max_candidate_code_bytes']=max(d['methods'][m]['candidate_bytes']for d in depths)
    guards=collections.Counter()
    for d in depths:guards.update(d['alias_guards'])
    return dict(panels=len(ps),queries_per_mode_regime=sum(d['queries']for d in depths),source_oracle_total=sum(d['exact_source_oracle']['exact']for d in depths),source_oracle_false=sum(d['exact_source_oracle']['false_accepted']for d in depths),
                max_candidate_count=max(d['candidates']for d in depths),alias_guards=dict(guards),methods=methods,
                depth_full_noise25={str(k):{m:aggregate([d for d in depths if d['depth']==k],m,'full','noise:0.25')for m in METHODS}for k in range(2,8)})

def summarize_alias(r):
    out={}
    for name,p in [('held',r['panels']),('external',list(r['external_by_seed'].values()))]:
        methods={}
        for m in METHODS:
            z=collections.defaultdict(collections.Counter)
            for x in p:
                for k,v in x['methods'][m]['stats'].items():z[k].update({k2:v[k2]for k2 in ('count','target_win','tie','wrong_depth_win')})
            methods[m]={k:dict(v)for k,v in z.items()}
        out[name]=dict(sampled_pairs=sum(x['sampled_pairs']for x in p),wrong_depth_authority_refusals=sum(x['wrong_depth_authority_refusals']for x in p),methods=methods)
    return out

def summarize_authority(r):
    out={}
    groups={'CAL':[p for p in r['panels']if p['partition']==1],'HELD':[p for p in r['panels']if p['partition']==2],'external':r['external']}
    for name,ps in groups.items():
        rows=[d for p in ps for d in p['depths']];counts=sum(d['queries']for d in rows);cpu=sum(d['lookup_and_qualify_cpu_ms']for d in rows)
        out[name]=dict(exact=sum(d['exact']for d in rows),queries=counts,mean_lookup_and_qualify_us=cpu*1000/counts,median_panel_query_us=statistics.median(d['lookup_and_qualify_cpu_ms']*1000/d['queries']for d in rows),max_candidate_count=max(d['candidates']for d in rows),max_fingerprint_array_bytes=max(d['fingerprint_array_bytes']for d in rows),max_index_dict_structure_bytes=max(d['index_dict_structure_bytes']for d in rows))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--main',type=Path,required=True);p.add_argument('--alias',type=Path,required=True);p.add_argument('--authority',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=load_json(a.main);alias=load_json(a.alias);authority=load_json(a.authority)
    assert len(r['panels'])==6 and len(r['external_by_seed'])==3
    summary=dict(policy_sha=r['policy_sha'],source_pins=[r['ar53'],r['bac120']],audited_prefix_fingerprints=r['audited_prefix_fingerprints'],source_aliases=r['source_aliases'],
                 selections=[dict(seed=p['seed'],group_depth=p['group_depth'],**p['selection'])for p in r['panels']],
                 cal=summarize_panel([p['cal']for p in r['panels']]),held_family=summarize_panel([p['held']for p in r['panels']if p['group_depth']==5]),held_order=summarize_panel([p['held']for p in r['panels']if p['group_depth']==4]),
                 held_all=summarize_panel([p['held']for p in r['panels']]),external=summarize_panel(list(r['external_by_seed'].values())),actual_alias_stress=summarize_alias(alias),exact_index_authority=summarize_authority(authority))
    a.output.write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
