from pathlib import Path
from statistics import median
import json
D=Path(__file__).parent

def aggregate(w):
    out={}
    for m,b in w['builds'].items():
        rows=[p['rows'][m]for p in w['phases']];up=[p['updates'][m]for p in w['phases']if m in p['updates']];layout=[r['layout']for r in rows];probes=[u['cap_probe']for u in up if u.get('cap_probe')]
        geom={k:sum(u['plan'].get('geometry_delta',{}).get(k,0)for u in up)for k in ('builds','hits','work_refused','evictions','geometry_us')}
        out[m]=dict(build_ms=b['ms'],planner_ms=b['stats'].get('planner_ms'),read_ms=sum(r['read_ms']for r in rows),audit_ms=sum(r['audit_ms']for r in rows),proposal_ms=sum(r['proposal_ms']for r in rows),refresh_ms=sum(u['total_ms']for u in up),refresh_median_ms=median([u['total_ms']for u in up])if up else 0.,refresh_max_ms=max((u['total_ms']for u in up),default=0.),initial=layout[0],final=layout[-1],max_condition=max(l['condition_max']for l in layout),max_combined=max(l['allocation']['combined']for l in layout),audit_positive=sum(r['audit_positive']for r in rows),audit_negative=sum(r['audit_negative']for r in rows),scheduled_positive=sum(r['positive']for r in rows),scheduled_negative=sum(r['negative']for r in rows),semantic=sum(len(r['semantic'])for r in rows),semantic_max_error=max((s['error']for r in rows for s in r['semantic']),default=0.),source_checks=sum(u['plan']['source_checks']for u in up),verified=sum(u['metrics']['verification_fact_reads']for u in up),unchanged=sum(u['unchanged']for u in up),reused=sum(u['reused']for u in up),fallbacks=sum(u['plan'].get('global_fallback',False)for u in up),absorbed=sum(len(u['plan'].get('absorbed_page_seals',()))for u in up),geometry_update=geom,cap_probes=probes)
    return dict(seed=w['seed'],regime=w['regime'],n=w['n'],phases=len(w['phases']),complete=w['complete'],elapsed_s=w['elapsed_s'],cap=w['cap'],layout_budget=w['layout_budget'],policy=w['policy'],rows=out)
if __name__=='__main__':
    raw={p.stem:json.loads(p.read_text())for p in sorted(D.glob('main_*.json'))};raw.update({p.stem:json.loads(p.read_text())for p in sorted(D.glob('sticky_*.json'))});raw.update({p.stem:json.loads(p.read_text())for p in sorted(D.glob('replay_v4_*.json'))})
    comparisons={}
    for tag,w in raw.items():
        if tag.startswith('sticky_'):
            ref=raw['main_'+str(w['seed'])];assert w['cap']==ref['cap']
            same=0
            for a,b in zip(w['phases'],ref['phases']):assert a['phase']==b['phase']and a['source_root']==b['source_root']and a['epoch']==b['epoch'];same+=1
            comparisons[tag]=same
    result=dict(panels={k:aggregate(w)for k,w in raw.items()},sticky_matching_source_phases=comparisons,wave11_limit=json.loads((D/'wave11_limit_results.json').read_text()),memory={p.stem:json.loads(p.read_text())for p in sorted(D.glob('memory_*.json'))},final_guard=json.loads((D/'final_guard_results.json').read_text())if (D/'final_guard_results.json').exists()else [])
    (D/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
