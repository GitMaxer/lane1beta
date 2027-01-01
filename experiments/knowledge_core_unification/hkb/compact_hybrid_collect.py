"""Aggregate exact matched-byte-cap coverage without held-query selection."""
import json
from pathlib import Path
from statistics import median
from collections import Counter

def coverage(rows,limit):
    options={0:0}
    for row in rows:
        if row['status']!='recovered':continue
        cost=row['allocation']['total'];n=row['facets']
        updated=dict(options)
        for used,facets in options.items():
            if used+cost<=limit:updated[used+cost]=max(updated.get(used+cost,0),facets+n)
        keep={};best=-1
        for used,n in sorted(updated.items()):
            if n>best:keep[used]=n;best=n
        options=keep
    maxf=max(options.values());return dict(facets=maxf,bytes=min(u for u,n in options.items() if n==maxf))

def main():
    loc=Path(__file__).parent;raw=json.loads((loc/'compact_hybrid_results.json').read_text())
    output=[]
    for regime in ('correlated','sparse','entropy'):
        for width in (256,512):
            worlds=[r for r in raw if r['regime']==regime and r['width']==width]
            if not worlds:continue
            summary={}
            controls=list(worlds[0]['initial'])
            for mode in controls:
                rows=[x for w in worlds for x in w['initial'][mode]]
                admitted=[r for r in rows if r['status']=='recovered']
                local=[x for w in worlds for x in w['local'] if x['name']==mode]
                summary[mode]=dict(pages=len(rows),admitted=len(admitted),facets=sum(r['facets'] for r in admitted),bytes=sum(r['allocation']['total'] for r in admitted),payload=sum(r['allocation']['payload'] for r in admitted),metadata=sum(r['allocation']['metadata'] for r in admitted),max_error=max((r['error'] for r in admitted),default=None),median_build_ms=median(r['build_ms'] for r in rows),median_read_ms=median(r['read_ms'] for r in admitted) if admitted else None,chosen=dict(Counter(r['mode'] for r in admitted)),local_source_refused=sum(r['prior']=='source_mismatch' for r in local),local_unchanged_reused=sum(r['new'].get('reused',False) and r['new']['status']=='recovered' for r in local),local_rebuilt_admitted=sum(r['prior']=='source_mismatch' and r['new']['status']=='recovered' for r in local))
            budgets=[]
            for w in worlds:
                caps={geo:sum(r['allocation']['total'] for r in w['initial'][geo+':adaptive']) for geo in ('flat','bound','hybrid')}
                budgets.append(dict(seed=w['seed'],caps=caps,common_owner_journal_bytes=w['owner_journal_bytes'],under={cap:{geo:coverage(w['initial'][geo+':adaptive'],budget) for geo in ('flat','bound','hybrid')} for cap,budget in caps.items()},working=w['working']))
            output.append(dict(regime=regime,width=width,controls=summary,budget_panels=budgets))
    (loc/'compact_hybrid_summary.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    for s in output:
        print(s['regime'],s['width'],[(g,s['controls'][g+':adaptive']['bytes'],s['controls'][g+':adaptive']['facets'],s['controls'][g+':adaptive']['chosen']) for g in ('hybrid','bound','flat')])
if __name__=='__main__':main()
