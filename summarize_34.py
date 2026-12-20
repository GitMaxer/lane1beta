"""Summarize saved I-34 results without rerunning training."""
import json
from pathlib import Path
r=Path(__file__).resolve().parent/'results'
a=json.loads((r/'genesis_34.json').read_text());b=json.loads((r/'permutation_34.json').read_text());c=json.loads((r/'capture_34.json').read_text())
def agg(rows):
 return {'n':sum(x['test']['recency']['n'] for x in rows),'correct':{k:sum(x['test'][k]['correct'] for x in rows) for k in rows[0]['test']},'nll':{k:sum(x['test'][k]['nll']*x['test'][k]['n'] for x in rows)/sum(x['test'][k]['n'] for x in rows) for k in rows[0]['test']},'fec_admitted':sum(x['fec_admitted'] for x in rows)}
def phy(d,new=False):return {m:agg([x['branches'][m] for x in d['physical'] if not new or x['seed']>=9900]) for m in ('immediate','sleep')}
checks=lambda d:sum(x['frame_checks'] for k in ('controlled','null') for x in d[k])+sum(b['frame_checks'] for x in d['physical'] for b in x['branches'].values())
sumg=lambda d,k,strict=False:sum(len(x['graph'] if strict else x['graphs']['guided']) for x in d[k])
summary=dict(new_physical_executed_ticks=sum(x['immediate']['ticks']+x['sleep']['ticks']-x['immediate']['prefix'] for x in c['runs']),new_archived_frames=sum(x[m]['ticks'] for x in c['runs'] for m in ('immediate','sleep')),controlled_ticks=sum(x['ticks'] for k in ('controlled','null') for x in a[k]),frame_checks_primary=checks(a),frame_checks_permutation=checks(b),primary={k:agg(a[k]) for k in ('controlled','null')},strict={k:agg(b[k]) for k in ('controlled','null')},physical=phy(a),physical_new=phy(a,True),strict_physical=phy(b),strict_physical_new=phy(b,True),pairs={k:[sumg(a,k),sumg(b,k,True)] for k in ('controlled','null')},physical_pairs=[sum(len(x['branches']['immediate']['graphs']['guided']) for x in a['physical']),sum(len(x['branches']['immediate']['graph']) for x in b['physical'])],permutation_cost_products=sum(x['branches']['immediate']['audit'].get('contrast_products',0) for x in b['physical']),new_seeds=c['seeds'])
if __name__=='__main__':
 (r/'summary_34.json').write_text(json.dumps(summary,indent=2));print({k:v for k,v in summary.items() if not isinstance(v,dict)});print('pairs',summary['pairs']);print('strict control',summary['strict']['controlled']);print('primary null',summary['primary']['null'])
