"""Generate compact report statistics, as opposed to significance from repeated cases."""
import argparse,json
from pathlib import Path
from verify import verify
def summarize(d):
 v=verify(d);rows=d['physical_role_first']+d['physical_literal_first']
 residual=max(abs(sum(b[i] for b in z['blocks'])-t) for r in rows if 'cross' in r for z in r['cross'] for i,t in enumerate(z['scores']))
 def stat(typ,k):
  cs=[q['comparison'][k] for q in v['pairs'] if (q['cue']=='literal')==(typ=='literal')]
  rg=lambda name:[min(c[name] for c in cs),max(c[name] for c in cs)]
  return dict(n=len(cs),positive_initial=sum(c['cross_delta'][0]>0 for c in cs),negative_W_only=sum(c['cross_delta'][1]<0 for c in cs),positive_read_only=sum(c['cross_delta'][2]>0 for c in cs),negative_final=sum(c['cross_delta'][3]<0 for c in cs),W_only=rg('W_only'),read_only=rg('read_only'),interaction=rg('interaction'),total=rg('total'))
 return dict(seed=d['seed'],ticks=d['physical_ticks'],sll=d['sll'],probe_rows=len(rows),eligible=v['eligible'],actual_diagonal_hash_checks=2*v['eligible'],counterfactual_scores=2*v['eligible'],block_error=residual,role_garden_quiet=stat('role',0),role_garden_path=stat('role',1),literal_garden_quiet=stat('literal',0),literal_garden_path=stat('literal',1),literal_ranks=[dict(source=r['source'],history=r['history'],fresh=r['fresh'],rank=r['rank'],complete=r['complete']) for r in d['physical_literal_first']])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 result=[summarize(json.loads(f.read_text())) for f in a.paths]
 a.out.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
