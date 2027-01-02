"""Locate first changed comparator before downstream spike feedback.
All 10 shared tones, four component seeds, six held source queries/two orders.
Checks actual sums up to each event; no inference from final spike count alone.
"""
from pathlib import Path
import argparse,json,torch
from component_apical import observed,HELD
from coupled_column import run,TONES
ARMS=('static','temporal','permuted','fixed_delay','adaptive_delay','sham_delay')
def audit(folder):
 groups=observed(folder);rows=[];ticks=0
 for seed in (15401,15403,15407,15409):
  for tone in TONES:
   for source in HELD:
    x=groups[source];m,b=run(x,seed,tone,'stock');ticks+=m['component_sample_ticks'];out={}
    for arm in ARMS:
     m,a=run(x,seed,tone,arm);ticks+=m['component_sample_ticks'];r=[]
     for j in range(len(x)):
      shifts=(a['spike'][j]!=b['spike'][j]).any(-1).nonzero().flatten()
      if not len(shifts):r.append(dict(first=None));continue
      t=int(shifts[0]);assert t>=4
      cell=(a['spike'][j,t]!=b['spike'][j,t]).nonzero().flatten();assert len(cell)
      d={k:float((a[k][j,:t+1].sum(-1)-b[k][j,:t+1].sum(-1)).abs().max()) for k in ('raw','local','global')}
      cm={k:float((a[k][j,:t+1].sum()-b[k][j,:t+1].sum()).abs()) for k in ('raw','local','global')}
      r.append(dict(first=t,cells=len(cell),global_exact=bool(torch.equal(a['global'][j,:t+1],b['global'][j,:t+1])),per_tick_total_max=d,cumulative_total=cm,baseline_margin_min=float(b['margin'][j,t,cell].min()),baseline_margin_max=float(b['margin'][j,t,cell].max()),intervention_margin_min=float(a['margin'][j,t,cell].min()),intervention_margin_max=float(a['margin'][j,t,cell].max()),sum_matched_all_pre=bool(max(d.values())<=1e-5)))
     out[arm]=r
    rows.append(dict(seed=seed,tone=tone,source=source,arms=out))
 return dict(scope='component-only first changed spike comparator and actual conductance dose',atol_per_tick=1e-5,component_sample_ticks=ticks,rows=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.output.write_text(json.dumps(audit(a.folder),indent=2,allow_nan=False))
