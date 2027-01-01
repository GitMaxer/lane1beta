"""Recalculate public summary from aggregate JSON / XZ; no private traces."""
from pathlib import Path
import argparse,json,lzma
from statistics import mean

def load(p):return json.loads(lzma.open(p,'rt').read() if p.suffix=='.xz' else p.read_text())
def verify(d):
 def get(n):
  p=d/(n+'.json.xz');return load(p if p.exists() else d/(n+'.json'))
 a=get('results')['records'];assert len(a)==8;rows=[x for r in a for x in r['exact_witnesses']];s=[x['secondary_contact_null'] for x in rows if x['secondary_contact_null']]
 assert len(rows)==len(s)==56 and all(x['contact_same_bytes'] and x['tree_out_equal'] and x['branch_v_equal'] and x['matched_dose'] for x in rows)
 assert all(x['contacts_distinct'] and x['raw_equal_bytes'] and x['branch_v_equal'] and x['branch_act_equal'] and x['tree_out_equal'] and x['plateau_equal'] for x in s)
 rank=[]
 for i,t in enumerate((1,2,4,7,8,16,32,64)):
  q=[r['contact_rank'][i] for r in a];assert all(x['waves']==t for x in q)
  for x in q:
   assert x['repeat']['contact_rank']==64 and x['repeat']['weighted_branch_rank']==7
   assert x['balanced']['contact_rank']<=x['contact_upper'] and x['balanced']['weighted_branch_rank']<=x['somatic_route_upper']
  rank.append(dict(waves=t,**{m:{k:[min(v[m][k] for v in q),max(v[m][k] for v in q)] for k in ('contact_rank','weighted_branch_rank')} for m in ('balanced','dense','repeat')}))
 content=[]
 for t in (1,2,4,8):
  for mode in ('repeat','balanced','dense'):
   x=[r for z in a for r in z['content_panel'] if r['waves']==t and r['mode']==mode];assert len(x)==56
   if mode!='dense':assert all(r['contacts_per_frame']==7 for r in x)
   content.append(dict(waves=t,mode=mode,contacts_per_frame=mean(r['contacts_per_frame'] for r in x),**{k:{m:sum(r['scores'][k][m] for r in x) for m in ('correct','total','both_role_pairs','pair_total','distinct_pairs')} for k in ('contacts','native_weighted_sums')}))
 temporal=get('temporal')['records'];assert len(temporal)==168;tm=[]
 for scale in (.1,1.):
  for mode in ('repeat','rotating','reversed'):
   x=[r for r in temporal if r['scale']==scale and r['mode']==mode];assert len(x)==28 and all(r['rows'][0]['contact_diff']==0 for r in x)
   assert all(v['contacts']==[7,7] and abs(v['energy'][0]-v['energy'][1])<=1e-8 for r in x for v in r['rows'])
   tm.append(dict(scale=scale,mode=mode,pairs=len(x),**{k:sum(any(v[k]>1e-7 for v in r['rows']) for r in x) for k in ('weighted_diff','branch_diff','drive_diff','spike_identity','mesh_diff')},emitted=sum(sum(v['emitted']) for r in x for v in r['rows']),plateaus=sum(v['plateaus'] for r in x for v in r['rows'])))
 l={}
 for n in ('learning','learning_confirm'):
  x=get(n)['records'];assert len(x)==56;res={}
  for r in x:
   d0=[r['arms'][m]['delta'] for m in ('structural','analog','shuffled','random')];assert max(d0)-min(d0)<1e-10
   norms=[z['norm'] for z in r['arms'].values()];assert max(norms)-min(norms)<1e-10
  seeds=set(r['seed'] for r in x)
  for m in x[0]['arms']:
   v=[r['arms'][m] for r in x];res[m]=dict(correct=sum(z['held']['correct'] for z in v),n=sum(z['held']['n'] for z in v),pair_both=sum(z['held']['pair_both'] for z in v),pairs=sum(z['held']['pairs'] for z in v),analog_nmse=mean(z['held']['analog_nmse'] for z in v),branch_mean_abs_gap=mean(z['actual_tree']['branch_mean_abs_gap'] for z in v),mean_delta=mean(z['delta'] for z in v),actual_tree_samples=sum(z['actual_tree']['samples'] for z in v),structural_seed_wins=sum(sum(r['arms']['structural']['held']['correct'] for r in x if r['seed']==s)>sum(r['arms'][m]['held']['correct'] for r in x if r['seed']==s) for s in seeds))
  l[n]=res
 re=get('retention')['records'];assert len(re)==56 and all(r['protected_feasible'] for r in re)
 assert all(abs(r['arms']['protected']['delta']-r['arms']['structural']['delta'])<1e-10 and r['arms']['protected']['old_projection_change']<1e-10 for r in re)
 ret={m:dict(old_correct=sum(r['arms'][m]['old_correct'] for r in re),retained=sum(r['arms'][m]['retained'] for r in re),new_correct=sum(r['arms'][m]['new_correct'] for r in re),new_total=sum(r['arms'][m]['new_total'] for r in re),max_old_projection_change=max(r['arms'][m]['old_projection_change'] for r in re)) for m in re[0]['arms']}
 return dict(rank=rank,logical_exact_collisions=len(rows),weighted_contact_collisions=len(s),actual_tree_witness_sample_calls=2*(len(rows)+len(s)),synthetic_content=content,temporal=tm,temporal_component_sample_ticks=sum(r['component_sample_ticks'] for r in temporal),local_learning=l,retention_pre_old_correct=sum(r['pre_old_correct'] for r in re),retention=ret)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(verify(a.folder),indent=2,allow_nan=False))
