"""Offline selected-policy replay from independently audited complete Y574
actual candidate groups; predicted savings only, no native physical replay."""
import json,sys,hashlib,collections
from pathlib import Path
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,exact_sum,pair
from experiments.knowledge_core_unification.yellow.y586.best_first import select,ident,key

def audit(path):
 b=path.read_bytes();doc=json.loads(b);prior=json.loads(path.with_name(path.stem+'_audited.json').read_text())
 assert doc['status']==prior['status']=='complete' and hashlib.sha256(b).hexdigest()==prior['raw_sha']
 out=dict(seed=doc['seed'],prior_sha=prior['raw_sha'],added_native_ticks=0,arms={})
 for s in doc['sources']:
  if s['status']!='mapped':continue
  for label,a in s['arms'].items():
   c=out['arms'].setdefault(label,dict(groups=0,stock_probes=0,active_previews=0,shadow=0,predicted_stock_saved=0,predicted_active_saved=0,selected_exact=0,skip_stock_and_active=0,skip_active_after_stock=0))
   for row in a['records']:
    c['groups']+=1;c['shadow']+=1;specs=[];cmap={}
    for v in row['candidates']:
     d=v['stock_probe']['raw']['receipt']['decision']
     mass=sum((exact_sum(unpack(z)) for z in d['targets']),F(0));edge=v['edge_action']
     spec=dict(subset=tuple(v['subset']),edge=tuple(edge['edge']) if edge else (),edge_cost=tuple(edge['cost']) if edge else (0,1),mass=pair(mass))
     specs.append(spec);cmap[ident(spec)]=v;c['stock_probes']+=1;c['active_previews']+=int(v['active_preview'] is not None)
    def result(s,v):return dict(subset=s['subset'],edge=s['edge'],edge_cost=s['edge_cost'],status=v['status'],cost_branch=v['cost_branch'],cost_tonic=v['cost_tonic'],raw_sha=v['sha'])
    def probe(s):
     v=cmap[ident(s)];p=v['prepared']
     if p['status']!='prepared_full_conditional':return dict(status=p['status'])
     n=p['joint']['selected_units'];return dict(status=p['status'],minimum_units=n,zero_result=result(s,v) if n==0 else None)
    def active(s,p):
     v=cmap[ident(s)];assert v['active_preview'] is not None and p['minimum_units']>0
     return result(s,v)
    selected,proof=select(specs,probe,active)
    edge=row['selected_edge'];actual_ident=(tuple(row['selected']),tuple(edge['edge']) if edge else ()) if row['selected'] is not None else None
    assert (ident(selected) if selected else None)==actual_ident
    if selected:
     raw={k:row[k] for k in ('receipt','branch_rows','local_rows','measured_branch','stock_rows','joint_local_group','actual_tonic_units','stage_sha','edge')}
     assert digest(raw)==selected['raw_sha']
    c['selected_exact']+=1
    for p in proof:
     if p['status']=='skip_stock_and_active':
      c['skip_stock_and_active']+=1;c['predicted_stock_saved']+=1;c['predicted_active_saved']+=int(cmap[p['id']]['active_preview'] is not None)
     if p['status']=='skip_active_after_stock':
      assert cmap[p['id']]['active_preview'] is not None
      c['skip_active_after_stock']+=1;c['predicted_active_saved']+=1
   assert c['selected_exact']==c['groups']
 return out
if __name__=='__main__':print(json.dumps([audit(Path(p)) for p in sys.argv[1:]],indent=2))
