"""Actual archive fail-closed counterfactual receipt mutations."""
import argparse,copy,json,tempfile
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y522.audit import run

def checks(path):
 raw=json.loads(path.read_bytes());results={}
 def preview(d):return d['attempts'][0]['arms']['preview_active']['records'][0]
 def mutate(name,edit):
  d=copy.deepcopy(raw);edit(d)
  with tempfile.TemporaryDirectory() as dp:
   q=Path(dp)/'mutated.json';q.write_text(json.dumps(d,separators=(',',':')))
   try:run(q)
   except ValueError as ex:results[name]=str(ex)
   else:raise AssertionError(name+' accepted')
 mutate('wrong_source_pin',lambda d:d['attempts'][0].update(source_pin='0'*64))
 mutate('missing_candidate',lambda d:preview(d)['candidates'].pop())
 mutate('wrong_current_rollback',lambda d:preview(d)['candidates'][0]['restored'].update(rng='0'*64))
 mutate('false_candidate_status',lambda d:preview(d)['candidates'][0].update(status='refused'))
 mutate('future_or_wrong_selected_subset',lambda d:preview(d).update(selected=[1]))
 mutate('damaged_actual_frame',lambda d:preview(d)['receipt']['frame'].update(tick=42))
 mutate('wrong_factual_inverse',lambda d:d['attempts'][0]['arms']['preview_stock']['field'].update(max_error=0.))
 return results
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=checks(a.archive);a.out.write_text(json.dumps(d,indent=2));print(json.dumps(d))
