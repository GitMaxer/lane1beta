"""Actual Y527 proof mutation controls, detached."""
import argparse,copy,json,tempfile
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y527.compare import run
def test(old,new):
 base=json.loads(new.read_bytes());result={}
 def pick(d):return d['attempts'][0]['arms']['preview_active']['records'][0]
 def mutate(name,edit):
  d=copy.deepcopy(base);edit(d)
  with tempfile.TemporaryDirectory() as dp:
   q=Path(dp)/'new.json';q.write_text(json.dumps(d,separators=(',',':')))
   try:run(old,q)
   except ValueError as ex:result[name]=str(ex)
   else:raise AssertionError(name)
 mutate('missing_dominated_candidate_proof',lambda d:pick(d)['lazy']['skipped'].pop())
 mutate('incorrect_native_root_pin',lambda d:pick(d).update(snapshot_sha='0'*64))
 mutate('bad_selected_subset',lambda d:pick(d).update(selected=[0]))
 mutate('damaged_budget_terminal',lambda d:d['attempts'][0]['arms']['always_stock']['terminal'].update(deficit=[0,1]))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=test(a.old,a.new);a.out.write_text(json.dumps(d,indent=2));print(json.dumps(d))
