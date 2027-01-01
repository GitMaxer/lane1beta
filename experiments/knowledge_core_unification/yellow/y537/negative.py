"""Actual held archive mutations, detached: no speculative label fabricated
on skipped action and no pre/post learning ambiguity."""
import argparse,copy,json,tempfile
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y537.audit import audit
def test(path,seal):
 base=json.loads(path.read_bytes());result={}
 def pick(d,mode):return d['attempts'][0]['arms']['0:'+mode]['records']
 def skipped(d):return next(r for r in pick(d,'periodic') if not r['prior_decision']['attempt'])
 def mutate(name,edit):
  d=copy.deepcopy(base);edit(d)
  with tempfile.TemporaryDirectory() as dp:
   q=Path(dp)/'archive.json';q.write_text(json.dumps(d,separators=(',',':')))
   try:audit(q,seal)
   except ValueError as ex:result[name]=str(ex)
   else:raise AssertionError(name)
 mutate('wrong_seal_pin',lambda d:d.update(seal_sha='0'*64))
 mutate('source_pin_mutation',lambda d:d['attempts'][0].update(source_pin='0'*64))
 mutate('fabricate_skipped_label',lambda d:skipped(d).update(preview_label=True))
 mutate('fabricate_skipped_learning',lambda d:skipped(d)['prior_state'].update(bias=1.))
 mutate('future_current_history',lambda d:pick(d,'always')[0]['phys_pre']['history'][-1].__setitem__(0,not pick(d,'always')[0]['phys_pre']['history'][-1][0]))
 mutate('preview_factual_authority',lambda d:pick(d,'always')[0]['group_scope'].update(physical_authority=True))
 mutate('wrong_committed_selection',lambda d:pick(d,'always')[0].update(selected=[]))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=test(a.archive,a.seal);a.out.write_text(json.dumps(d,indent=2));print(json.dumps(d))
