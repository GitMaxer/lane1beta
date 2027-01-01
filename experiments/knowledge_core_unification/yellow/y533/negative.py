"""Actual dual-scope raw archive fail-closed mutations: never fabricate
whole-owner per-candidate evidence or omit required group boundary."""
import argparse,copy,json,tempfile
from pathlib import Path
from compare import run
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
 mutate('wrong_native_root_after',lambda d:pick(d)['candidates'][0]['restored'].update(snapshot_sha='0'*64))
 mutate('wrong_full_group_before_commit',lambda d:pick(d)['group_verified'].update(sha='0'*64))
 mutate('false_intermediate_full_owner_claim',lambda d:pick(d)['group_scope'].update(intermediate_full_scope='verified'))
 mutate('fabricated_candidate_full_owner_sha',lambda d:pick(d)['candidates'][0]['restored'].update(sha=pick(d)['pre_sha']))
 mutate('external_callback_allowed',lambda d:pick(d)['group_scope'].update(no_external_callback=False))
 mutate('pending_prediction_credit',lambda d:pick(d)['group_scope'].update(quiescent_credit=False))
 mutate('preview_factual_authority',lambda d:pick(d)['candidates'][0]['preview_scope'].update(physical_authority=True))
 mutate('wrong_actual_selected_frame',lambda d:pick(d)['receipt']['frame'].update(tick=42))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=test(a.old,a.new);a.out.write_text(json.dumps(d,indent=2));print(json.dumps(d))
