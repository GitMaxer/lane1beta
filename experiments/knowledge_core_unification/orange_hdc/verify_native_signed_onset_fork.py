"""Independent archived native signed onset challenge source/score/physical verdict."""
import json,sys,hashlib
from pathlib import Path
from native_flat_scope import require
from shared_pins import PINNED
from relation_acquisition import A,AH,B,BH
from receipt_serialization import equal
from verify_native_map import inspect_query
def run(path,reference):
 raw=path.read_bytes();x=json.loads(raw);rr=reference.read_bytes();r=json.loads(rr)
 require(x['status']=='complete'and x['root_restored']and not x.get('failure')and x['root_sha']==r['root_sha']and x['reference_sha']==hashlib.sha256(rr).hexdigest()and x['source_pins']==r['source_pins']==PINNED and r['status']=='complete','exact original native reference and root')
 require(tuple(x['A'])==A and tuple(x['AH'])==AH and tuple(x['B'])==B and tuple(x['BH'])==BH,'fixed native source split')
 require([(l['wave'],l['sid'])for l in x['A_lessons']]==[(w,s)for w in range(1,7)for s in A],'exact native common A source order')
 def measure(values):
    require(tuple(values)==A+AH+B+BH,'fixed full actual query panel')
    for v in values.values():inspect_query(v)
    return dict(A=sum(values[s]['correct']for s in A+AH),B=sum(values[s]['correct']for s in B+BH),A_train=sum(values[s]['correct']for s in A),A_held=sum(values[s]['correct']for s in AH),B_train=sum(values[s]['correct']for s in B),B_held=sum(values[s]['correct']for s in BH),ticks=sum(z['ticks']for z in values.values()))
 a=measure(x['A_evaluations']['A6']);require(x['A_gate']['train']==a['A_train']and x['A_gate']['held']==a['A_held'],'exact actual A gate')
 def norm(ls):return sum(c['local']['applied_norm']for l in ls for c in l['credit']if c.get('local')is not None)
 rows=x['onset_receipts'];require(len(rows)==x['onset_counts']['changed']<=4096 and all(z['no_source_or_target_input']and abs(z['raw_norm']-z['signed_norm'])<1e-6 for z in rows),'actual exact equal norm onset evidence')
 result=dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),A6=a,reference_A6=measure(r['A_evaluations']['A6']),actual_common_A_ticks=sum(l['ticks']for l in x['A_lessons']),A_ticks_matched=x['A_ticks_matched'],A_norm=norm(x['A_lessons']),reference_A_norm=norm(r['A_lessons']),onsets=len(rows),onset_counts=x['onset_counts'])
 if not x['A_gate']['full']:require(not x['B_arms'] and x['qualification']=='NO_A_GATE','no misleading B gate');return result
 b=x['B_arms']['identity_context'];refb=r['B_arms']['identity_context'];require(b['root']==b['fork_restored']==x['fork_root'] and b['A_pre_exact'],'exact native matching signed common fork')
 require([(l['wave'],l['sid'])for l in b['lessons']]==[(w,s)for w in range(1,4)for s in B],'matched native B order')
 final=b['evaluations']['B3'];require(equal(b['signed_code_on'],final)and b['repeat_exact'],'exact full actual repeat')
 fin=measure(final);require(b['outcome']['A_all']==fin['A']and b['outcome']['B_all']==fin['B'],'exact final native outcome')
 result.update(B1=measure(b['evaluations']['B1']),B3=fin,reference_B1=measure(refb['evaluations']['B1']),reference_B3=measure(refb['evaluations']['B3']),raw_code_off=measure(b['raw_code_off']),signed_code_on=measure(b['signed_code_on']),repeat_exact=True,actual_B_ticks=sum(l['ticks']for l in b['lessons']),B_ticks_matched=b['ticks_matched'],B_norm=norm(b['lessons']),reference_B_norm=norm(refb['lessons']),negative_correct=sum(z['correct']for z in b['negative'].values()),negative_count=len(b['negative']))
 return result
if __name__=='__main__':Path(sys.argv[3]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2)+'\n')
