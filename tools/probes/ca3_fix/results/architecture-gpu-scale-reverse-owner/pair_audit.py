"""Read-only actual native role/assignment pair measures; no new native observations."""
import collections,gzip,json
from pathlib import Path
root=Path(__file__).parent.parent;output={}
for name in ['architecture-gpu-router-full-panel','architecture-gpu-native-full-panel','architecture-gpu-native-scale','architecture-gpu-scale-same-owner','architecture-gpu-scale-reverse-owner']:
 for f in (root/name).glob('*.jsonl.gz'):
  rows=list(map(json.loads,gzip.open(f,'rt')));devices=collections.defaultdict(list)
  for z in rows:
   if z['stage']=='free':devices[z['device']].append(z['row'])
  for d,rr in devices.items():
   assert len(rr)==16 and len({z['case_id']for z in rr})==16
   role=collections.defaultdict(list);assignment=collections.defaultdict(list)
   for r in rr:
    parts=r['case_id'].rsplit('-',2);assignment[(parts[0],parts[-1])].append(r);role[r['pair']].append(r)
   assert len(role)==len(assignment)==8 and all(len(v)==2 for v in role.values()) and all(len(v)==2 for v in assignment.values())
   def metrics(g):
    groups={str(k):{'both_available':all(z['full_rank'][0]['eventful']for z in v),'both_exact':all(z['exact_eos']for z in v),'heldout':v[0]['split']=='heldout','new_object':'bowl' in v[0]['case_id']}for k,v in g.items()}
    return {'groups':groups,'both_available':sum(v['both_available']for v in groups.values()),'both_exact':sum(v['both_exact']for v in groups.values()),'heldout_both_exact':sum(v['both_exact']and v['heldout']for v in groups.values()),'new_object_both_exact':sum(v['both_exact']and v['new_object']for v in groups.values())}
   output[name+'/'+d]={'individual_exact':sum(r['exact_eos']for r in rr),'role_pairs':metrics(role),'assignment_pairs':metrics(assignment)}
print(json.dumps(output,indent=2))
