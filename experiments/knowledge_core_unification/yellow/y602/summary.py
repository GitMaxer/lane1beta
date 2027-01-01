import json,sys
from pathlib import Path
SEEDS=(28591,28593,28597);POLICIES=('gibbs','markov','original','minimum_mass')
def summary(directory):
 out=dict(owners=[],committed=0,speculative=0,actual_branch_inverse_checks=0,actual_local_checks=0,policies={k:dict(attempts=0,route_covered=0,qualified_actual=0) for k in POLICIES},unique_actual_qualified=0,unique_actual_requests=0)
 for seed in SEEDS:
  a=json.loads((directory/f'{seed}.audit.json').read_text());assert a['status']=='complete' and a['seed']==seed;out['owners'].append(a);out['committed']+=a['committed'];out['speculative']+=a['speculative'];out['actual_branch_inverse_checks']+=a.get('branch_inverse_checks',0);out['actual_local_checks']+=a.get('actual_local_checks',0)
  for k in POLICIES:
   m=out['policies'][k];m['attempts']+=1;p=a.get('policies',{}).get(k,{});m['route_covered']+=bool(p.get('route_covered',False));m['qualified_actual']+=bool(p.get('qualified_actual',False))
  out['unique_actual_qualified']+=sum(v['status']=='qualified_actual' for v in a['arms'].values());out['unique_actual_requests']+=sum(v['status']!='route_unavailable' for v in a['arms'].values())
 out['physical_computations']=out['committed']+out['speculative'];return out
if __name__=='__main__':print(json.dumps(summary(Path(sys.argv[1])),indent=2))
