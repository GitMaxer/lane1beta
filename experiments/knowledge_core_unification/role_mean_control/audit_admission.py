"""Replay the prior actual static component paired evidence; no new native run."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from admission import RidgeAdmission
from native_role_bridge import Observation,RUNTIME

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();rows=[]
 for r in json.loads(a.raw.read_text())['rows']:
  seed,kind=r['seed'],r['kind'];owner=hashlib.sha256(f'static-component-no-owner:{seed}:{kind}'.encode()).hexdigest();parts=[[],[],[]]
  for z in r['raw']:
   i,j=z['anchor'],z['context'];o=Observation(f'{i}:{j}',f'a{i}',f'source:{i}:{j}',1,f'context:{j}',tuple(z['chart']),tuple(z['query']),z['sha'],owner,RUNTIME,'native_component');parts[j//3].append(o)
  gate=RidgeAdmission.fit(*parts[:2],scope='native_component');test=gate.evaluate_external(parts[2]);assert not gate.admitted;assert all(not x['execution_permitted']for x in test);rows.append(dict(seed=seed,kind=kind,admitted=gate.admitted,evidence={k:dict(v)for k,v in gate.evidence.items()},external_test=list(test)))
 a.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n');print('actual static paired evidence:',len(rows),'panels,',sum(len(r['external_test'])for r in rows),'held test rows, ridge admissions',sum(r['admitted']for r in rows))
if __name__=='__main__':main()
