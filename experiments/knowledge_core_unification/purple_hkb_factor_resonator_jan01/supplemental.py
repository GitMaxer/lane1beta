import json
from pathlib import Path as FilePath
from hashlib import sha256
import panel
from panel import create
from retrieval import prepare,resonate,certify,encode
from factor import Theta,sha
from experiments.knowledge_core_unification.hkb.contract import decode
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
SUP=(63203,63209);panel.DEV=SUP
x=json.loads(FilePath('../purple-hkb-factor-access-jan01/policy.json').read_bytes())['locked'];theta=Theta(**x['theta']);policy=x['policies']['learned'];rows=[]
for seed in SUP:
 body,samples,reg,scope,clock,d,ops,w=create(seed);q=samples[7];assert q.expected[0].endswith('ctx-1') and q.expected[1]=='patient' and q.expected[2][2].endswith('rev-3');result=[]
 for phase in ('initial','corrected_endpoint','revoked_witness'):
  change=None
  if phase=='corrected_endpoint':
   event=scope+'-ctx-1-reverse-c-3';ops=[]
   for pin,row in list(body.owner._active.values()):
    if row.event!=event:continue
    raw=next(decode(raw) for op,raw in reversed(body.owner._journal) if op=='write' and decode(raw)['source']==row.source);raw['right']=scope+'-corrected-end';raw['revision']+=1;ops.append(Write(encode(raw),row.revision))
   assert len(ops)==2;change=body.write(tuple(ops))
  elif phase=='revoked_witness':
   event=scope+'-ctx-1-reverse-b-3';pin=next(pin for pin,row in body.owner._active.values() if row.event==event);change=body.write((Revoke(_receipt(pin)),))
  p=prepare(body,reg,scope,clock,q,theta,policy);r=resonate(p);ds=[certify(body,p,q,m,r.proposal) for m in ('flat','exhaustive','bound','recurrent_bound')];assert len({(a.status,a.candidate,a.nodes) for a in ds})==1;d0=ds[0];result.append(dict(phase=phase,state=body._state(),status=d0.status,nodes=d0.nodes,proposal=d0.candidate,recurrent=r.status,all_parity=True,source_change=None if change is None else dict(status=change.status,operations=change.operations),proof_sha=sha256(p.wire()).hexdigest()))
 rows.append(dict(seed=seed,width=w,theta_sha=theta.pin,expected_initial=q.expected,phases=result))
FilePath('supplemental.json').write_text(json.dumps(rows,indent=2,sort_keys=True));print(json.dumps(rows,indent=2))
