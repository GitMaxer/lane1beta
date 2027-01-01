"""Post-lock independent dev-only adversarial control: fully forged new pin."""
import json
from proof_delta import *
from proof_wire import encode_result,pack,unpack
from churn import create,step
from recursive import Session
b,s,q,truth,labels,pins,w,places,fixed,roots,mids=create(60001,n=4);x=Session(b,s);base=store_base(encode_result(x.query(q),x),x,q).next_base
s,x,detail=step('evidence_revision',b,s,pins,places,roots,mids);new=encode_result(x.query(q),x);old=json.loads(unpack(new));cid,c=next(iter(old['cue_table'].items()));c['candidates'][0][3][0][3]='0'*64;c['candidates'][0][3][0][4]='1'*64;newid=sha(encode(c));del old['cue_table'][cid];old['cue_table'][newid]=c
for o in old['outcomes']:o['cue_certificates']=[newid if t==cid else t for t in o['cue_certificates']]
forged=pack(old,base.owner);delta=make_delta(base.raw,forged,base.request_pin);assert apply_delta(base.raw,delta,base.request_pin)==forged;status=verify_delta(base,delta,x,q).status;assert status=='mismatch'
print(json.dumps({'test':'arbitrary forged new raw/claim SHA, all structural hashes recomputed','structural_exact':True,'live_rejected':status},sort_keys=True))
