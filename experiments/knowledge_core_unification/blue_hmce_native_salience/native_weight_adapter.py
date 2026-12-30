"""One exact native stimulus method clone, replace only source-qualified occurrence weight.
No handwritten alternative physical path, no target IDs, no temporal double-call.
"""
from __future__ import annotations
import hashlib,inspect,textwrap,math
import numpy as np
import torch

def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
class NativeWeightPlan:
 def __init__(self,ids,stock_weights,candidate_weights,receipt_sha,*,max_delta=16.):
  self.ids=tuple(ids);self.stock=tuple(float(w)for w in stock_weights);self.weights=tuple(float(w)for w in candidate_weights);self.receipt_sha=receipt_sha
  require(len(self.ids)==len(self.stock)==len(self.weights)>0 and all(type(t)is int and t>=0 for t in self.ids),'exact actual retained token occurrences')
  require(type(receipt_sha)is str and len(receipt_sha)==64 and all(math.isfinite(x)and x>0 for x in self.stock+self.weights),'positive source-qualified weights')
  require(abs(sum(self.stock)-sum(self.weights))<1e-8*max(1.,sum(self.stock))and sum(abs(a-b)for a,b in zip(self.stock,self.weights))<=max_delta,'matched total weight, bounded change')
  self.calls=[]
 def choose(self,pos,tid,original):
  require(pos==len(self.calls)and pos<len(self.ids)and tid==self.ids[pos]and abs(float(original)-self.stock[pos])<=1e-10*max(1.,self.stock[pos]),'actual native occurrence/stock weight differs from sealed proposal')
  chosen=self.weights[pos];self.calls.append((pos,tid,float(original),chosen));return chosen
 def consumed(self):return len(self.calls)==len(self.ids)

def compile_native_weighted(method,plan,expected_source_sha):
 """Use exactly unmodified native arith/temporal transmit except weight scalar.
 `method` must be the actual pinned Flat method, not a wrapper or mock.
 """
 source=textwrap.dedent(inspect.getsource(method));require(sha(source.encode())==expected_source_sha,'exact native stimulus method source pin')
 needle='        weighted_sum = weighted_sum + ach_w * v';require(source.count(needle)==1,'native ACh weight seam')
 changed=source.replace(needle,'        ach_w = _blue_weight_choice(pos, tid, ach_w)\n'+needle)
 ns=dict(method.__globals__);ns['_blue_weight_choice']=plan.choose;code=compile(changed,inspect.getsourcefile(method)+'#blue_typed_salience','exec');exec(code,ns);fn=ns[method.__name__]
 return fn,dict(original_sha=expected_source_sha,clone_sha=sha(changed.encode()),proposal_sha=plan.receipt_sha)

def stock_weights(core,ids):
 """Receipt-only restatement of pinned original stock ACh window, validated inside clone."""
 stop={"the","a","an","to","of","in","on","is","are","was","were","and","or","for","with","that","this","it","do","can","you","what","how","why","where","when","who","tell","me","about"};p_strip=" .,!?;:'()[]{}"+chr(34)
 return [3.5*(1.+.15*(p/float(max(1,len(ids)))))if len(core.decode_token(t).strip(p_strip).lower())>=4 and core.decode_token(t).strip(p_strip).lower()not in stop else .25 for p,t in enumerate(ids)]
