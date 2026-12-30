"""Recompute captured physical scores/receipts independently, never restore a model."""
import gzip,json,hashlib,base64
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
raw=gzip.decompress((p/"component_actual.json.gz").read_bytes());r=json.loads(raw)
assert hashlib.sha256(raw).hexdigest()=="131106a1e0240eb1685457e24153b00ebd6707a98eb5bc62497d039b16ae1a55"
def decode(x):
 b=base64.b64decode(x["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==x["sha256"]
 d=np.dtype(x["dtype"]);a=np.frombuffer(b,dtype=d).reshape(x["shape"]);assert np.isfinite(a).all();return a
def walk(x):
 if type(x)is dict:
  if {"b64","dtype","shape","sha256"}<=set(x):decode(x);return 1
  return sum(walk(v)for v in x.values())
 if type(x)is list:return sum(walk(v)for v in x)
 return 0
n=walk(r);assert n==233
stock=r["rows"][0];sv=decode(stock["scores"]);sq=decode(stock["query"]);sf=decode(stock["feature"]);summary=[]
for a in r["rows"]:
 s=decode(a["scores"]);q=decode(a["query"]);f=decode(a["feature"])
 assert len(s)==50257 and a["eventful"] and a["ticks"]==8 and a["commit"] is None
 assert a["restored"]==r["owner_sha"]==a["state_before"] and a["weight_pin"]==r["static_weight_sha"]and a["projector_pin"]==r["projector_sha"]
 assert a["winner_observation"]==int(np.argmax(s))
 top=np.sort(s)[-2:];assert np.float32(top[1]-top[0])==np.float32(a["top_margin"])
 assert np.float32(s[-1]-max(s[:-1]))==np.float32(a["eos_margin"])
 if a["arm"] in ("unsupported","no_expression_authority","continuation"):
  for key in ("query","input","frames","eventful","feature","scores","winner_observation","top_margin","eos_margin","state_after","restored"):assert a[key]==stock[key]
 ang=0. if np.array_equal(q,sq)else float(np.degrees(np.arccos(np.clip(q.astype(float)@sq.astype(float)/(np.linalg.norm(q.astype(float))*np.linalg.norm(sq.astype(float))),-1,1))))
 summary.append(dict(arm=a["arm"],winner=int(np.argmax(s)),EOS_rank=int((s>s[-1]).sum())+1,angle_deg=ang,score_delta=float(np.max(np.abs(s-sv))),feature_delta=float(np.linalg.norm(f-sf)),top_margin=a["top_margin"],eos_margin=a["eos_margin"]))
print(json.dumps(dict(status="PASS",packed_tensors=n,rows=summary),indent=2))
