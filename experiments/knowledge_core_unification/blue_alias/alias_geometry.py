"""Actual VSA multi-token/cross-script identity alias geometry; detached only."""
import argparse,hashlib,importlib.util,json,math,sys
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import role_source_panel as rp
import acquired_position_runner as ar
from facet_compiler import base
SRC=Path(__file__).resolve().parents[1]/'source_role_multiaxis'/'compiler.py'
SHA='05318d1f030f14350af13cc26623077678502ceeb99e62fd3f4f99fe7e1db38e'
def sha(x):return hashlib.sha256(x).hexdigest()
def req(v,m):
 if not v:raise RuntimeError(m)
req(sha(SRC.read_bytes())==SHA,'exact prior multiaxis source compiler')
sp=importlib.util.spec_from_file_location('blue_original_multiaxis',SRC);sc=importlib.util.module_from_spec(sp);sys.modules[sp.name]=sc;sp.loader.exec_module(sc)
SEEDS=(3013,3041,3067);ANGLE=.0625
def norm(x):
 n=np.linalg.norm(x);req(n>1e-8 and np.isfinite(n),'valid source direction');return x/n
def span_ids(B,raw,spans):
 ids=B.encode(raw);parts=[bytes(B.mod._GPT2_BYTE_DECODER[c]for c in B.inv[t])for t in ids];whole=b''.join(parts);req(whole==b' '+raw,'actual reversible BPE')
 off=0;iv=[]
 for t,p in zip(ids,parts):iv.append((off,off+len(p),t));off+=len(p)
 results={}
 for s in spans:
  a,b=s['start']+1,s['end']+1;hits=[v for v in iv if v[0]<b and v[1]>a]
  req(hits and whole[a:b]==s['literal'].encode() and all(x in b' \t\r\n'for x in whole[hits[0][0]:a]+whole[b:hits[-1][1]]),'actual literal byte/BPE span')
  results[s['role']]=tuple(t for _,_,t in hits)
 return ids,results
def geometry(seed,enc,B,model,ground,positives):
 basis=rp.role_projection();reference={};by=defaultdict(list)
 # Independently qualified aliases only. Reference selected by byte order
 # from observed source groups, never by geometry quality or query outputs.
 for g in ground:
  if g.kind!='identity':continue
  q=sc.qual(model.g[('identity',g.literal)])
  if q is not None:by[q[0]].append(g.literal)
 def vector(ids):return norm(np.stack([enc.project_token_to_cortex(t).detach().numpy()for t in ids]).sum(axis=0))
 def proj(vec):return norm(basis[:,:24].T@vec)
 for identity,lits in sorted(by.items()):
  literal=min(set(lits));ids=B.encode(literal);reference[identity]=(literal,ids,proj(vector(ids)))
 obs=[];groups=defaultdict(list);raw_groups=defaultdict(list)
 for family,o,c,ids,receipts in positives:
  role=c['requested_role'];partner='receiver'if role=='giver'else'giver';name=c['roles'][role];other=c['roles'][partner];block=rp.ROLES.index(role)
  u=vector(receipts[role]);v=vector(receipts[partner]);raw_a=proj(u);a=reference[name][2]
  raw_anchor=np.zeros(64,dtype=np.float32);anchor=raw_anchor.copy();res=raw_anchor.copy()
  raw_anchor[24*block:24*(block+1)]=raw_a;anchor[24*block:24*(block+1)]=a
  res[24*(1-block):24*(2-block)]=proj(v)
  # Surface detail remains an observed residual and does not change opaque key.
  surface=norm(u+vector(receipts['fact_context']))
  res[48:]=norm(basis[:,48:].T@surface);r=norm(res)
  rawq=norm(math.cos(ANGLE)*raw_anchor+math.sin(ANGLE)*r);q=norm(math.cos(ANGLE)*anchor+math.sin(ANGLE)*r)
  req(abs(float(np.dot(anchor,q))-math.cos(ANGLE))<2e-6,'angular contextual bound')
  k=(role,name);groups[k].append(q);raw_groups[k].append(rawq)
  obs.append(dict(family=family,source=o.sid,source_sha=sha(o.raw),role=role,identity=name,partner=other,literal=next(s['literal']for s in c['spans']if s['role']==role),actual_ids=list(ids),span_ids={k:list(v)for k,v in receipts.items()},raw_anchor=raw_anchor.tolist(),canonical_anchor=anchor.tolist(),residual=r.tolist(),raw_query=rawq.tolist(),canonical_query=q.tolist()))
 bykey={}
 for k,qs in groups.items():
  x=np.stack(qs);y=np.stack(raw_groups[k]);i=np.triu_indices(len(x),1)
  bykey[str(k)]=dict(count=len(x),canonical_min=float((x@x.T)[i].min()),canonical_below_merge=int(((x@x.T)[i]<.985).sum()),raw_min=float((y@y.T)[i].min()),raw_below_merge=int(((y@y.T)[i]<.985).sum()),surface_distinct=len({sha(np.asarray(z,dtype=np.float32).tobytes())for z in qs}))
 cross=[];keys=list(groups)
 for i,k in enumerate(keys):
  for j in range(i):
   if keys[j][0]==k[0]:cross.append(float((np.stack(groups[k])@np.stack(groups[keys[j]]).T).max()))
 return dict(seed=seed,reference={k:{'literal':lit.decode(),'ids':list(ids),'anchor':a.tolist()}for k,(lit,ids,a)in reference.items()},key_groups=bykey,canonical_below_merge=sum(x['canonical_below_merge']for x in bykey.values()),raw_below_merge=sum(x['raw_below_merge']for x in bykey.values()),same_key_min_canonical=min(x['canonical_min']for x in bykey.values()),same_key_min_raw=min(x['raw_min']for x in bykey.values()),same_role_cross_identity_max=max(cross),observations=obs)
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 torch,Flat,*_=ar.source(a.repo.resolve(),a.assets.resolve())
 from ziwago.core.sdr import CompositionalVSABPEEncoder
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 B=base.BPE(a.repo/'ziwago/app/tokenizer.py',a.assets/'data/gpt2/vocab.json',a.assets/'data/gpt2/merges.txt');ground=sc.grounding();train,tests=sc.dataset();model=sc.Compiler(ground,train)
 positives=[];negative=Counter()
 for family,o in [('observed',o)for o in train]+[(k,o)for k,o,_ in tests]:
  c=model.compile(o.raw)
  if c['status']!='candidate':negative[(family,c['status'])]+=1;continue
  req(not c['authority'],'source chart candidate not authority')
  ids,receipts=span_ids(B,o.raw,c['spans']);positives.append((family,o,c,ids,receipts))
 req(len(positives)==144 and sc.qual(model.g[('identity',b'Ash')])is None and sc.qual(model.g.get(('identity',b'Qxz'),{}))is None,'observed and held candidate inventory; ambiguous/unknown refused')
 result={'status':'DETACHED_CANONICAL_ALIAS_GEOMETRY','source':ar.RUNTIME,'actual_source_candidates':len(positives),'actual_literal_spans':sum(len(z[4])for z in positives),'multitoken_spans':sum(len(ids)>1 for z in positives for ids in z[4].values()),'candidate_statuses':{str(k):v for k,v in negative.items()},'seeds':{}}
 for seed in SEEDS:
  enc=CompositionalVSABPEEncoder(vocab_path=str(a.assets/'data/gpt2/vocab.json'),merges_path=str(a.assets/'data/gpt2/merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=seed)
  result['seeds'][seed]=geometry(seed,enc,B,model,ground,positives)
 a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
 print(json.dumps({seed:{k:x[k]for k in ('canonical_below_merge','raw_below_merge','same_key_min_canonical','same_key_min_raw','same_role_cross_identity_max')}for seed,x in result['seeds'].items()},indent=2))
if __name__=='__main__':main()
