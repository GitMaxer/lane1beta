"""Independent actual identity-retention matched fork receipt verifier."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import torch
import panel as rp
from native_flat_scope import require
from shared_pins import PINNED
from relation_acquisition import A,AH,B,BH,EOS
from verify_native_map import inspect_query
from native_identity_map import MODES,identity_mask

def geometry(mode,results):
 panel={q.source_id:q for q in rp.source_panel()};items=[]
 for sid,r in results.items():
  if not r['preparation'][0].get('bound')or not r['rows']:continue
  q=panel[sid];v=r['rows'][0]
  if not v['eventful']or 'feature'not in v:continue
  z=torch.tensor(v['feature'],dtype=torch.float32);raw=z*identity_mask(len(z),q.cue.role,q.context.literal,q.operation,q.cue.literal,mode).to(z)
  items.append((q.cue.literal,q.context.literal,z.numpy().astype(np.float64),raw.numpy().astype(np.float64)))
 if len(items)<2:return dict(observations=len(items))
 x=np.stack([r[2]for r in items]);y=np.stack([r[3]for r in items]);x/=np.linalg.norm(x,axis=1,keepdims=True);y/=np.linalg.norm(y,axis=1,keepdims=True);i,j=np.triu_indices(len(items),1);ident=np.equal.outer([r[0]for r in items],[r[0]for r in items])[i,j];ctx=np.equal.outer([r[1]for r in items],[r[1]for r in items])[i,j];a=(x@x.T)[i,j];b=(y@y.T)[i,j];same=ident&ctx
 if same.any():require(float(np.max(np.abs(a[same]-b[same])))<1e-12,'same typed source geometry')
 mask=(~ident)&ctx;return dict(observations=len(items),same_context_cross_identity_pairs=int(mask.sum()),raw_mean=float(np.abs(b[mask]).mean())if mask.any()else None,bound_mean=float(np.abs(a[mask]).mean())if mask.any()else None)

def verify(path,reference=None):
 raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored']and x['source_pins']==PINNED and not x.get('failure'),'completed exact native common A fork');require(tuple(x['A'])==A and tuple(x['AH'])==AH and tuple(x['B'])==B and tuple(x['BH'])==BH,'frozen source split')
 require([(l['phase'],l['wave'],l['sid'])for l in x['A_lessons']]==[('A',w,s)for w in range(1,x['waves']+1)for s in A],'common A lesson order')
 last=x['A_evaluations']['A'+str(x['waves'])]
 for k,r in x['A_evaluations'].items():require(tuple(r)==A+AH+B+BH,'frozen A read scope');[inspect_query(v)for v in r.values()]
 if reference is not None:
  ref=json.loads(Path(reference).read_bytes());require(hashlib.sha256(Path(reference).read_bytes()).hexdigest()==x['reference_sha']and all(v==ref['arms']['typed']['evaluations'][k]for k,v in x['A_evaluations'].items())and x['reference_A_exact'],'independent original A actual receipt parity')
 old=[s for s in A+AH if last[s]['correct']];out=dict(seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),A_previous=len(old),root_restored=True,arms={});require(set(x['B_arms'])==set(MODES),'matched B arm inventory')
 for mode,a in x['B_arms'].items():
  require(a['root']==x['fork_root']==a['fork_restored']and a['A_pre_exact'],'actual same-owner fork restore')
  require([(l['phase'],l['wave'],l['sid'])for l in a['lessons']]==[('B',w,s)for w in range(1,x['b_waves']+1)for s in B],'matched B lesson order')
  require(all(len(l['writes'])==1 and l['preparation'][0]['bound']for l in a['lessons']),'actual source teacher writes')
  for r in a['B_zero'].values():inspect_query(r)
  rep=dict(evaluations={},actual_updates=sum(int(c['native_updated'])for l in a['lessons']for c in l['credit']))
  for phase,results in a['evaluations'].items():
   require(tuple(results)==A+AH+B+BH,'frozen B eval scope');[inspect_query(r)for r in results.values()]
   rep['evaluations'][phase]=dict(A_retained=sum(results[s]['correct']for s in old),A_all=sum(results[s]['correct']for s in A+AH),B_all=sum(results[s]['correct']for s in B+BH),geometry=geometry(mode,results),old_immediate_eos=sum(not results[s]['correct']and results[s]['finish']=='learned_eos'and not results[s]['output']for s in old))
  final=a['evaluations']['B'+str(x['b_waves'])];expected=dict(A_previous=len(old),A_retained=sum(final[s]['correct']for s in old),A_all=sum(final[s]['correct']for s in A+AH),B_all=sum(final[s]['correct']for s in B+BH));require(a['outcome']==expected,'independent retention result');rep['outcome']=expected
  if mode=='identity_context':
   require(a['repeat']==final and a['repeat_exact'],'causal identity original repeat identity');[inspect_query(v)for v in a['swapped'].values()];rep['causal_swap']=dict(original=sum(r['correct']for r in final.values()),swapped=sum(r['correct']for r in a['swapped'].values()),repeat_exact=True)
  rep['negative']={}
  for sid,r in a['negative'].items():
   inspect_query(r);admitted=a['negative_map_receipts'].get(sid,{}).get('admitted',0)
   if sid in ('neg-unknown-person','neg-unknown-context','neg-ambiguous-context'):require(admitted==0 and not r['preparation'][0]['bound'],'unknown/ambiguous native identity admission')
   rep['negative'][sid]=dict(correct=r['correct'],output=r['output'],finish=r['finish'],admitted=admitted)
  out['arms'][mode]=rep
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--reference',type=Path);a=p.parse_args();torch.set_num_threads(1);a.out.write_text(json.dumps(verify(a.source,a.reference),indent=2,ensure_ascii=False)+'\n')
