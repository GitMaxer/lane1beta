"""Independent receipt and geometric verifier for completed HDC06/HDC12 reports."""
from pathlib import Path
import argparse,json,hashlib
from unittest.mock import patch
import numpy as np
import torch
import panel as rp
from native_flat_scope import require,t_sha
from native_context_map import typed_mask
from native_involution_map import transform_spec
from native_phase_map import phase_mask
from shared_pins import PINNED
from relation_acquisition import A,AH,B,BH,EOS

def inspect_query(r):
 expected=r['expected_ids'];rows=r['rows'];mesh=r['mesh'];require(len(rows)==len(mesh),'row/mesh count')
 features=0
 for row,m in zip(rows,mesh,strict=True):
  require(row['position']==m['position'] and row['frame_ticks']==m['frame_ticks'] and row['feature_sha']==m['feature_sha'] and row['scores_sha']==m['scores_sha'] and row['eventful']==m['eventful'] and m['vocab_count']==50257,'actual full-vocabulary feature/score/frame receipt')
  require(all(type(t)is int for t in row['frame_ticks']),'physical tick type')
  if 'feature'in row:
   x=torch.tensor(row['feature'],dtype=torch.float32);require(x.ndim==1 and x.numel()==516 and t_sha(x)==row['feature_sha'],'serialized native feature exact SHA');features+=1
 result=bool(r['output']==r['expected']and r['finish']=='learned_eos'and all(m['eventful']for m in mesh)and len(rows)==len(expected)and all(row.get('target')==row['winner'] for row in rows))
 if result:
  require(expected[-1]==EOS and all(row['prefix']==expected[:i]and row['position']==i and row['winner']==expected[i]for i,row in enumerate(rows)),'strict native EOS/prefix answer')
 require(r['correct']==result,'independent correctness recomputation')
 return result,features,len(rows),sum(len(m['frame_ticks'])for m in mesh)

def geometry(mode,results,legacy,fixture_names=None):
 if fixture_names is not None:
  with patch.object(rp,"NAMES",tuple(fixture_names)):panel={q.source_id:q for q in rp.source_panel()}
 else:panel={q.source_id:q for q in rp.source_panel()}
 z=[]
 for sid,r in results.items():
  if sid not in panel or not r['preparation'][0].get('bound')or not r['rows']:continue
  q=panel[sid];v=r['rows'][0]
  if not v['eventful']or 'feature'not in v:continue
  x=torch.tensor(v['feature'],dtype=torch.float32);c=q.context.literal
  if legacy:raw=x*typed_mask(len(x),q.cue.role,c,q.operation,mode).to(x)
  elif fixture_names is not None:raw=x*phase_mask(len(x),q.cue.role,c,q.operation,q.cue.literal,0,mode).to(x)
  else:
   i,s=transform_spec(len(x),q.cue.role,c,q.operation,mode);raw=x[i]*s.to(x)
  z.append((sid,c,x.numpy().astype(np.float64),raw.numpy().astype(np.float64)))
 if len(z)<2:return dict(observations=len(z),cross_pairs=0),{s:r for s,_,_,r in z}
 x=np.stack([r[2]for r in z]);y=np.stack([r[3]for r in z]);x=x/np.linalg.norm(x,axis=1,keepdims=True);y=y/np.linalg.norm(y,axis=1,keepdims=True);c=[r[1]for r in z];i,j=np.triu_indices(len(z),1);same=np.equal.outer(c,c)[i,j];a=(x@x.T)[i,j];b=(y@y.T)[i,j]
 err=float(np.max(np.abs(a[same]-b[same])))if same.any()else 0.;require(err<1e-12,'orthogonal same-context physical geometry')
 return dict(observations=len(z),cross_pairs=int((~same).sum()),raw_cross_mean=float(np.abs(b[~same]).mean())if (~same).any()else None,bound_cross_mean=float(np.abs(a[~same]).mean())if (~same).any()else None,within_error=err),{s:r for s,_,_,r in z}

def verify(path,partial=False):
 raw=path.read_bytes();x=json.loads(raw);require((partial or x['status']=='complete') and x['source_pins']==PINNED,'complete source-pinned run')
 legacy='typed'in x['modes'];all_sids=tuple(A+AH+B+BH);require(tuple(x['A'])==A and tuple(x['AH'])==AH and tuple(x['B'])==B and tuple(x['BH'])==BH,'frozen evaluation inventory')
 report=dict(file=path.name,source_sha=hashlib.sha256(raw).hexdigest(),status=x['status'],seed=x['seed'],arms={});base=None;expected_schedule=[(phase,w,s)for phase,ss,limit in(('A',A,x['waves']),('B',B,x['b_waves']))for w in range(1,limit+1)for s in ss]
 for mode,a in x['arms'].items():
  require(not a.get('failure'),'native arm failed');lessons=a['lessons'];schedule=[(l['phase'],l['wave'],l['sid'])for l in lessons];require(schedule==expected_schedule[:len(schedule)],'fixed native lesson ordering')
  if not partial:require(schedule==expected_schedule and a['root_restored'],'complete matched schedule / exact root restore')
  out=dict(lessons=len(lessons),credit_updates=sum(int(c['native_updated'])for l in lessons for c in l['credit']),evaluations={},score_rows=0,feature_receipts=0,physical_frame_ticks=0)
  for l in lessons:
   require(len(l['writes'])==1 and l['preparation'][0]['bound'] and l['preparation'][0]['source_policy']=='source_only','current actual teacher source')
   source=l['preparation'][0]['actual_source_ids'];response=l['writes'][0]['native_response_content'];require(len(response)>0 and all(t not in source for t in response if t!=EOS),'teacher not supplied as observed source')
  for phase,results in a['evaluations'].items():
   require(tuple(results)==all_sids,'complete frozen evaluation order');n=0
   for sid,r in results.items():
    good,f,c,t=inspect_query(r);out['score_rows']+=c;out['feature_receipts']+=f;out['physical_frame_ticks']+=t;n+=good
   geom,phys=geometry(mode,results,legacy,x.get("fixture_names"));out['evaluations'][phase]=dict(A=sum(results[s]['correct']for s in A),AH=sum(results[s]['correct']for s in AH),B=sum(results[s]['correct']for s in B),BH=sum(results[s]['correct']for s in BH),geometry=geom)
   if phase=='0':
    if mode=='raw':base=phys
    elif base is not None:
     common=sorted(set(base)&set(phys));out['baseline_physical_inverse']=dict(common=len(common),exact=sum(np.array_equal(base[s],phys[s])for s in common),worst=float(max((np.max(np.abs(base[s]-phys[s]))for s in common),default=0.)))
  if a.get('swapped') is not None:
   final=a['evaluations']['B'+str(x['b_waves'])if x['b_waves']else'A'+str(x['waves'])]
   require(a['repeat']==final and a.get('repeat_exact'),'fixed owner source repeat')
   for r in a['swapped'].values():inspect_query(r)
   out['swapped_correct']=sum(r['correct']for r in a['swapped'].values());out['original_correct']=sum(r['correct']for r in final.values());out['repeat_exact']=True
  if 'negative'in a:
   for r in a['negative'].values():inspect_query(r)
   receipt=a['negative_map_receipts'];out['negatives']={sid:dict(output=r['output'],finish=r['finish'],correct=r['correct'],source_bound=r['preparation'][0]['bound'],admitted=sum(v.get('admitted',0)for k,v in receipt.items()if k==sid or k.startswith(sid+':position')))for sid,r in a['negative'].items()}
   for sid in ('neg-unknown-person','neg-unknown-context','neg-ambiguous-context'):
    if sid in out['negatives']:require(not out['negatives'][sid]['source_bound']and out['negatives'][sid]['admitted']==0,'unwitnessed source admitted to context binding')
  if 'baseline_control_audit'in a:out['baseline_control_audit']=a['baseline_control_audit']
  if 'native_dht'in a:out['native_dht']={k:v for k,v in a['native_dht'].items()if k!='rows'}
  report['arms'][mode]=out
 return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--partial',action='store_true');a=p.parse_args();torch.set_num_threads(1);r=verify(a.source,a.partial);a.out.write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n')
