"""Independent read-only historical A, mixed source, actual B and retention audit."""
import argparse,collections,hashlib,json,math
from pathlib import Path
import numpy as np
from audit_g11 import decode,cosine,norm,check_scores,phys
from audit_property import transport_receipt,acquired
from history_m0 import HistoricalM0,selected,A_W,A_CLOCK
import mixed_source as ms
import source_property as ps
import panel_property as bv
import panel_v22 as av
import run_g11 as g11
BRANCHES=('mixed_typed','mixed_common','mixed_deranged')
def req(v,m):
 if not v:raise RuntimeError(m)
def verify_free(r,case):
 want=list(case['response_ids'])+[50256]if case['response']is not None else None
 req(r['expected']==want,'actual free source evaluation target provenance')
 n,_=check_scores(r);f=phys(r);req(len(f)==r['actual']['physical_ticks'],'actual native physical ticks')
 if want is not None:
  req(r['exact']==(r['actual']['decision_ids']==want and r['actual']['learned_eos'] and r['actual']['eventless_decisions']==0 and r['actual']['observed_output'].strip()==case['response']),'actual complete learned content and EOS')
  req(r['inside_read_W']==r['W_after'],'no read-only W actuation')
 return n,len(f)
def source_transport(e,case,branch):
 key=ms.literal(case['prompt'].encode())[0];f=ms.family(case['prompt'].encode())
 if f=='property':
  row=dict(e,mode=ms.PMODE[branch]);return transport_receipt(row,case)
 req(f=='badge','literal source family')
 # In every property fork the badge carrier remains exact historical G11
 # source_cue, not common, not typed, not deranged.
 x,y=decode(e['input'],64),decode(e['delivered'],64);d=g11.anchor(key)
 req(hashlib.sha256(d.tobytes()).hexdigest()==e['anchor_sha']and e['status']=='transported','original badge source-cue anchor retained')
 a=np.array(x);u=a/np.linalg.norm(a);t=d-(d@u)*u
 expect=(np.linalg.norm(a)*(math.cos(.35)*u+math.sin(.35)*t/np.linalg.norm(t))).astype(np.float32)
 req(np.array_equal(expect,np.array(y,dtype=np.float32)),'actual original badge carrier exact all forks')
 return math.acos(max(-1,min(1,cosine(x,y)))),abs(norm(y)/norm(x)-1)
def audit(path,prior,partial=False):
 hist=HistoricalM0(prior);start=agate=bridge=recheck=anchor=terminal=None;preA={};postA={};warmA={};hashraw=hashlib.sha256();n=0;bad=False
 for l in Path(path).open('rb'):
  hashraw.update(l);n+=1
  try:r=json.loads(l)
  except json.JSONDecodeError:
   bad=True
   if partial:continue
   raise
  s=r['stage']
  if s=='start':start=r
  elif s=='acquired_A_gate':agate=r
  elif s=='B_BPE_cache_bridge':bridge=r
  elif s=='B_BPE_A_recheck':recheck=r
  elif s=='A_snapshot':anchor=r
  elif s=='terminal':terminal=r
  if r.get('study_stage')=='found_A':
   hist.observe(r)
   if s=='panel' and r['tag']=='pre':preA[r['key']]=r
   if s=='panel' and r['tag']=='post':postA[r['key']]=r
  elif r.get('study_stage')=='cache_bridge' and s=='panel':warmA[r['key']]=r
 req(start and start['seed']==av.SEED and tuple(start['branches'])==BRANCHES and start['eligibility']['eligible'],'actual mixed eligibility, seed and predeclared arms')
 A={r['key']:r for r in start['cases_A']};req(len(A)==34,'original badge inventory')
 out=dict(raw_sha256=hashraw.hexdigest(),lines=n,partial=partial,parse_failure=bad,terminal=terminal,branches={})
 if agate:
  ref=hist.result(agate['current_acquired_raw_owner'],agate['W'],agate['tick'],agate['sidecar'])
  req(all(agate[k]==v for k,v in ref.items()),'independent exact historical M0 observed A receipt gate')
  req(len(preA)==len(postA)==32 and set(preA)==set(postA),'complete A observed evaluation')
  for case in A:
   if A[case]['response']is not None:
    verify_free(preA[case],A[case]);verify_free(postA[case],A[case])
  strict=all(acquired(preA[k],postA[k])for k in preA);req(strict==agate['strict_A32'],'actual acquired A all32')
  out['A_gate']=dict(historical=ref,strict_A32=strict)
 if anchor:
  req(agate and agate['all_observed_receipts_exact']and agate['strict_A32']and bridge['noncache_exact'] and bridge['noncache_fields_before']==bridge['noncache_fields_after']and bridge['W']==agate['W']==A_W and bridge['tick']==agate['tick']==A_CLOCK,'actual cache-only bridge after exact historical acquired A')
  req(len(warmA)==32 and set(warmA)==set(postA)and all(selected(warmA[k])==selected(postA[k])for k in warmA)and recheck['same_observed_A_full_receipts']==32 and recheck['all_A_exact'],'independent full actual A recheck after B cache warm')
  req(anchor['owner']==bridge['owner_after']==recheck['current_owner'] and anchor['W']==A_W and anchor['tick']==A_CLOCK,'exact actual common acquired A snapshot')
  B={r['key']:r for r in bridge['cases_B']};req(len(B)==32,'actual complete property B cohort')
  _,exp=bv.inventory()
  for r in exp:
   case=B[r['key']];req(all(case[k]==v for k,v in r.items()),'fixed B actual literal inventory')
   ids=bv.SYMBOL_IDS if r['dimension']=='A'else bv.VALUE_IDS;labels=ps.SYMBOLS if r['dimension']=='A'else ps.VALUES
   req(not(set(case['prompt_ids'])&set(ids))and case['response_ids']==[ids[labels.index(r['response'])]],'actual B hidden opposite property absence')
  out['cache_bridge']=dict(noncache_exact=True,all32_physical_score_receipts_exact=True,owner_before=bridge['owner_before'],owner_after=bridge['owner_after'])
 else:
  if terminal and terminal['status']=='COMPLETE_CONDITIONAL_MIXED_FORK':raise RuntimeError('missing acquired checkpoint')
  return out
 for branch in BRANCHES:
  rows=[]
  for l in Path(path).open('rb'):
   try:r=json.loads(l)
   except json.JSONDecodeError:
    if partial:continue
    raise
   if r.get('branch')==branch:rows.append(r)
  ends=[r for r in rows if r['stage']=='B_fork_terminal']
  if not ends:req(partial,'missing complete branch');continue
  starts=[r for r in rows if r['stage']=='B_fork_start'];restores=[r for r in rows if r['stage']=='B_fork_restored']
  req(len(starts)==len(ends)==len(restores)==1,'complete one actual branch start/end/restored')
  s,e,t=starts[0],ends[0],restores[0]
  req(all(s[k]==anchor[k] for k in ('owner','W','tick','rng','bank')) and all(t[k]==anchor[k]for k in ('owner','W','tick','rng'))and t['bank_sha']==anchor['bank']['native_bank_digest']and t['sidecar']==anchor['bank']['sidecar'],'exact current acquired A restore all three branches')
  req(e['tick']==anchor['tick']+480 and e['bank']['gate_rows'][:8]==anchor['bank']['gate_rows'],'A source rows protected by exact namespace and actual B clock')
  wrows=[r for r in rows if r['stage']=='writer'];waves=[r for r in rows if r['stage']=='training'];rel=[r for r in rows if r['stage']=='relation_write'];ca=[r for r in rows if r['stage']=='ca3_write'];tr=[r for r in rows if r['stage']=='relation_trace'];pairs=[r for r in rows if r['stage']=='native_pair_credit']
  req(len(wrows)==96 and len(waves)==3 and len(rel)==len(ca)==len(tr)==len(pairs)==48,'actual fixed B writer and CA3 source receipts')
  dtotal=dict(total=0.,ONSET=0.,STOP=0.,scored=0,ticks=0)
  for wave,d in zip(waves,e['doses']):
   schedule=bv.schedule(list(B.values()),wave['wave']-3);z=[r['receipt']for r in wrows if r['wave']==wave['wave']]
   req(wave['lessons']==[r['key']for r in schedule] and len(z)==wave['expected_positions']==32 and wave['physical_ticks']==160 and sum(x['scored']for x in z)==wave['scored'],'sealed actual B wave source and physical dose')
   for i,x in enumerate(z):
    case=schedule[i//2];req(x['lesson_id']==f"wave{wave['wave']}-{i//2}-{case['key']}"and x['position']==i%2 and x['target']==[case['response_ids'][0],50256][i%2],'actual B teacher target and position')
   m=dict(ONSET=sum(x['w_applied']for x in z if x['position']==0),STOP=sum(x['w_applied']for x in z if x['position']==1),scored=wave['scored'],ticks=wave['physical_ticks']);m['total']=m['ONSET']+m['STOP']
   m.update(mesh_vector=sum(x['actual_applied_norm']for x in z),temporal=sum(x['temporal_applied']for x in z),mesh=sum(x['mesh_applied']for x in z))
   req(all(abs(m[k]-d[k])<1e-8 for k in m),'actual B per-phase native dose')
   for k in dtotal:dtotal[k]+=m[k]
  req(all(abs(e['actual_B_dose'][k]-dtotal[k])<1e-8 for k in dtotal),'exact actual B total dose')
  for x,y,z in zip(rel,ca,tr):
   q=B[y['key']];k=repr(ms.literal(q['prompt'].encode())[0])
   req(q['split']=='train' and x['source']==y['key']==z['source']and x['row']==y['selected']==z['row']>=8 and x['query_sha']==y['q']['sha256']and x['actual_stimulus_ids']==y['stimulus_ids'] and x['source_key']==x['route_key']==k and not x['cross_route_merge'],'actual B CA3 writer isolated from all A rows')
   req(set(y['stimulus_ids'])<=set(q['prompt_ids'])and y['response_content_ids']==q['response_ids'],'actual property-only source input and native teacher')
  panels=[r for r in rows if r['stage']=='panel'];groups={tag:{r['key']:r for r in panels if r['tag']==tag}for tag in ('B_pre','B_post','A_retained')}
  req(set(groups['B_pre'])==set(groups['B_post'])==set(B)and set(groups['A_retained'])==set(postA)and len(panels)==96,'all intended native free reads, no case selection')
  nscore=ntick=0;angle=[]
  for r in panels:
   q=(A if r['tag']=='A_retained'else B)[r['key']];ns,nk=verify_free(r,q);nscore+=ns;ntick+=nk
   state=anchor if r['tag']=='B_pre'else e
   req(r['owner_after']==state['owner']and r['W_after']==state['W']and r['rng_after']==state['rng'],'exact same native read-only owner/W/RNG')
   angle += [source_transport(x,q,branch)for x in r['geometry']if x['stage']=='source_transport']
  for x in rows:
   if x['stage']=='source_transport':angle.append(source_transport(x,B[x['source']],branch))
  req(angle and all(abs(x[0]-.35)<2e-6 and x[1]<2e-6 for x in angle),'actual matched source geometry')
  retained=sum(r['exact']for r in groups['A_retained'].values());bstrict=sum(acquired(groups['B_pre'][k],groups['B_post'][k])for k in B);req(retained==e['A_retained_exact'] and (retained==32 and bstrict==32)==e['joint_A32_B32_strict'],'independent exact actual A retention and strictly acquired B gate')
  out['branches'][branch]=dict(A_retained=retained,B_strict_acquired=bstrict,actual_B_dose=dtotal,joint=retained==32 and bstrict==32,full_score_arrays=nscore,eval_ticks=ntick,transports=len(angle),actual_A_row_tensor_exact=sum(x==y for x,y in zip(e['bank']['row_tensors'][:8],anchor['bank']['row_tensors'])))
 if not partial:
  req(terminal and terminal['status']=='COMPLETE_CONDITIONAL_MIXED_FORK' and not terminal['release_permitted'] and len(out['branches'])==3,'complete actual conditional B fork')
  base=out['branches']['mixed_typed'];match={}
  for k in ('mixed_common','mixed_deranged'):
   a=base['actual_B_dose'];b=out['branches'][k]['actual_B_dose'];rel={p:abs(a[p]-b[p])/max(a[p],b[p])if max(a[p],b[p])>0 else None for p in ('total','ONSET','STOP')}
   ok=a['scored']==b['scored'] and a['ticks']==b['ticks'] and all(x is not None and x<=.05 for x in rel.values())
   req(ok==terminal['actual_B_dose_compatibility'][k]['compatible'],'independent B phase dose compatibility')
   match[k]=dict(compatible=ok,relative_difference=rel)
  qual=all(x['compatible']for x in match.values())and base['joint'] and not any(out['branches'][k]['joint']for k in match)
  req(qual==terminal['qualified_joint_candidate_on_exposed_seed'],'independent joint A32+B32 gate')
  out['actual_dose_compatibility']=match;out['qualified_joint_candidate_on_exposed_seed']=qual
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--v22-raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--partial',action='store_true');a=p.parse_args()
 d=audit(a.raw,a.v22_raw,a.partial);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n')
