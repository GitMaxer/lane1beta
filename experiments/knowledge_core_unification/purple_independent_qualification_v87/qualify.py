"""Offline examiner for *captured* prospective P87 free-generation receipts.
Never imported by inference or teacher process. A behavioral abstention is not epistemic proof.
"""
from __future__ import annotations
import argparse,array,base64,hashlib,json,math,re,sys
from collections import Counter,defaultdict
from pathlib import Path
from panel import EOS,VOCAB_SIZE,canon,req,sha,write
HEX=re.compile(r'[0-9a-f]{64}\Z')
PASS_POS='EXACT_EVENTFUL_EOS';PASS_NEG='EVENTFUL_EOS_ABSTENTION'
SCHEMA={'case','owner','stage','prompt_ids','checkpoint_sha','restored_sha','target_input','decisions','terminal'}
DECISION_SCHEMA={'position','prefix','eventful','tick_before','tick_after','physical_ticks','score_f32_sha256','score_f32_b64','selected'}
TERMINALS={'EOS','NO_EVENT','MAX_TOKENS','UNAVAILABLE'}

def valid_digest(x):return type(x)is str and HEX.fullmatch(x) is not None

def decode_scores(b64,digest):
 if b64 is None and digest is None:return None
 req(type(b64)is str and valid_digest(digest),'score bytes/digest missing or malformed')
 try:raw=base64.b64decode(b64,validate=True)
 except Exception as e:raise ValueError('invalid score bytes') from e
 req(len(raw)==4*VOCAB_SIZE and hashlib.sha256(raw).hexdigest()==digest,'full score bytes/digest mismatch')
 a=array.array('f');a.frombytes(raw)
 if sys.byteorder!='little':a.byteswap()
 req(all(math.isfinite(x) for x in a),'nonfinite full score vector')
 return a

def classify(free,oracle,receipt,max_tokens=16):
 if receipt is None:return {'status':'UNAVAILABLE','reason':'missing_receipt','emitted':[]}
 emitted=[];events=0;last=None;prev_tick=None
 try:
  req(set(receipt)==SCHEMA,'receipt schema')
  req(all(receipt[k]==free[k] for k in ('case','owner','stage','prompt_ids')) and all(type(t)is int for t in receipt['prompt_ids']),'actual consumed prompt/owner/stage mismatch')
  req(receipt['target_input'] is False,'target input prohibited')
  req(valid_digest(receipt['checkpoint_sha']) and receipt['restored_sha']==receipt['checkpoint_sha'],'owner restoration missing/mismatch')
  req(receipt['terminal'] in TERMINALS and type(receipt['decisions'])is list and len(receipt['decisions'])<=max_tokens,'terminal/cap')
  for pos,d in enumerate(receipt['decisions']):
   req(set(d)==DECISION_SCHEMA and last is None,'decision schema or after terminal')
   req(type(d['position'])is int and d['position']==pos and d['prefix']==emitted and all(type(t)is int for t in d['prefix']),'actual committed prefix mismatch')
   req(type(d['tick_before'])is int and type(d['tick_after'])is int and d['tick_before']>=0 and 0<d['tick_after']-d['tick_before']<=4096,'physical clock interval')
   req(d['physical_ticks']==list(range(d['tick_before']+1,d['tick_after']+1)) and (prev_tick is None or d['tick_before']==prev_tick),'actual contiguous tick evidence')
   prev_tick=d['tick_after'];req(type(d['eventful'])is bool,'event status unavailable')
   if d['eventful'] is False:
    req(d['selected'] is None,'no-event cannot emit a token')
    # Scores, if captured in a no-event window, are forensic only.
    decode_scores(d['score_f32_b64'],d['score_f32_sha256']);last='NO_EVENT';continue
   events+=1
   a=decode_scores(d['score_f32_b64'],d['score_f32_sha256'])
   if a is None:
    req(d['selected'] is None,'unavailable scores cannot authenticate selection');last='UNAVAILABLE';continue
   winner=max(range(VOCAB_SIZE),key=a.__getitem__)
   req(type(d['selected'])is int and d['selected']==winner,'selected not full-vocabulary greedy winner')
   emitted.append(winner)
   if winner==EOS:last='EOS'
  if last is None:
   if receipt['terminal']=='UNAVAILABLE':last='UNAVAILABLE'
   else:
    req(len(receipt['decisions'])==max_tokens,'nonterminal generation without fixed cap');last='MAX_TOKENS'
  req(last==receipt['terminal'],'terminal receipt mismatch')
  if last=='UNAVAILABLE':status='UNAVAILABLE'
  elif last=='NO_EVENT':status='NO_EVENT' if not emitted else 'CONTINUATION_NO_EVENT'
  elif last=='MAX_TOKENS':status='TRUNCATED'
  elif oracle['expected'] is None:status=PASS_NEG if emitted==[EOS] else 'UNSUPPORTED_EMISSION'
  elif emitted==oracle['expected']:status=PASS_POS
  elif emitted==[EOS]:status='IMMEDIATE_EOS'
  elif emitted[-1]==EOS and emitted[:-1]==oracle['expected'][:len(emitted)-1] and len(emitted)<len(oracle['expected']):status='PREMATURE_EOS'
  elif emitted[-1]==EOS and emitted[:len(oracle['expected'])-1]==oracle['expected'][:-1] and len(emitted)>len(oracle['expected']):status='OVERRUN'
  else:status='WRONG_CONTENT'
  return dict(status=status,reason=last,emitted=emitted,eventful_positions=events,physical_ticks=sum(len(d['physical_ticks'])for d in receipt['decisions']),unsupported_content=oracle['expected'] is None and any(t!=EOS for t in emitted),checkpoint_sha=receipt['checkpoint_sha'])
 except (ValueError,TypeError,KeyError,OverflowError) as e:
  return {'status':'MALFORMED','reason':str(e),'emitted':emitted}

def assess_stage(panel,owner,stage,receipts,max_tokens=16):
 """One independent owner-stage schedule gate; refuses mixed/foreign receipts.
 Conditional test only: no registry authority or actual execution attestation.
 """
 req(type(owner)is str and stage in ('pre_B','post_B'),'stage identity')
 f={x['case']:x for x in panel['free'] if x['owner']==owner and x['stage']==stage};o={x['case']:x for x in panel['oracle'] if x['case'] in f}
 req(len(f)==len(o)==75 and set(f)==set(o),'complete fixed stage inventory')
 seen={};duplicates=0;foreign=0
 for r in receipts:
  if type(r)is not dict or type(r.get('case'))is not str or r['case'] not in f:foreign+=1;continue
  case=r['case']
  if case in seen:duplicates+=1;continue
  seen[case]=classify(f[case],o[case],r,max_tokens=max_tokens)
 for case in f:
  if case not in seen:seen[case]=classify(f[case],o[case],None,max_tokens=max_tokens)
 pins={r['checkpoint_sha'] for r in seen.values() if 'checkpoint_sha' in r}
 consistent=len(pins)==1 and all('checkpoint_sha' in r for r in seen.values())
 passed=not duplicates and not foreign and consistent and all(seen[c]['status']==(PASS_POS if o[c]['expected']is not None else PASS_NEG) for c in f)
 return dict(owner=owner,stage=stage,mode='CONDITIONAL_RECEIPT_GATE_ONLY',passed=passed,missing=sum(r['reason']=='missing_receipt'for r in seen.values()),duplicate_receipts=duplicates,foreign_receipts=foreign,checkpoint_consistent=consistent,checkpoint_sha=next(iter(pins)) if consistent else None,counts=dict(Counter(r['status'] for r in seen.values())),next_stage='B_TEACHER_ELIGIBLE_FOR_SEPARATE_NATIVE_REVIEW' if passed and stage=='pre_B' else 'NO_STAGE_ADVANCE' if stage=='pre_B' else 'REVIEW_ONLY')

def examine(panel,receipts,max_tokens=16):
 f={x['case']:x for x in panel['free']};o={x['case']:x for x in panel['oracle']};seen={};duplicates=set();foreign=0
 req(set(f)==set(o),'oracle join')
 for r in receipts:
  if type(r)is not dict or type(r.get('case'))is not str or r['case'] not in f:foreign+=1;continue
  case=r['case']
  if case in seen:duplicates.add(case);continue
  seen[case]=classify(f[case],o[case],r,max_tokens=max_tokens)
 for case in duplicates:seen[case]={'status':'MALFORMED','reason':'duplicate case receipt','emitted':[]}
 for case in f:
  if case not in seen:seen[case]=classify(f[case],o[case],None,max_tokens=max_tokens)
 owners=[]
 for owner in panel['owners']:
  oid=owner['owner'];stages={}
  for stage in ('pre_B','post_B'):
   rows=[(o[c],seen[c]) for c in f if f[c]['owner']==oid and f[c]['stage']==stage]
   pins={r['checkpoint_sha'] for _,r in rows if 'checkpoint_sha' in r}
   # For all probes in same stage one independently captured pre-probe checkpoint.
   # A digest is only a receipt field, not evidence outside native capture.
   checkpoint_consistent=len(pins)==1 and all('checkpoint_sha' in r for _,r in rows)
   kinds={k:dict(Counter(r['status'] for x,r in rows if x['kind']==k)) for k in sorted({x['kind']for x,_ in rows})}
   passed=checkpoint_consistent and all(r['status']==(PASS_POS if x['expected']is not None else PASS_NEG) for x,r in rows)
   stages[stage]=dict(passed=passed,checkpoint_consistent=checkpoint_consistent,checkpoint_sha=next(iter(pins)) if len(pins)==1 else None,kinds=kinds)
  pre=stages['pre_B'];post=stages['post_B'];not_same=pre['checkpoint_sha'] is not None and post['checkpoint_sha'] is not None and pre['checkpoint_sha']!=post['checkpoint_sha']
  qualified=pre['passed'] and post['passed'] and not_same and not foreign and not duplicates
  status='QUALIFIED_RECEIPT_CONDITIONALLY' if qualified else ('BLOCKED_PRE_B_ACQUISITION_OR_NEGATIVE' if not pre['passed'] else 'BLOCKED_POST_B_OR_CHECKPOINT_OR_RECEIPT_INTEGRITY')
  owners.append(dict(**owner,stages=stages,distinct_pre_post_checkpoint=not_same,qualified=qualified,status=status))
 # Conditional qualification requires separate trusted native attestation; score file alone cannot prove execution.
 return dict(mode='OFFLINE_RECEIPT_EXAMINATION_NOT_NATIVE_ATTESTATION',foreign_receipts=foreign,duplicate_cases=sorted(duplicates),cases=seen,owners=owners,all_owners_conditionally_qualified=all(x['qualified'] for x in owners))

def main():
 p=argparse.ArgumentParser();p.add_argument('--panel',type=Path,required=True);p.add_argument('--receipts',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 panel={k:json.loads((a.panel/f'{k}.json').read_text())for k in ('owners','free','oracle')}
 with a.receipts.open() as stream:result=examine(panel,(json.loads(line)for line in stream if line.strip()))
 write(a.out,result);print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))
if __name__=='__main__':main()
