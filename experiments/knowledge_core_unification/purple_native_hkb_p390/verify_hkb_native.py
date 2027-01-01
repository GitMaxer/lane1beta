"""Offline verifier of the measured HKB-native receipt, not a runtime admission."""
import argparse,json,math,re
from pathlib import Path
from collections import Counter
from .summarize_hkb_native import summarize,identity
ARMS={'stock','hd256','hd512','flat','frozen','sham'}
PHASE_COUNTS={'initial':42,'acquire':78,'revise':78,'conflict':12}
SCORE_COUNT=50257; EOS=50256
class ReceiptError(ValueError):pass

def require(test,reason):
 if not test:raise ReceiptError(reason)
def issha(x):return isinstance(x,str) and re.fullmatch('[a-f0-9]{64}',x) is not None

def verify(data,*,strict_equal_dose=True):
 require(data.get('global_matrix_exact') is True,'global matrices not verified immutable')
 for k in ('global_matrix_sha','native_state_pin','theta_sha','source_inventory'):require(issha(data.get(k)),f'invalid digest: {k}')
 require(set(data['source_prototypes'])=={'low','high'} and all(issha(x) for x in data['source_prototypes'].values()),'source prototype identity')
 rows=data['results'];require(Counter(r['phase'] for r in rows)==PHASE_COUNTS,'incomplete panel')
 require(sum(r['physical_ticks'] for r in rows)==data['physical_ticks'],'physical tick ledger mismatch')
 states={(m['phase'],m['width']):m for m in data['memory_states']}
 require(set(states)=={(p,w) for p in ('initial','acquire','revise_revoke','conflict') for w in (256,512)},'missing memory generation')
 for (p,w),m in states.items():
  require(issha(m['generation']),'invalid generation')
  require(m['signal_bytes']==sum(page['bytes'] for page in m['pages']),'page bytes ledger')
  addresses={}
  for page in m['pages']:
   require(issha(page['signal_sha']) and len(page['addresses'])==len(page['proofs']),'invalid page envelope')
   for addr,proof in zip(page['addresses'],page['proofs']):
    require(tuple(addr) not in addresses and issha(proof),'ambiguous page address/proof')
    addresses[tuple(addr)]=proof
  m=m.copy();m['address_proofs']=addresses;states[p,w]=m
 for w in (256,512):
  require(len({states[p,w]['generation'] for p in ('initial','acquire','revise_revoke','conflict')})==4,'unmodified M generations')
 changes=data['changes']
 require(Counter((c['width'],c['phase'])for c in changes)==Counter((w,p)for w in (256,512)for p in ('acquire','revise','revoke','conflict')),'incomplete source mutation transaction receipts')
 for c in changes:
  require(c['receipt']['status']=='source_and_memory_current' and c['receipt']['execution_permitted'] is False,'source mutation not current or unsafe')
 panels={}
 score_count=0;authority_count=0;negatives=0
 for r in rows:
  k=identity(r)
  arms=panels.setdefault(k,set());require(r['arm'] not in arms,'duplicate panel arm');arms.add(r['arm'])
  require(issha(r['source']) and isinstance(r['physical_ticks'],int) and r['physical_ticks']>0,'unbound native request/ticks')
  t=r['target'];out=r['actual'];require(all(type(i) is int and 0<=i<SCORE_COUNT for i in out+(t if t is not None else [])),'invalid output/target ID')
  require(r['content_exact']==(t is not None and t==out),'content flag differs from free answer')
  require(r['correct']==(r['content_exact'] and r['eos']),'EOS/content correctness flag')
  for s in r['score_trace']:
   score_count+=1
   require(s['count']==SCORE_COUNT and issha(s['scores_sha']) and type(s['event']) is bool and type(s['winner']) is int and 0<=s['winner']<SCORE_COUNT,'masked/truncated score or invalid native trace')
  if r['eos']:
   require(r['finish']=='learned_eos' and bool(r['score_trace']) and r['score_trace'][-1]['winner']==EOS and r['score_trace'][-1]['event'],'EOS lacks natural score/event')
  for f in r['window_trace']:
   require(issha(f['input_sha']) and type(f['event']) is bool and type(f['physical_frames']) is int and f['physical_frames']>=0,'invalid window trace')
  receipt=r['source_receipt'];applied=[a for a in r['applications'] if a['status']=='applied']
  require(bool(applied)==r['cue_applied'],'cue flag inconsistent')
  if r['arm']=='stock':
   require(receipt is None and not applied,'stock control has intervention')
  else:
   require(receipt is not None and issha(receipt['request_sha']),'missing source request receipt')
   v=receipt['value'];allowed=v is not None
   require(allowed==bool(applied),'authority/cue mismatch')
   if allowed:
    authority_count+=1
    require(r['arm']!='frozen' and t is not None and v in ('low','high') and receipt['status']=='observed' and receipt['identity']=='sensor' and len(set(receipt['groups']))>=2,'unauthorized cue')
    w=512 if r['arm']=='hd512' else 256;phase='revise_revoke' if r['phase']=='revise' else r['phase'];m=states[phase,w]
    require(receipt['generation']==m['generation'] and receipt['epoch']==m['epoch'],'stale memory cue')
    if r['arm']!='flat':
     addr=('palette-lab',r['context'],7,'palette-measurement','agent',r['subject'],'patient')
     require(receipt['geometry']=='recovered' and issha(receipt['proof']) and m['address_proofs'].get(addr)==receipt['proof'],'native cue not bound to current addressed page')
    else:require(receipt['geometry']=='exact_flat_field','invalid exact-flat control')
    for a in applied:
     require(a['value']==v and a['source_request_sha']==receipt['request_sha'] and a['source_proof']==receipt.get('proof'),'cue provenance mismatch')
     n=a['native_input'];require(issha(n['base_sha']) and issha(n['cue_sha']),'unbound native geometry')
     require(all(math.isfinite(n[x])for x in ('input_norm','output_norm','angle_cos','chord')) and n['input_norm']>0 and abs(n['input_norm']-n['output_norm'])<1e-5,'invalid norm-preserving cue')
  if t is None:
   negatives+=1;require(not applied,'negative source authorized cue')
 for (phase,group,_),arms in panels.items():require(arms==({'stock'} if group in ('old','A','B')else ARMS),'missing matched control')
 s=summarize(data);pair=s['paired']
 for n,d in [('exact_hd_flat_trajectory','hd256_hd512_flat'),('stock_frozen_exact','stock_frozen_rows'),('sham_geometry_matches','sham_rows'),('sham_matched_base','sham_rows'),('no_authority_exact_stock','no_authority_pairs')]:require(pair[n]==pair[d],f'failed paired scientific control: {n}')
 if strict_equal_dose:require(pair['sham_equal_response_ticks']==pair['sham_rows'],'failed paired scientific control: sham_equal_response_ticks')
 for phase,ret in s['old_retention'].items():require(ret['retained']==ret['original_correct'] and ret['exact_stock_trace']==ret['n'],'old free response regression')
 return dict(scope='receipt consistency verifier only; no runtime admission',rows=len(rows),scores=score_count,physical_ticks=data['physical_ticks'],authorized_cues=authority_count,negative_rows=negatives,negative_native_outputs=sum(bool(r['actual'])for r in rows if r['target'] is None),controls=pair,matrices_exact=True,all_sham_doses_matched=pair['sham_equal_response_ticks']==pair['sham_rows'],scientific_equal_dose_subset_only=not strict_equal_dose)

def main():
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--allow-unmatched-dose',action='store_true',help='validate receipt but report dose-matched subset only');a=p.parse_args();print(json.dumps(verify(json.loads(a.input.read_text()),strict_equal_dose=not a.allow_unmatched_dose),indent=2,sort_keys=True))
if __name__=='__main__':main()
