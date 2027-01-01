"""Short actual read-only current wrapper probe; no source mutation by wrapper."""
import json
from pathlib import Path
from bench29 import prof,reachable_numeric
from bench35 import Run
from source36 import build36,WORLDS36
from request38 import Broker
from margin_request40 import MarginBroker
from pair34 import fresh_fit,fresh_pair_cal
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.purple_hkb_compact_issuance_jan01.accounting import heap
WORLDS40={81311:(256,4,'persistent','all'),81313:(512,5,'flat','restricted'),81317:(512,6,'raw','all')};WORLDS36.update(WORLDS40)

def run40(seed,cap,cal):
 (w,o),body_ns=prof(lambda:build36(seed));r,boot_ns=prof(lambda:Run(w,o,cap,cal));b=MarginBroker(Broker(r.view,o));receiver=MarginBroker(Broker(r.view,o));source=w['body'];state=source._state();n=len(source.owner._journal);rows=[]
 for row in w['panel']:
  cue=r.cue(row);p,g,ans,pre,oldwire=r.check(cue);offer=o.offer(row['event']) if p['status']=='current' and g['compatible'] and ans['preferred'] is None else None;item,issue_ns=prof(lambda:b.issue(cue,offer,4,batch=True));d=json.loads(item.wire);ok,verify_ns=prof(lambda:receiver.verify(item.wire,cue,offer,4,batch=True));require(ok,'independent current margin request mismatch');proof,proof_ns=prof(lambda:b.proof(item));ok,verify_proof_ns=prof(lambda:receiver.verify_proof(item.wire,proof,cue,offer,4,batch=True));require(ok,'independent complete actual margin source proof mismatch');q=json.loads(proof);require(d['source_proof_complete'] and d['source_proof_sha']==pre['frame_sha'] and q['source_frame']==json.loads(oldwire) and not d['source_authority'] and not d['execution_permitted'] and not q['source_authority'] and not q['execution_permitted'],'current complete source proof/authority mismatch');inner=json.loads(item.inner.wire)
  if d['status']=='certified_after_only_margin_refusal':require(not d['selected'] and q['margin_certificate']['all_impossible'] and ans['preferred'] is None,'margin refusal selected or contradicted preference')
  else:require(d['status']==inner['status'] and d['selected']==inner['selected'],'wrapper changed ordinary valid request')
  require(source._state()==state and len(source.owner._journal)==n,'read-only wrapper wrote source');ref=reachable_numeric((r.a.body.gate,r.a.m,r.bp.index.records,r.view.entries));require(ref==({'raw':1,'compact':0} if w['mode']=='raw' else {'raw':0,'compact':1}),'duplicate numeric M in margin wrapper');rows.append(dict(i=row['i'],variant=row['variant'],roster=row['roster'],request=d,base_status=inner['status'],proof_sha=d['complete_current_proof_sha'],actual_full_source_sha=pre['frame_sha'],source_proof_B=len(oldwire),proof_B=len(proof),wire_B=len(item.wire),issue_ns=issue_ns,verify_ns=verify_ns,proof_ns=proof_ns,verify_proof_ns=verify_proof_ns,request_heap_B=heap(item),local_roster_heap_B=heap(b._requests),current_source_proof=pre,numeric_refs=ref));
  if row['variant']=='uniform' or row['i']==2:
   Path(f'example-{seed}-{row["i"]}-frame.json').write_bytes(item.wire+b'\n');Path(f'example-{seed}-{row["i"]}-proof.json').write_bytes(proof+b'\n')
  print('row',seed,row['i'],row['variant'],inner['status'],'->',d['status'],'margin',d['margin_status'],'wire',len(item.wire),'proof',len(proof),flush=True)
 out=dict(seed=seed,mode=w['mode'],source_state=state,journal_len=n,body_ns=body_ns,boot_ns=boot_ns,rows=rows,source_unchanged=source._state()==state and len(source.owner._journal)==n);Path(f'world-{seed}.json').write_text(json.dumps(out,indent=1,sort_keys=True));return out

def main():
 cap,_=fresh_fit();cal,_=fresh_pair_cal(cap);require(cap.policy_sha=='b336bd411433be3e14f592159efe072e827ab9e7a96a31fe4c45a4571469ee9c' and cal.policy_sha=='a4318dfa8ad77ca0a9ff9f318a326af123f4546b356bcfa1370896587eb687c7','frozen actual W34 policy changed');Path('frozen-replay.json').write_text(json.dumps(dict(fit=cap.policy_sha,cal=cal.policy_sha),indent=1))
 for seed in WORLDS40:run40(seed,cap,cal)
if __name__=='__main__':main()
