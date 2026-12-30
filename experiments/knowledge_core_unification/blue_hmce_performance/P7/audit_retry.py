#!/usr/bin/env python3
"""G6 v3 independent after-inventory owner requalification and exact retry comparison."""
import argparse,collections,gzip,hashlib,json
from pathlib import Path
from audit_badge import (ROOT,ARMS,TRANSPORT,req,sha,BPE,prefix_read,direct_inventory,Training,direct_criteria,relation_inventory,arm_name,source_event,free_panel,same_owner_panel,simple_summary,summarize,direct_detail)
V3=ROOT/'blue_hmce_badge_transfer/run_badge_transfer_v3.py'
req(sha(V3.read_bytes())=='816d9f736119e70d31dbe2accc1c54a75aed200215729851378db3a166c3bc75','exact prospectively pinned G6 v3 retry harness')

def verify_preflight(r,last):
 req(r['owner_before']==last['owner']and r['W']==last['W']and r['tick']==last['tick'],'v3 preflight exact prior owner, invariant W/clock');fields=r['changed_runtime_fields'];req(len({x['field']for x in fields})==len(fields)and all(x['before']!=x['after']for x in fields),'actual changed top-level runtime field hash inventory');req(bool(fields)==(r['owner_before']!=r['owner_after']),'actual owner hash change attestation')
 return dict(r)

def verify_recheck_payload(old,new):
 req(all(new[k]==old[k]for k in ('actual','ranks','receipts','events','exact')),'v3 exact direct output/ranks/receipts/events/read/score physical parity after source preflight')
 return True

def load_v3(path,bpe,limit=None):
 start=None;direct=None;direct_train=None;baseline={};blocks=collections.defaultdict(dict);gates=[];known={};acquired=None;zero_inv=None;zero_rows=collections.defaultdict(dict);zero_complete=[];zero_terminals={};rel_inv=None;stage_arms={};stage_complete=[];current=None;active=None;pending=None;terminal=None;counts=collections.Counter();prefix=None;preflight=None;recheck={};recheck_verified=None;raw_blocks=collections.defaultdict(dict);original_known=None
 for r,info in prefix_read(path,limit):
  if r is None:prefix=info;break
  st=r['stage'];counts[st]+=1
  if st=='start':req(start is None,'single actual G6 start');start=r;direct=direct_inventory(r,bpe);direct_train=Training(direct['meta'],direct['train']);continue
  req(start is not None,'source before any actual receipt')
  if st=='direct_gate':
   b=len(gates)+1;rr=blocks[b];req(r['block']==b and r['lessons']==96*b and r['tick']==960*b and b<=3 and len(baseline)==len(rr)==16 and len(direct_train.waves)==len(direct_train.summaries)==3*b,'actual fixed direct acquisition stop/check schedule')
   req(not gates or len(known)<4,'no training beyond qualified direct early stop')
   known,detail=direct_criteria(direct,baseline,rr);req(r['qualified_refs']==sorted(known)and r['detail']==detail,'actual independent qualified prior map receipt from two held direct')
   for z in rr.values():same_owner_panel(z,r['owner'],r['W'],r['tick'])
   gates.append(dict(block=b,lessons=r['lessons'],tick=r['tick'],qualified_refs=sorted(known),detail=detail,owner=r['owner'],W=r['W']));continue
  if st=='relation_bpe_preflight':
   req(preflight is None and acquired is None and gates and (len(known)>=4 or gates[-1]['block']==3),'v3 actual preflight after fixed direct stop');last=gates[-1]
   preflight=verify_preflight(r,last);original_known=known.copy();continue
  if st=='direct_gate_reverified_after_preflight':
   req(preflight is not None and recheck_verified is None and len(recheck)==16 and r['actual_direct_parity']==16 and r['owner']==preflight['owner_after']and r['W']==preflight['W']and r['tick']==preflight['tick'],'v3 same new actual owner held direct recheck complete')
   verified_known,detail=direct_criteria(direct,baseline,recheck);req({k:v[0]for k,v in verified_known.items()}=={k:v[0]for k,v in original_known.items()}and r['qualified_refs']==sorted(verified_known)and r['detail']==detail,'v3 actual independently requalified same values, new actual component receipts')
   known=verified_known;recheck_verified=dict(stage=r['stage'],qualified_refs=r['qualified_refs'],detail=detail,owner=r['owner'],W=r['W'],tick=r['tick'],actual_direct_parity=16);continue
  if st=='zero_relation_inventory':
   req(acquired is None and recheck_verified is not None,'v3 zero only after exact direct post-inventory parity gate');last=recheck_verified;req(r['owner']==last['owner']and r['W']==last['W']and r['tick']==last['tick']and r['qualified_refs']==sorted(known),'v3 exact newly frozen acquired owner/verified direct map witness')
   acquired=dict(owner=r['owner'],W=r['W'],tick=r['tick'],wave=len(direct_train.waves));zero_inv=relation_inventory(r,known,bpe,False);req(r['qualified_held']==sum(zero_inv['meta'][k]['qualified_prior']for k in zero_inv['held']),'actual qualified held relation denominator');continue
  if st=='relation_train_inventory':
   req(start['mode_stage3']and bool(known)and zero_complete==list(ARMS)and rel_inv is None and r['qualified_prior_refs']==sorted(known),'optional relation training only after qualified prior + all zero arms');rel_inv=relation_inventory(r,known,bpe,True);continue
  if st in ('hmce_begin','hmce_selected'):
   phase=r['phase'];name=arm_name(r,phase)
   if phase=='zero_relation':req(zero_inv is not None and rel_inv is None and name==ARMS[len(zero_complete)]and not (st=='hmce_begin'and r['train']),'actual zero-transfer relation read only');inv=zero_inv
   else:
    req(phase=='relation_train'and rel_inv is not None and name==ARMS[len(stage_complete)],'actual stage3 ordered arm');inv=rel_inv
    if current is None:
     req(st=='hmce_begin'and r['train'],'actual stage3 begins native relation lesson');current=dict(name=name,training=Training(rel_inv['meta'],rel_inv['train'],mode='relation',base_tick=acquired['tick'],wave_start=acquired['wave'],prior_rows=direct_train.rows),post={},ret={},terminal=None,restored=None)
    req(current['name']==name,'one actual stage3 arm')
   active,pending=source_event(active,pending,r,inv['meta'],inv['directions']);continue
  if st=='panel':
   tag=r['tag'];key=r['key']
   if tag=='direct-after-relation-BPE-preflight':
    req(preflight is not None and recheck_verified is None and acquired is None and pending is None and key==direct['held'][len(recheck)],'v3 actual direct after preflight held read order');z=free_panel(r,direct['meta'][key],bpe);same_owner_panel(z,preflight['owner_after'],preflight['W'],preflight['tick']);old=raw_blocks[gates[-1]['block']][key];verify_recheck_payload(old,r);recheck[key]=z
   elif tag.startswith('direct-')and tag!='direct-retention':
    req(acquired is None and pending is None and key in direct['held'],'direct entity held only, no relation scope');z=free_panel(r,direct['meta'][key],bpe)
    if tag=='direct-pristine':
     req(not direct_train.waves and key==direct['held'][len(baseline)],'actual pristine held source order');same_owner_panel(z,start['owner'],start['W'],0);baseline[key]=z
    else:
     b=int(tag.rsplit('-',1)[1]);rr=blocks[b];req(b==len(gates)+1 and len(direct_train.waves)==3*b and key==direct['held'][len(rr)],'actual direct post-block held source order')
     if rr:same_owner_panel(z,next(iter(rr.values()))['owner_after'],next(iter(rr.values()))['W_after'],960*b)
     else:req(z['clock_before']==960*b,'actual direct acquired block clock')
     rr[key]=z;raw_blocks[b][key]=r
   elif tag=='zero-relation':
    name=arm_name(r,'zero_relation');req(zero_inv is not None and name==ARMS[len(zero_complete)]and pending is not None and pending['begin']['source']==key and key==zero_inv['held'][len(zero_rows[name])],'actual zero held source order')
    z=free_panel(r,zero_inv['meta'][key],bpe,pending,zero_inv['directions'][key],TRANSPORT[name]);pending=None;same_owner_panel(z,acquired['owner'],acquired['W'],acquired['tick']);req(r['sidecar_after']=='NO_GATE_NATIVE_STOCK_BANK','zero native stock bank no role address authority');zero_rows[name][key]=z
   elif tag=='relation-post':
    name=arm_name(r,'relation_train')
    req(current is not None and name==current['name']and len(current['training'].waves)==len(current['training'].summaries)==2 and pending is not None and pending['begin']['source']==key and key==rel_inv['held'][len(current['post'])],'actual stage3 full relation train then held source')
    z=free_panel(r,rel_inv['meta'][key],bpe,pending,rel_inv['directions'][key],TRANSPORT[name]);pending=None;req(r['sidecar_after']=='NO_GATE_NATIVE_STOCK_BANK','native stock address bank during stage3')
    if current['post']:same_owner_panel(z,next(iter(current['post'].values()))['owner_after'],next(iter(current['post'].values()))['W_after'],acquired['tick']+960)
    else:req(z['clock_before']==acquired['tick']+960,'actual stage3 trained clock')
    current['post'][key]=z
   elif tag=='direct-retention':
    name=arm_name(r,'relation_train');req(current is not None and name==current['name']and len(current['post'])==32 and pending is None and key==direct['held'][len(current['ret'])],'actual stage3 direct retention held order');z=free_panel(r,direct['meta'][key],bpe);post=next(iter(current['post'].values()));same_owner_panel(z,post['owner_after'],post['W_after'],acquired['tick']+960);current['ret'][key]=z
   else:raise RuntimeError('unexpected actual native panel '+tag)
   continue
  if st=='arm_terminal':
   if r['phase']=='zero_relation':
    name=r['arm'];rs=zero_rows[name];req(name==ARMS[len(zero_complete)]and len(rs)==32 and pending is None and r['owner']==acquired['owner']and r['W']==acquired['W']and r['tick']==acquired['tick']and r['summary']==simple_summary(rs)and r['qualified_prior']==sum(x['qualified_prior']for x in rs.values()),'actual zero transfer exact acquired owner restored and summary');zero_complete.append(name);zero_terminals[name]=dict(owner=r['owner'],W=r['W'],tick=r['tick'],qualified_prior=r['qualified_prior'])
   else:
    name=arm_name(r,'relation_train');req(current is not None and name==current['name']and len(current['post'])==32 and len(current['ret'])==16 and r['summary']==simple_summary(current['post'])and current['terminal']is None,'actual stage3 complete relation/retention panels');retknown,detail=direct_criteria(direct,baseline,current['ret']);retained=sorted(set(known)&set(retknown));req(r['retained_prior_refs']==retained and r['prior_ref_detail']==detail,'actual specific prior direct component retention receipt')
    post=next(iter(current['post'].values()));req(r['owner']==post['owner_after']and r['clock']==acquired['tick']+960,'actual stage3 terminal learned owner/clock');current['terminal']=dict(owner=r['owner'],W_post=post['W_after'],clock=r['clock'],retained_prior_refs=retained,all_qualified_after=sorted(retknown),newly_qualified_after=sorted(set(retknown)-set(known)),prior_ref_detail=detail)
   continue
  if st=='arm_restored':
   name=arm_name(r,'relation_train');req(current is not None and name==current['name']and current['terminal']is not None and r['owner']==acquired['owner']and r['W']==acquired['W']and r['tick']==acquired['tick'],'actual same acquired direct state restored after relational training');current['restored']=dict(owner=r['owner'],W=r['W'],tick=r['tick']);stage_arms[name]=current;stage_complete.append(name);current=None;continue
  if st=='terminal':
   req(acquired is not None and zero_complete==list(ARMS)and (not known or stage_complete==list(ARMS))and current is None and active is None and pending is None and r['status']=='COMPLETE'and r['owner']==acquired['owner']and r['qualified_old_refs']==sorted(known)and r['stage3_executed']==bool(known),'actual G6 terminal same acquired owner, conditional stage3');terminal=dict(status=r['status'],owner=r['owner'],qualified_old_refs=r['qualified_old_refs'],stage3_executed=r['stage3_executed'],wall=r['wall']);continue
  tr=direct_train if acquired is None else current['training']if current else None;req(tr is not None,'native training only direct/actual stage3 arm, never zero transfer')
  if st=='train_query':
   if acquired is None:tr.train_query(r)
   else:req(pending is not None and pending['begin']['source']==r['key'],'actual stage3 train source prepare join');tr.train_query(r,pending,rel_inv['directions'][r['key']],TRANSPORT[current['name']]);pending=None
  elif st=='writer':tr.writer(r)
  elif st=='ca3_write':tr.ca3_write(r)
  elif st=='training':tr.wave_done(r)
  elif st=='wave_source_summary':tr.wave_summary(r)
  elif st=='native_pair_credit':pass
  else:raise RuntimeError('unexpected stage '+st)
 req(start is not None and direct is not None and prefix is not None,'actual G6 raw prefix')
 incomplete=dict(direct_block_partial={str(k):len(v)for k,v in blocks.items()if k>len(gates)},direct_training_partial=direct_train.summary(),zero_partial={k:len(v)for k,v in zero_rows.items()if k not in zero_complete},relation_train_partial=None if current is None else dict(name=current['name'],training=current['training'].summary(),post=len(current['post']),retention=len(current['ret'])),pending_source=active is not None or pending is not None)
 return dict(start=start,direct=direct,direct_train=direct_train,baseline=baseline,blocks=blocks,gates=gates,known=known,acquired=acquired,zero_inv=zero_inv,zero_rows={k:zero_rows[k]for k in zero_complete},zero_complete=zero_complete,zero_terminals=zero_terminals,rel_inv=rel_inv,stage_arms=stage_arms,stage_complete=stage_complete,terminal=terminal,prefix=prefix,stage_counts=dict(counts),incomplete=incomplete,preflight=preflight,recheck=recheck,recheck_verified=recheck_verified,original_known=original_known)


def compare_direct_prefix(original,retry,original_limit,limit=None):
 """Every exact direct raw record (including scores/receipts) compared byte-for-byte."""
 req(original.stat().st_size>=original_limit,'exact original direct prefix available');limit=retry.stat().st_size if limit is None else limit
 old_n=new_n=0;n=0;counts=collections.Counter();same_json=collections.Counter();same_bytes=collections.Counter();mismatch=[];panel_payload=collections.Counter();gate_payload=collections.Counter();new_after=None;old_match=hashlib.sha256();new_match=hashlib.sha256();old_full=hashlib.sha256();old_lines=0
 # Verify exact original complete direct gate prefix and record count independently.
 with original.open('rb') as f:
  used=0
  while used<original_limit:
   line=f.readline(original_limit-used);req(line.endswith(b'\n'),'original direct prefix complete newline');used+=len(line);old_full.update(line);old_lines+=1
 req(old_full.hexdigest()=='914e80f5b3d3c15bbb96b5840976aeec6d264ef0e883c7e43b0117d8210ad08f'and old_lines==1023,'pinned original v2 actual direct gate2 prefix')
 with original.open('rb') as o,retry.open('rb')as q:
  while old_n<original_limit and new_n<limit:
   lx=o.readline(original_limit-old_n);ly=q.readline(limit-new_n)
   if not ly.endswith(b'\n'):break
   x=json.loads(lx);y=json.loads(ly)
   if y['stage']=='relation_bpe_preflight':new_after=y['stage'];break
   old_n+=len(lx);new_n+=len(ly);old_match.update(lx);new_match.update(ly);n+=1;st=x['stage'];counts[st]+=1
   if x==y:same_json[st]+=1
   if st=='panel'and y.get('stage')=='panel':
    panel_payload['n']+=1
    if all(x[k]==y[k]for k in ('actual','ranks','receipts','events','exact','expected','W_after','key','tag')):panel_payload['actual_read_score_output_W_parity']+=1
    if x['owner_after']==y['owner_after']:panel_payload['owner_equal']+=1
   if st=='direct_gate'and y.get('stage')=='direct_gate':
    gate_payload['n']+=1
    def outcome(r):return dict(block=r['block'],lessons=r['lessons'],tick=r['tick'],qualified_refs=r['qualified_refs'],W=r['W'],detail={k:{a:b for a,b in v.items()if a!='qualified_component_receipt'}for k,v in r['detail'].items()})
    if outcome(x)==outcome(y):gate_payload['outcomes_and_W_parity']+=1
    if x['owner']==y['owner']:gate_payload['owner_equal']+=1
   if lx==ly:same_bytes[st]+=1
   else:mismatch.append(dict(line=n,original_stage=st,retry_stage=y['stage'],original_key=x.get('key'),retry_key=y.get('key'),original_wave=x.get('wave'),retry_wave=y.get('wave'),differing_fields=sorted(k for k in set(x)|set(y)if x.get(k)!=y.get(k)),canonical_JSON_equal=x==y))
  if old_n==original_limit and new_n<limit and new_after is None:
   ly=q.readline(limit-new_n)
   if ly.endswith(b'\n'):new_after=json.loads(ly)['stage']
 return dict(scope='cross-run actual v2 vs v3 direct prefix raw records byte exact including source, actual train query/writer/CA3, held full score arrays and physical receipt bytes; preflight subsequent excluded',original=dict(complete_prefix_bytes=original_limit,complete_prefix_sha256=old_full.hexdigest(),complete_lines=old_lines),retry_records_compared=n,exact_records=sum(same_bytes.values()),exact_JSON_records=sum(same_json.values()),mismatch_records=len(mismatch),counts=dict(counts),exact_by_stage=dict(same_bytes),exact_JSON_by_stage=dict(same_json),panel_payload_parity=dict(panel_payload),gate_payload_parity=dict(gate_payload),mismatches=mismatch,retry_first_after_direct=new_after,original_compared_bytes=old_n,retry_compared_bytes=new_n,original_compared_sha256=old_match.hexdigest(),retry_compared_sha256=new_match.hexdigest(),complete_direct_parity=n==old_lines and not mismatch)

def main():
 p=argparse.ArgumentParser();p.add_argument('retry',type=Path);p.add_argument('--original',type=Path,required=True);p.add_argument('--original-direct-prefix-bytes',type=int,default=43651504);p.add_argument('--vocab',type=Path,required=True);p.add_argument('--prefix-bytes',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 # Use one exact snapshot length for both stream validation and cross-run parity.
 limit=a.retry.stat().st_size if a.prefix_bytes is None else a.prefix_bytes
 d=load_v3(a.retry,BPE(a.vocab),limit);r=summarize(d);r['cross_run_direct_parity']=compare_direct_prefix(a.original,a.retry,a.original_direct_prefix_bytes,limit);r['preflight']=d['preflight'];r['reverified_gate']=d['recheck_verified'];r['original_same_run_qualified_map']=d['original_known'];r['reverified_direct']=direct_detail(d['recheck'],d['direct'])if d['recheck_verified']else dict(incomplete_count=len(d['recheck']));r['rows']['reverified_direct']=list(d['recheck'].values())if d['recheck_verified']else []
 raw=json.dumps(r,separators=(',',':'),allow_nan=False).encode()
 if a.out.suffix=='.gz':
  with open(a.out,'wb')as f:
   with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0)as g:g.write(raw)
 else:a.out.write_bytes(raw)
 a.out.with_name('summary.json').write_text(json.dumps({k:v for k,v in r.items()if k!='rows'},indent=2,allow_nan=False)+'\n');print('prefix',r['prefix'],'direct gates',[(g['block'],g['qualified_refs'])for g in r['direct_completed_gates']],'cross-run direct parity',r['cross_run_direct_parity'],'preflight',r['preflight'],'recheck',None if not r['reverified_gate']else r['reverified_gate']['qualified_refs'],'zero complete',r['zero_completed'],'stage3',r['stage3_completed'])
if __name__=='__main__':main()
