#!/usr/bin/env python3
"""Independent actual memory writer + source-qualified native first-clause selection audit."""
import argparse,base64,collections,hashlib,json
from pathlib import Path
import numpy as np,torch
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import digest
from chronology_transition import paired_physical_audit
from event_only_admission import qualify_event,inventory,decode64,decode_tensor,EventLedger,ledger_route_join
from run_g13b_staged_native import absence
from run_g13_chronology_native import signature,route_observation,coverage
from run_g13c_native import SEED,PACKET,cohorts,MODES

def audit_memory(s,t,writes,obs):
 A=decode_tensor(s['initial_memory']['w_ca3_attractors']);S=decode_tensor(s['initial_memory']['w_ca3_sdr']);sal=decode_tensor(s['initial_memory']['w_ca3_salience']);usage=decode_tensor(s['initial_memory']['sdr_column_usage']);ledger=EventLedger();require(len(writes)==12,'single common source-only writer dose')
 for j,(r,o) in enumerate(zip(writes,obs.values()),1):
  q=decode64(r['actual_q']);sd=decode_tensor(r['actual_source_sdr']);require(r['step']==j and r['source']==o.source['source']and r['observation_sha']==o.receipt_sha and torch.equal(q,o.actual_q)and r['stimulus_ids']==list(o.actual_retained)and r['response_content_ids']==[]and r['f_mod']==1.0 and r['language_unchanged']==s['initial_language'],'actual exact source-only writer inputs/no trace or language W')
  expect=torch.zeros(2048,dtype=torch.float32)
  for tid in o.actual_retained:
   for i in ((tid*2654435761)%2048,(tid*1597334677+31)%2048,(tid*381271489+97)%2048):expect[i]=1.
  require(torch.equal(sd,expect),'actual source-only writer SDR exact, empty response');before=dict(w_ca3_attractors=digest(A),w_ca3_sdr=digest(S),w_ca3_salience=digest(sal),sdr_column_usage=digest(usage));require(before==r['before']and len(A)==r['n_before'],'actual memory chain before');usage=usage+(sd>0).float()*.25;n=len(A)
  if n==0:idx=0;A=q[None].clone();S=sd[None].clone();sal=torch.tensor([1.],dtype=torch.float32)
  else:
   mx,mi=torch.max(A@q,dim=0);idx=int(mi)
   if float(mx)>=.985:S[idx]=torch.max(S[idx],sd);sal[idx]=max(float(sal[idx]),1.)
   else:require(n<4096,'bounded actual memory');idx=n;A=torch.cat((A,q[None]),dim=0);S=torch.cat((S,sd[None]),dim=0);sal=torch.cat((sal,torch.tensor([1.],dtype=torch.float32)),dim=0)
  require(r['row']==idx and r['n_after']==len(A)and r['merged']==(n==len(A))and torch.equal(A[idx],decode64(r['actual_pole_after']))and torch.equal(S[idx],decode_tensor(r['actual_sdr_after'])),'actual native writer natural add/merge exact');after=dict(w_ca3_attractors=digest(A),w_ca3_sdr=digest(S),w_ca3_salience=digest(sal),sdr_column_usage=digest(usage));require(after==r['after'],'actual memory chain after');ledger.register(idx,o);require(ledger.sha()==r['ledger_sha']and ledger.authority(idx,o.source['event_key'])==r['authority'],'exact source-only row authority ledger')
 require(t['ledger']==ledger.sha()and t['actual_rows']==len(A)and t['writes']==12 and t['language_unchanged']==s['initial_language'],'actual single common memory arm');return ledger

def decision_audit(source,sc,ledger,mode):
 rows=[r for r in sc if r['stage']=='g13c_duplicate_decision'];c=[r for r in sc if r['stage']=='chronology_clause_cleanup'];keys=[canonical(x)for x in source['ordered_events']];counts=collections.Counter();
 for r in rows:
  require(r['intervention']==mode and r['ledger_sha']==ledger.sha()and r['stock_duplicate']and r['cosine']>.88,'exact local high-cosine native duplicate comparison');p=[x for x in c if x['selected']['sha256']==r['candidate_sha']and x['ordinal']==r['phase']and x['object_authority']];q=[x for x in c if x['selected']['sha256']==r['prior_sha']and x['ordinal']==r['prior_phase']and x['object_authority']];expected=False
  if len(p)==len(q)==1:
   u,v=p[0],q[0];require(float(torch.dot(decode64(u['selected']),decode64(v['selected'])))==r['cosine'],'actual live object cosine exact')
   if {u['ordinal'],v['ordinal']}=={0,1}and u['row']!=v['row']and u['selected']['sha256']!=v['selected']['sha256']and all(x['protected']['fields']['label']['complete']for x in (u,v))and all(any(x['stage']==k and x['exact']for x in sc)for k in ('chronology_canonical','chronology_full_bpe')):
    k=keys[::-1]if mode=='deranged_authority'else keys;expected=all(ledger.authority(x['row'],k[x['ordinal']])and sum(z=={k[x['ordinal']]}for z in ledger.rows.values())==1 for x in (u,v))
  require(r['source_authority']==expected,'independent exact source authority decision');reject=r['cosine']>.985 if mode=='fixed_threshold'else not expected;require(r['actual_duplicate']==reject,'exact local duplicate policy');counts['rejected' if reject else 'preserved']+=1;counts['authority' if expected else 'not_authority']+=1
 if mode=='stock':require(not rows,'unmodified stock duplicate predicate')
 return dict(counts)

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();by=collections.defaultdict(list);torch.set_num_threads(1)
 with a.raw.open('rb')as f:
  for l in f:h.update(l);r=json.loads(l);by[r['stage']].append(r)
 s=by['start'][0];t=by['terminal'][-1];packet=json.loads(PACKET.read_text());sources={r['source_id']:r for r in packet['rows']};witness,extra=cohorts(packet);events=inventory(packet);evmap={r['source']:r for r in events};require(s['seed']==SEED and s['teacher_targets']==0 and s['tick']==0 and t['source_train_ticks']==0 and t['owner']==s['owner']and t['W']==s['W']and t['tick']==s['tick'],'fresh source-only owner exact terminal');require(s['witness_sources']==[r['source_id']for r in witness]and s['extra_sources']==[r['source_id']for r in extra]and s['event_sources']==events and all(q['raw']==sources[q['key']]['raw']and q['raw_sha']==sources[q['key']]['raw_sha']and q['prompt_ids']==sources[q['key']]['bpe']['ids']for q in s['cases']),'frozen actual source packet')
 panels=collections.defaultdict(dict);scopes=collections.defaultdict(dict);evalticks=0;scores=0;summary={}
 for r in by['panel']:
  k=r['key'];arm=r['arm'];require(k in sources and k not in panels[arm] and r['expected']is None and r['exact']is None and r['W_after']==s['W']and r['sidecar_after']==s['sidecar'],'actual read-only no-knowledge assertion');require(signature(r)==r['parity_sha'],'actual source signature');phys=[x for x in r['events']if x['stage']=='physical'];require([x['tick']for x in phys]==list(range(1,r['actual']['physical_ticks']+1)),'actual native physical ticks');evalticks+=len(phys)
  for x in r['ranks']:
   b=base64.b64decode(x['score_f32_b64'],validate=True);require(sha(b)==x['score_f32_sha256']and x['full_vocabulary_count']==50257 and np.frombuffer(b,dtype='<f4').size==50257,'actual full score');scores+=1
  panels[arm][k]=r;scopes[arm][k]=r['chronology']
 out=dict(raw_sha256=h.hexdigest(),terminal=t['status'],native_language_training_ticks=0,native_eval_ticks=evalticks,full_score_arrays=scores)
 if t['status']=='ABSTAIN_NOT_PRISTINE_EMPTY':require(s['actual_native_ca3_rows']>0 and not by['event_admission_write'],'proper pristine refusal');a.out.write_text(canonical(out)+'\n');return
 require(len(panels['pristine_bare'])==2 and len(panels['pristine_witness'])==12 and all(panels['pristine_witness'][k]['parity_sha']==v['parity_sha']for k,v in panels['pristine_bare'].items()),'actual pristine stock bare parity');absent={r['source_id']:absence(r,panels['pristine_witness'][r['source_id']],scopes['pristine_witness'][r['source_id']])for r in witness};require(absent==by['pristine_gate'][0]['absence'],'actual no-match source absence exact')
 if t['status']=='ABSTAIN_PRISTINE_NO_POLE_WITNESS':require(not all(absent.values())and not by['event_admission_write'],'proper no-pole gate refusal');a.out.write_text(canonical(out)+'\n');return
 require(all(absent.values())and s['actual_native_ca3_rows']==0,'actual prerequisite absence proved')
 obs={}
 for r in by['event_observation']:
  v=r['receipt'];o=qualify_event(evmap[r['source']],v['actual_ids'],v['actual_canonical'],v['actual_events'],v['start_tick'],v['end_tick'],v['owner_before'],v['owner_after'],v['W_before'],v['W_after']);require(o is not None and o.receipt_sha==r['receipt_sha']and o.protected_receipt==r['protected']and v['owner_before']==s['owner']and v['W_before']==s['W'],'independent exact actual source-only physical observation');obs[r['source']]=o
 out['actual_event_observations']=len(obs);out['actual_event_observation_ticks']=sum(o.actual_receipt['end_tick']-o.actual_receipt['start_tick']for o in obs.values());out['full_typed_event_observations']=sum(o.protected_receipt['overall']for o in obs.values())
 if t['status']=='ABSTAIN_EVENT_SOURCE_EVIDENCE':require(len(obs)<12 and not by['event_admission_write'],'proper missing actual source evidence refusal');a.out.write_text(canonical(out)+'\n');return
 require(len(obs)==12,'actual12 event physical observations');mt=by['memory_admission_terminal'][0];ledger=audit_memory(s,mt,by['event_admission_write'],obs);rest=by['pristine_restored'][0];require(rest['owner']==s['owner']and rest['W']==s['W']and rest['tick']==s['tick']and rest['sidecar']==s['sidecar'],'exact pristine restored');decision_counts={}
 expand=by['expansion_gate'][0]['expand'];phases=[('base',witness)]+([('paraphrase_query',extra)]if expand else [])
 combined={k:{}for k in ('source_qualified','order_sham')};combined_scope={k:{}for k in combined};combined_routes=[]
 for tag,rr in phases:
  routes={};decision_counts[tag]={}
  for mode in MODES:
   arm=tag+'_'+mode;pp=panels[arm];sc=scopes[arm];routes[mode]=[];counts=collections.Counter();require(set(pp)=={r['source_id']for r in rr},'exact retained cohort per paired arm')
   for k,r in pp.items():
    require(r['owner_after']==mt['owner']and r['ledger_after']==ledger.sha()and r['mode']==mode,'same common actual owner and source ledger');j=ledger_route_join(sources[k],sc[k],r,ledger);require(j==r['ledger_route'],'independent actual route/attrition');counts.update(decision_audit(sources[k],sc[k],ledger,mode))
    if mode!='order_sham':
     o=route_observation(sources[k],sc[k],r,mt['owner'],s['W']);
     if o and j['qualified']:routes[mode].append(o)
   decision_counts[tag][mode]=dict(counts)
  for m in combined:combined[m].update(panels[tag+'_'+m]);combined_scope[m].update(scopes[tag+'_'+m])
  combined_routes.extend(routes['source_qualified'])
  pp=panels[tag+'_source_qualified'];ss=scopes[tag+'_source_qualified'];rp=panels[tag+'_order_sham'];rs=scopes[tag+'_order_sham'];pairs=paired_physical_audit(packet['certificate'],routes['source_qualified'],pp,ss,rp,rs);summary[tag]=dict(qualified_by_mode={k:len(v)for k,v in routes.items()},counts={k:len(rr)for k in MODES},coverage=coverage(pairs),pairs=pairs);reported=next(x for x in by['phase_terminal']if x['phase']==tag);require(all(reported[k]==v for k,v in summary[tag].items()),'exact paired source route and physical reverse audit');
  if tag=='base':require(expand==(len({r['group']for r in pairs if r['qualified']and r['axis']=='chronology'})>=2),'predeclared expansion criterion')
 if expand:
  cross=paired_physical_audit(packet['certificate'],combined_routes,combined['source_qualified'],combined_scope['source_qualified'],combined['order_sham'],combined_scope['order_sham']);summary['combined']=dict(coverage=coverage(cross),pairs=cross);r=by['combined_phase_terminal'][0];require(all(r[k]==v for k,v in summary['combined'].items()),'independent cross-phase template/query pairs')
 require(t['memory_writer_updates']==12 and t['summary']==summary,'matched common source memory dose and terminal summary');out.update(memory_writer_updates=12,actual_rows=mt['actual_rows'],summary=summary,decision_counts=decision_counts,semantic_claim=False);a.out.write_text(canonical(out)+'\n');print(canonical(dict(out,summary={k:{'qualified_by_mode':v.get('qualified_by_mode'),'coverage':v['coverage']}for k,v in summary.items()})))
if __name__=='__main__':main()
