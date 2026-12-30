#!/usr/bin/env python3
"""Independent actual G13b staged source observation/memory writer and physical route audit."""
import argparse,base64,collections,hashlib,json
from pathlib import Path
import numpy as np,torch
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import tensor,digest
from chronology_transition import paired_physical_audit
from event_only_admission import qualify_event,inventory,decode64,decode_tensor,EventLedger,ledger_route_join,MEMORY_FIELDS,LANGUAGE_FIELDS
from run_g13b_staged_native import SEED,PACKET,cohort,absence
from run_g13_chronology_native import signature,route_observation,coverage

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();by=collections.defaultdict(list);torch.set_num_threads(1)
 with a.raw.open('rb')as f:
  for l in f:h.update(l);r=json.loads(l);by[r['stage']].append(r)
 s=by['start'][0];t=by['terminal'][-1];packet=json.loads(PACKET.read_text());sources={r['source_id']:r for r in packet['rows']};witness=cohort(packet);events=inventory(packet);evmap={r['source']:r for r in events};require(s['seed']==SEED and s['teacher_targets']==0 and s['tick']==0 and t['source_train_ticks']==0 and t['owner']==s['owner']and t['W']==s['W']and t['tick']==s['tick'],'fresh source-only owner exact terminal');require(s['witness_sources']==[r['source_id']for r in witness]and s['event_sources']==events and all(q['raw']==sources[q['key']]['raw']and q['raw_sha']==sources[q['key']]['raw_sha']and q['prompt_ids']==sources[q['key']]['bpe']['ids']for q in s['cases']),'frozen actual source packet')
 panels=collections.defaultdict(dict);scopes=collections.defaultdict(dict);evalticks=0;scores=0;summary={}
 for r in by['panel']:
  k=r['key'];arm=r['arm'];require(k in sources and k not in panels[arm] and r['expected']is None and r['exact']is None and r['W_after']==s['W']and r['sidecar_after']==s['sidecar'],'actual read-only no-knowledge assertion');require(signature(r)==r['parity_sha'],'actual source signature');phys=[x for x in r['events']if x['stage']=='physical'];require([x['tick']for x in phys]==list(range(1,r['actual']['physical_ticks']+1)),'actual native physical ticks');evalticks+=len(phys)
  for x in r['ranks']:
   b=base64.b64decode(x['score_f32_b64'],validate=True);require(sha(b)==x['score_f32_sha256']and x['full_vocabulary_count']==50257 and np.frombuffer(b,dtype='<f4').size==50257,'actual full score');scores+=1
  panels[arm][k]=r;scopes[arm][k]=r['chronology']
 out=dict(raw_sha256=h.hexdigest(),terminal=t['status'],native_language_training_ticks=0,native_eval_ticks=evalticks,full_score_arrays=scores)
 if t['status']=='ABSTAIN_NOT_PRISTINE_EMPTY':require(s['actual_native_ca3_rows']>0 and not by['event_admission_write'],'proper pristine refusal');a.out.write_text(canonical(out)+'\n');return
 require(len(panels['pristine_bare'])==2 and len(panels['pristine_witness'])==8 and all(panels['pristine_witness'][k]['parity_sha']==v['parity_sha']for k,v in panels['pristine_bare'].items()),'actual pristine stock bare parity');absent={r['source_id']:absence(r,panels['pristine_witness'][r['source_id']],scopes['pristine_witness'][r['source_id']])for r in witness};require(absent==by['pristine_gate'][0]['absence'],'actual no-match source absence exact')
 if t['status']=='ABSTAIN_PRISTINE_NO_POLE_WITNESS':require(not all(absent.values())and not by['event_admission_write'],'proper no-pole gate refusal');a.out.write_text(canonical(out)+'\n');return
 require(all(absent.values())and s['actual_native_ca3_rows']==0,'actual prerequisite absence proved')
 obs={}
 for r in by['event_observation']:
  source=evmap[r['source']];v=r['receipt'];o=qualify_event(source,v['actual_ids'],v['actual_canonical'],v['actual_events'],v['start_tick'],v['end_tick'],v['owner_before'],v['owner_after'],v['W_before'],v['W_after']);require(o is not None and o.receipt_sha==r['receipt_sha']and o.protected_receipt==r['protected']and v['owner_before']==s['owner']and v['W_before']==s['W'],'independent exact actual source-only physical observation');obs[r['source']]=o
 out['actual_event_observations']=len(obs);out['actual_event_observation_ticks']=sum(o.actual_receipt['end_tick']-o.actual_receipt['start_tick']for o in obs.values());out['full_typed_event_observations']=sum(o.protected_receipt['overall']for o in obs.values())
 if t['status']=='ABSTAIN_EVENT_SOURCE_EVIDENCE':require(len(obs)<12 and not by['event_admission_write'],'proper missing actual source evidence refusal');a.out.write_text(canonical(out)+'\n');return
 require(len(obs)==12,'actual12 event physical observations')
 arms=('observed_canonical_admission','observed_reverse_admission');terms={x['arm']:x for x in by['memory_admission_terminal']};rest={x['arm']:x for x in by['arm_restored']};
 for arm in arms:
  A=decode_tensor(s['initial_memory']['w_ca3_attractors']);S=decode_tensor(s['initial_memory']['w_ca3_sdr']);sal=decode_tensor(s['initial_memory']['w_ca3_salience']);usage=decode_tensor(s['initial_memory']['sdr_column_usage']);ledger=EventLedger();writes=[r for r in by['event_admission_write']if r['arm']==arm];seq=list(obs)if arm==arms[0]else list(reversed(list(obs)));require(len(writes)==12,'matched source-only memory writes count')
  for j,r in enumerate(writes,1):
   o=obs[seq[j-1]];q=decode64(r['actual_q']);sd=decode_tensor(r['actual_source_sdr']);require(r['step']==j and r['source']==o.source['source']and r['observation_sha']==o.receipt_sha and torch.equal(q,o.actual_q)and r['stimulus_ids']==list(o.actual_retained)and r['response_content_ids']==[]and r['f_mod']==1.0 and r['language_unchanged']==s['initial_language'],'actual exact source-only writer inputs/no trace or language W')
   # Independent native writer rule from exact before image and observed source SDR.
   expect=torch.zeros(2048,dtype=torch.float32)
   for tid in o.actual_retained:
    for i in ((tid*2654435761)%2048,(tid*1597334677+31)%2048,(tid*381271489+97)%2048):expect[i]=1.
   require(torch.equal(sd,expect),'actual source-only writer SDR exact, empty response');before=dict(w_ca3_attractors=digest(A),w_ca3_sdr=digest(S),w_ca3_salience=digest(sal),sdr_column_usage=digest(usage));require(before==r['before']and len(A)==r['n_before'],'actual memory chain before');usage=usage+(sd>0).float()*.25
   n=len(A)
   if n==0:idx=0;A=q[None].clone();S=sd[None].clone();sal=torch.tensor([1.],dtype=torch.float32)
   else:
    mx,mi=torch.max(A@q,dim=0);idx=int(mi)
    if float(mx)>=.985:S[idx]=torch.max(S[idx],sd);sal[idx]=max(float(sal[idx]),1.)
    else:require(n<4096,'bounded actual memory');idx=n;A=torch.cat((A,q[None]),dim=0);S=torch.cat((S,sd[None]),dim=0);sal=torch.cat((sal,torch.tensor([1.],dtype=torch.float32)),dim=0)
   require(r['row']==idx and r['n_after']==len(A)and r['merged']==(n==len(A))and torch.equal(A[idx],decode64(r['actual_pole_after']))and torch.equal(S[idx],decode_tensor(r['actual_sdr_after'])),'actual native writer natural add/merge exact');after=dict(w_ca3_attractors=digest(A),w_ca3_sdr=digest(S),w_ca3_salience=digest(sal),sdr_column_usage=digest(usage));require(after==r['after'],'actual memory chain after');ledger.register(idx,o);require(ledger.sha()==r['ledger_sha']and ledger.authority(idx,o.source['event_key'])==r['authority'],'exact source-only row authority ledger')
  require(terms[arm]['ledger']==ledger.sha()and terms[arm]['actual_rows']==len(A)and terms[arm]['writes']==12 and terms[arm]['language_unchanged']==s['initial_language']and rest[arm]['owner']==s['owner']and rest[arm]['W']==s['W']and rest[arm]['tick']==s['tick'],'actual memory-only arm and exact pristine restore')
  p0=dict(panels[arm]);sc0=dict(scopes[arm]);p0.update(panels.get(arm+'_expanded',{}));sc0.update(scopes.get(arm+'_expanded',{}));route=[]
  for k,panel in p0.items():
   require(panel['owner_after']==terms[arm]['owner']and panel['ledger_after']==ledger.sha(),'same source-memory arm owner/ledger');j=ledger_route_join(sources[k],sc0[k],panel,ledger);require(j==panel['ledger_route'],'actual source ledger route/attrition');o=route_observation(sources[k],sc0[k],panel,terms[arm]['owner'],s['W']);
   if o and j['qualified']:route.append(o)
  rev=panels.get(arm+'_physical_reverse',{});rsc=scopes.get(arm+'_physical_reverse',{});pair=paired_physical_audit(packet['certificate'],route,p0,sc0,rev,rsc);summary[arm]=dict(actual_rows=len(A),ambiguous_rows=sum(len(v)>1 for v in ledger.rows.values()),actual_panels=len(p0),qualified_routes=len(route),coverage=coverage(pair),physical_reverse_panels=len(rev));
  report=next(x for x in by['arm_terminal']if x['arm']==arm);require(report['qualified_routes']==len(route)and report['coverage']==coverage(pair)and report['pairs']==pair,'independent exact actual source route coverage')
 out.update(memory_writer_updates=24,arms=summary,semantic_claim=False);require(t['memory_writer_updates']==24,'actual matched source writer terminal');a.out.write_text(canonical(out)+'\n');print(canonical(out))
if __name__=='__main__':main()
