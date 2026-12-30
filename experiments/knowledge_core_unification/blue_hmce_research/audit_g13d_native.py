#!/usr/bin/env python3
"""Independent actual per-facet body/occurrence/q/SDR/memory and physical route audit."""
import argparse,base64,collections,hashlib,json
from pathlib import Path
import numpy as np,torch
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import digest
from chronology_typed_filter import registry,choose_clean,MODES
from source_qualified_dedup_v2 import v2_source_receipt
from event_only_admission import qualify_event,inventory,decode64,decode_tensor,ledger_route_join
from run_g13_chronology_native import signature,coverage
from run_g13d_native import SEED,PACKET,cohorts,actual_route
from chronology_transition import paired_physical_audit
from audit_g13c_native import audit_memory,decision_audit
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

def lexical(w,n):
 p_strip=" .,!?;:'()[]{}"+chr(34);ids=[t for t,q in zip(w.ids,w.pieces)if len(q.decode().strip(p_strip))>=n and q.decode().strip(p_strip).lower()not in Flat.CONTENT_STOP];return ids if n==3 else(ids or list(w.ids))

def filter_audit(parent,event,mode,fl,cap):
 full,ws=registry(parent,event);bysha={w.sha:w for w in ws.values()};plans=[r for r in fl if r['stage']=='g13d_filter'];st=[r for r in fl if r['stage']=='g13d_actual_stimulus'];sd=[r for r in fl if r['stage']=='g13d_actual_sdr'];require(plans and st and sd,'actual filter/physical input deliveries available');count=collections.Counter();primary=[r for r in cap if r['stage']=='primary_filter'];cv=[r for r in cap if r['stage']=='stimulus_vector'];cc=[r for r in cap if r['stage']=='ca3_cleanup']
 for r in plans:
  w=bysha[r['source_sha']];require(r['mode']==mode and r['full_source_sha']==full.sha,'actual source filter scope');native=lexical(w,3 if r['point']=='primary_clause'else 4);require(r['native_stock_ids']==native,'independent native lexical stock list')
  if r['point']=='primary_clause':require(any(x['input']==list(w.ids)and x['selected']==native for x in primary),'actual native primary stock evidence')
  base=native if mode=='stock'else lexical(w,4);n=[i for i,t in enumerate(w.ids)if t in set(native)];b=[i for i,t in enumerate(w.ids)if t in set(base)];require(r['common_base_ids']==base and r['native_stock_sites']==n and r['common_base_sites']==b and r['removed_native_sites']==sorted(set(n)-set(b)),'actual common existing native fallback lexical subset');out,receipt=choose_clean(w,base,mode);require(all(r[k]==v for k,v in receipt.items()),'independent exact source protected/sham occurrence positions')
  q=[z for z in st if z['delivered_ids']==out];s=[z for z in sd if z['delivered_ids']==out];require(q and s,'actual delivered q and SDR same planned source ID list');qsha={z['q']['sha256']for z in q};ssha={z['sdr_sha']for z in s};require(all(any(x['ids']==out and x['vector']['sha256']==v for x in cv)for v in qsha),'actual native cap delivered stimulus q exact');require(any(x['q']['sha256']in qsha and x['sdr']['sha256']in ssha for x in cc),'actual cleanup q/SDR join from same delivered source list');count[r['status']]+=1;count['actual_plans']+=1
 return dict(count)

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();by=collections.defaultdict(list);torch.set_num_threads(1)
 with a.raw.open('rb')as f:
  for l in f:h.update(l);r=json.loads(l);by[r['stage']].append(r)
 s=by['start'][0];t=by['terminal'][-1];packet=json.loads(PACKET.read_text());sources={r['source_id']:r for r in packet['rows']};witness,_=cohorts(packet);events=inventory(packet);evmap={r['source']:r for r in events};require(s['seed']==SEED and tuple(s['modes'])==MODES and s['teacher_targets']==0 and s['tick']==0 and t['source_train_ticks']==0 and t['owner']==s['owner']and t['W']==s['W']and t['tick']==s['tick'],'fresh source-only owner exact terminal');require(s['witness_sources']==[r['source_id']for r in witness]and s['event_sources']==events and all(q['raw']==sources[q['key']]['raw']and q['raw_sha']==sources[q['key']]['raw_sha']and q['prompt_ids']==sources[q['key']]['bpe']['ids']and q['strict_v2_source_receipt_sha']==v2_source_receipt(sources[q['key']])['receipt_sha']for q in s['cases']),'frozen actual source packet')
 if t['status']=='ABSTAIN_NOT_PRISTINE_EMPTY':require(s['actual_native_ca3_rows']>0 and not by['event_admission_write'],'proper pristine refusal');a.out.write_text(canonical(dict(raw_sha256=h.hexdigest(),terminal=t['status']))+'\n');return
 require(s['actual_native_ca3_rows']==0,'actual native empty bank');panels=collections.defaultdict(dict);scopes=collections.defaultdict(dict);evalticks=0;scores=0;summary={}
 for r in by['panel']:
  k=r['key'];arm=r['arm'];require(k in sources and k not in panels[arm] and r['expected']is None and r['exact']is None and r['W_after']==s['W']and r['sidecar_after']==s['sidecar'],'actual read-only no-knowledge assertion');require(signature(r)==r['parity_sha'],'actual source signature');phys=[x for x in r['events']if x['stage']=='physical'];require([x['tick']for x in phys]==list(range(1,r['actual']['physical_ticks']+1)),'actual native physical ticks');evalticks+=len(phys)
  for x in r['ranks']:
   b=base64.b64decode(x['score_f32_b64'],validate=True);require(sha(b)==x['score_f32_sha256']and x['full_vocabulary_count']==50257 and np.frombuffer(b,dtype='<f4').size==50257,'actual full score');scores+=1
  panels[arm][k]=r;scopes[arm][k]=r['chronology']
 obs_by={};filter_counts={};ledger_by={};writes_total=0;obs_total=0;bare_obs={}
 def observation(r):
  source=evmap[r['source']];v=r['receipt'];o=qualify_event(source,v['actual_ids'],v['actual_canonical'],v['actual_events'],v['start_tick'],v['end_tick'],v['owner_before'],v['owner_after'],v['W_before'],v['W_after']);require(o is not None and o.receipt_sha==r['receipt_sha']and o.protected_receipt==r['protected']and v['owner_before']==s['owner']and v['W_before']==s['W'],'independent exact actual source-only physical observation');return o
 for r in by['bare_event_observation']:bare_obs[r['source']]=observation(r)
 for mode in MODES:
  obs={};cnt=collections.Counter()
  for r in by['event_observation']:
   if r['mode']!=mode:continue
   o=observation(r);source=evmap[r['source']];cnt.update(filter_audit(sources[source['parent_source']],source,mode,r['filter'],r['receipt']['actual_events']));obs[r['source']]=o
   if mode=='stock'and r['source']in bare_obs:
    b=bare_obs[r['source']];clean=lambda q:[{k:v for k,v in x.items()if k!='caller'}for x in q];require(torch.equal(o.actual_q,b.actual_q)and o.actual_retained==b.actual_retained and clean(o.actual_receipt['actual_events'])==clean(b.actual_receipt['actual_events']),'actual true native bare observation parity')
  obs_by[mode]=obs;obs_total+=len(obs);stat=dict(qualified_observations=len(obs),full_typed_observations=sum(x.protected_receipt['overall']for x in obs.values()),ref_complete=sum(all(x.protected_receipt['fields'][k]['complete']for k in ('sender.ref','recipient.ref'))for x in obs.values()),mass_complete=sum(all(x.protected_receipt['fields'][k]['complete']for k in ('sender.mass','recipient.mass'))for x in obs.values()),source_physical_ticks=sum(x.actual_receipt['end_tick']-x.actual_receipt['start_tick']for x in obs.values()),required=12);gate=next(r for r in by['event_observation_gate']if r['mode']==mode);require(all(gate[k]==v for k,v in stat.items()),'actual source evidence gate');filter_counts[mode]={'observation_plans':dict(cnt)};res=next(r for r in by['mode_restored']if r['mode']==mode);require(res['owner']==s['owner']and res['W']==s['W']and res['tick']==s['tick']and res['sidecar']==s['sidecar'],'actual exact pristine restore each mode')
  if len(obs)!=12:require(not any(r['mode']==mode for r in by['event_admission_write']),'proper source gate refusal');summary[mode]=dict(status='ABSTAIN_EVENT_SOURCE_EVIDENCE',**stat);continue
  mt=next(r for r in by['memory_admission_terminal']if r['mode']==mode);wr=[r for r in by['event_admission_write']if r['mode']==mode];ledger=audit_memory(s,mt,wr,obs);ledger_by[mode]=ledger;writes_total+=len(wr);mem=dict(actual_rows=mt['actual_rows'],ambiguous_rows=sum(len(v)>1 for v in ledger.rows.values()),writes=len(wr));
  def audit_read(arm,dedup,bare=False):
   pp=panels[arm];sc=scopes[arm];require(set(pp)=={r['source_id']for r in (witness[:2]if bare else witness)},'same fixed literal source read cohort');routes=[];count=collections.Counter();typed=collections.Counter()
   for k,r in pp.items():
    require(r['owner_after']==mt['owner']and r['ledger_after']==ledger.sha()and r['filter_mode']==mode and r['dedup_mode']==dedup,'actual memory arm owner exact');
    if bare:require(not r['filter']and not r['chronology']and r['ledger_route']is None and not r['qualified_route'],'true native bare scope unchanged');continue
    count.update(filter_audit(sources[k],None,mode,r['filter'],r['events']));z=[x for x in sc[k]if x['stage']=='g13c_v2_source_span'];require(len(z)==1 and z[0]['receipt']==v2_source_receipt(sources[k]),'actual independent strict literal source spans');j=ledger_route_join(sources[k],sc[k],r,ledger);require(j==r['ledger_route'],'independent actual route/attrition');decision_audit(sources[k],sc[k],ledger,dedup);o,rec=actual_route(sources[k],sc[k],r,mt['owner'],s['W']);require(rec==r['repeat_exact_bpe']and bool(o is not None and j['qualified'])==r['qualified_route'],'preregistered repeated exact BPE route proof');
    if o and j['qualified']:routes.append(o)
    for c in sc[k]:
     if c['stage']!='chronology_clause_cleanup'or c['ordinal']>=2:continue
     fields=c['protected']['fields'];typed['clauses']+=1;typed['both_refs']+=all(fields[x]['complete']for x in ('sender.ref','recipient.ref'));typed['both_masses']+=all(fields[x]['complete']for x in ('sender.mass','recipient.mass'));typed['full_typed']+=c['protected']['overall']
   pairs=paired_physical_audit(packet['certificate'],routes,pp,sc);ss=dict(actual_panels=len(pp),qualified_routes=len(routes),fully_typed_routes=sum(bool((r['ledger_route']or{}).get('typed_source_evidence'))and r['qualified_route']for r in pp.values()),coverage=coverage(pairs),pairs=pairs);reported=next(x for x in by['mode_read_terminal']if x['arm']==arm);require(all(reported[k]==v for k,v in ss.items()),'independent exact actual chronology route report');filter_counts[mode][arm]=dict(plans=dict(count),typed_cleanup=dict(typed));return ss
  if mode=='stock':
   audit_read('true_native_stock_bare','stock',True);summary['true_native_stock_read']=audit_read('true_native_stock_read','stock');require(len(bare_obs)==2 and all(panels['true_native_stock_read'][k]['parity_sha']==v['parity_sha']for k,v in panels['true_native_stock_bare'].items()),'true native bare read parity');
  summary[mode]=dict(status='COMPLETE',**stat,**mem,**audit_read(mode,'source_qualified'))
 require(t['memory_writer_updates']==writes_total and t['actual_event_observations']==obs_total and t['summary']==summary,'exact actual terminal source memory/control summary');matched={}
 for facet in ('ref','mass'):
  a0=obs_by[facet];b0=obs_by[facet+'_sham'];pairs=[]
  for k in sorted(set(a0)&set(b0)):
   x,y=a0[k],b0[k];n=len(x.actual_retained);m=len(y.actual_retained);fields=('sender.'+facet,'recipient.'+facet);pairs.append(dict(source=k,source_id_count=n,sham_id_count=m,same_count=n==m,typed_complete=all(x.protected_receipt['fields'][z]['complete']for z in fields),sham_complete=all(y.protected_receipt['fields'][z]['complete']for z in fields),same_q_norm=abs(float(x.actual_q.norm())-float(y.actual_q.norm()))<2e-6,q_cosine=float(torch.dot(x.actual_q,y.actual_q))))
  matched[facet]=dict(pairs=pairs,matched_count=sum(r['same_count']and r['same_q_norm']for r in pairs),qualified_source_only_gain=sum(r['same_count']and r['same_q_norm']and r['typed_complete']and not r['sham_complete']for r in pairs))
 out=dict(raw_sha256=h.hexdigest(),terminal=t['status'],native_language_training_ticks=0,native_eval_ticks=evalticks,full_score_arrays=scores,memory_writer_updates=writes_total,actual_event_observations=obs_total,summary=summary,actual_filter_counts=filter_counts,clean_observation_pairing=matched,scope='matched clean ref-only and mass-only source occurrence preservation vs same source budget; full descriptive not matched; actual memory/physical route not language acquisition');a.out.write_text(canonical(out)+'\n');print(canonical(dict(raw_sha256=h.hexdigest(),native_eval_ticks=evalticks,full_score_arrays=scores,observation_pairing={k:{i:j for i,j in v.items()if i!='pairs'}for k,v in matched.items()},modes={k:{i:j for i,j in v.items()if i!='pairs'}for k,v in summary.items()})))
if __name__=='__main__':main()
