#!/usr/bin/env python3
"""Independent actual G13h factorial source/motor/physical receipt audit; no owner."""
from __future__ import annotations
import argparse,base64,collections,hashlib,json,math,statistics
from pathlib import Path
import numpy as np,torch
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import tensor
from chronology_motor_factorial import CELLS,assignment,paired_inventory
from source_qualified_dedup_v2 import v2_source_receipt
from source_qualified_dedup import source_keys
from event_only_admission import inventory,qualify_event
from audit_g13c_native import audit_memory,decision_audit
from audit_g13d_native import filter_audit
from audit_g13c_repeated_exact_bpe import repeated_view
from audit_r18_actual_chronology_trajectory import typed_sha
from run_g13_chronology_native import signature,PACKET
from chronology_spiking_acquisition import verify_authority_choice,SOURCE_MEMORY_FIELDS
from ziwago.organism.trainer_handoff import data_sha256
D=Path(__file__).parent
SEED=3669;INPUT_MODE='full_descriptive'
VOCAB_SHA=data_sha256(list(range(50257)))

def decode(x):
 b=base64.b64decode(x['b64'],validate=True);require(sha(b)==x['sha256'],'exact typed native bytes');a=np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape']);require(np.isfinite(a).all(),'finite actual native receipt');return torch.from_numpy(a.copy())
def native_v(x):
 a=decode(x);require(a.dtype==torch.float32 and a.shape==(64,)and float(a.double().norm())>1e-10,'actual native FP32 64D');return a
def singleton(rows,stage,**where):
 a=[x for x in rows if x['stage']==stage and all(x.get(k)==v for k,v in where.items())];require(len(a)==1,'unique actual '+stage);return a[0]
def diag_source_cell(source):
 q=[k for k in CELLS if assignment(source,k)['native_source_order']and assignment(source,k)['native_diagonal']];require(len(q)==1,'unique native natural order + native derived last motor');return q[0]

def global_vocabulary_score(r,rec):
 b=base64.b64decode(r['score_f32_b64'],validate=True);a=np.frombuffer(b,dtype='<f4');require(sha(b)==r['score_f32_sha256'] and len(a)==r['full_vocabulary_count']==rec['vocabulary']==50257 and np.isfinite(a).all()and r['target'] is None and r.get('target_eos_margin') is None and r.get('rank') is None,'actual full 50257 ordered scores, no target fields');require(rec['vocabulary_sha256']==VOCAB_SHA and r['position']==rec['position'] and r['prefix']==rec['prefix'] and type(r['eventful'])is bool and type(rec['eventful'])is bool and r['eventful']==rec['eventful'] and int(np.argmax(a))==rec['argmax'] and(not r['eventful']or r['winner']==rec['argmax']),'actual ordered native vocabulary, position/prefix/event status/argmax');return a

def native_source_panel(r,source,ledger,row_vectors):
 # Independent of the actual motor wrapper and plan; recompute whole physical
 # package from exact observed row bytes and literal source assignment.
 cell=r['cell'];assign=assignment(source,cell);require(r['assignment']==assign and r['source_sha']==source['raw_sha']and r['key']==source['source_id']and r['group']==source['group']and r['split']==source['split']and r['bits']==source['bits']and r['targets_supplied']==0,'exact frozen source/diagnostic factorial assignment');sc=r['chronology'];es=r['events'];side=singleton(sc,'g13c_v2_source_span');require(side['receipt']==v2_source_receipt(source),'independent current literal span/occurrence source witness');view,bpe_rec=repeated_view(source,sc);require(bpe_rec is not None and any(x['stage']=='chronology_canonical'and x['exact']for x in sc),'actual repeated identical full BPE and canonical literal source');decision_audit(source,sc,ledger,assign['dedup_mode']);keys=source_keys(source);expected=[]
 for ky in keys:
  rr=[i for i,z in ledger.rows.items()if z=={ky}];require(len(rr)==1,'unique admitted observed source event row');expected+=rr
 require(expected[0]!=expected[1],'two genuine distinct event identities');cs=[x for x in sc if x['stage']=='chronology_clause_cleanup'and x['ordinal']in (0,1)];require(len(cs)==2 and [x['ordinal']for x in cs]==[0,1] and [x['row']for x in cs]==expected and all(x['object_authority']and x['protected']['overall']for x in cs),'actual two complete typed clause cleanups, not fabricated selection');pol=[x['selected']for x in cs];require(all(pol[i]==row_vectors[expected[i]]for i in range(2)),'exact actual existing observed row vector bytes');v=[native_v(x)for x in pol];require(not torch.equal(*v),'distinct actual native event poles');sel=singleton(sc,'chronology_selected');require(sel['rows']==expected and sel['selected']==pol and sel['qualified_source_evidence']and all(x['overall']for x in sel['protected']),'native exact selected event objects and row');sq=singleton(es,'selected_query');require(sq['indices']==expected and sq['poles']==pol and sq['q']==pol[0],'native selected query actual current canonical event order');ap=[pol[i]for i in assign['physical_order']];pp=singleton(es,'preparation');require(pp['poles']==ap and pp['q']==ap[0],'actual preparation called with correct genuine order and first pole');mot=[torch.nn.functional.normalize(torch.roll(x,shifts=1,dims=-1),p=2,dim=-1)for x in v];mt=[tensor(x)for x in mot];norms=[float(x.double().norm())for x in mot];require(max(abs(n-1.)for n in norms)<=2e-6 and abs(norms[0]-norms[1])<=2e-6 and mt[0]!=mt[1],'actual native normalized distinct motors, represented matched energy');orig=mt[assign['physical_order'][-1]];actual=mt[assign['motor_ordinal']];require((orig==actual)==assign['native_diagonal'],'exact native diagonal vs crossed');planned=ap+[orig];forwarded=ap+[actual];prep=singleton(sc,'chronology_prepared');require(prep['qualified'] and prep['order']==assign['physical_order']and prep['input_sha']==[x['sha256']for x in planned],'native proposed physical prep package exact (not claimed forwarded crossed motor)');prop=[x for x in sc if x['stage']=='chronology_actual_prep_step'];require([x['position']for x in prop]==[0,1,2]and [x['actual_input']for x in prop]==planned,'exact native proposed step witness');phys=[x for x in es if x['stage']=='physical'];ps=[x for x in phys if x['prep']];require(len(ps)==3 and [x['input']for x in ps]==forwarded,'real cap three-step physical inputs; only authorized third input may change');po=r['prep_options'];require(len(po)==1 and po[0]['actual_poles']==ap and po[0]['actual_q']==ap[0]and po[0]['native_derived_motor']==orig,'actual native preparation arguments and original motor before crossing');dec=singleton(sc,'chronology_decoder');native= torch.nn.functional.normalize(torch.stack([torch.nn.functional.normalize(x,p=2,dim=0)for x in v]).sum(dim=0),p=2,dim=0);require(dec['native']==dec['actual']==tensor(native)and dec['modified']is False,'unchanged exact native unordered decoder sum');dc=[x for x in es if x['stage']=='decoder_component'];require(dc and all(x['q']==dec['actual']for x in dc),'actual downstream native component consumed unchanged decoder q')
 if r['bare']:
  require(assign['native_source_order']and assign['native_diagonal']and r['motor']==[],'actual no-intervention native diagonal parity baseline')
 else:
  mr=singleton(r['motor'],'G13H_factorial_receipt');fw=[x for x in r['motor']if x['stage']=='G13H_actual_forwarded_step'];require(mr['assignment']==assign and mr['rows']==expected and mr['current_event_poles']==pol and mr['current_event_motors']==mt and mr['native_proposed_motor']==orig and mr['actual_forwarded_motor']==actual and mr['qualified']and mr['writer']is False and mr['decoder_sum_modified']is False and mr['concepts']==list(po[0]['concepts']or[]),'actual factorial source/derived motor receipt independent');require([x['position']for x in fw]==[0,1,2]and all(x['assignment']==assign for x in fw)and [x['original']for x in fw]==planned and [x['forwarded']for x in fw]==forwarded and mr['original_and_forwarded']==[[x['sha256'],y['sha256']]for x,y in zip(planned,forwarded)],'exact forwarded versus original physical cap and immutable source join');geo=mr['geometry'];require(geo['original_motor_sha']==orig['sha256']and geo['actual_motor_sha']==actual['sha256']and geo['native_diagonal']==assign['native_diagonal']and geo['derived_ordinal']==assign['motor_ordinal']and geo['native_last_ordinal']==assign['physical_order'][-1]and len(geo['motor_norms'])==2 and all(abs(a-b)<=1e-12 for a,b in zip(norms,geo['motor_norms'])) and abs(geo['motor_norm_difference']-abs(norms[0]-norms[1]))<=1e-12,'actual represented motor norm/identity receipt');ov,av=native_v(orig).double(),native_v(actual).double();angle=math.acos(max(-1.,min(1.,float(ov@av/(ov.norm()*av.norm())))));require(abs(geo['original_to_actual_angle']-angle)<=1e-12,'exact represented proposed/forwarded motor angle receipt')
 return dict(qualified=True,source_rows=expected,ordered_poles=[x['sha256']for x in ap],motor=actual['sha256'],native_proposed_motor=orig['sha256'],decoder=dec['actual']['sha256'],concepts=po[0]['concepts'],native_diagonal=assign['native_diagonal'],motor_norm=float(native_v(actual).double().norm()),original_motor_norm=float(native_v(orig).double().norm()),bpe_receipt=bpe_rec)

def qualify_panel(r,source,ledger,row_vectors):
 try:return native_source_panel(r,source,ledger,row_vectors)
 except(RuntimeError,KeyError,ValueError,TypeError,IndexError,AttributeError)as e:return dict(qualified=False,reason=str(e))

def feature_panel(r):
 es=r['events'];phys=[x for x in es if x['stage']=='physical'];a=r['actual'];require(len(phys)==a['physical_ticks']and [x['tick']for x in phys]==list(range(phys[0]['tick'],phys[0]['tick']+len(phys))),'actual contiguous physical tick ledger');ranks=r['ranks'];recs=r['receipts'];require(len(ranks)==len(recs)==a['decision_count']==len(a['raw_decisions']) and len(ranks) in (1,2),'actual complete native decision/receipt count');require(all(x['position']==y['position'] and x['argmax']==y['argmax'] and x['eventful']==y['eventful'] for x,y in zip(recs,a['raw_decisions'])) and a['decision_ids']==[z['selected']for z in a['raw_decisions']if z['selected']is not None] and a['eventless_decisions']==sum(not z['eventful']for z in a['raw_decisions']),'actual raw decision/event/selected token receipts');scores=[global_vocabulary_score(x,y)for x,y in zip(ranks,recs)];rank=ranks[0];event=bool(rank['eventful']);z=[x['read']for x in es if x['stage']=='decoder_component'and x['pos']==0 and x['prefix']==[] and typed_sha(x['read'])==rank['feature_sha256']];rd=z[-1]if event and z else None;require(bool(rd)==event,'actual committed eventful first native read exact typed feature join');require(bool(r['committed_first_read'])==bool(rd) and (rd is None or rd['sha256']==r['committed_first_read']['read_sha']),'actual committed read receipt');ps=[x for x in phys if x['prep']];on=[x for x in phys if not x['prep']and x['position']==0];require([x['tick']for x in on]==recs[0]['physical_frame_ticks'],'actual first physical event window receipts');
 def frames(z):
  out=[]
  for x in z:
   sp=decode(x['spikes']).numpy();mesh=decode(x['mesh']).numpy();fields=('spikes','mesh','router','input','weights','final','winner');[decode(x[k])for k in fields];out.append(dict(tick=x['tick'],active=x['active'],spikes=int(np.count_nonzero(sp)),mesh=int(np.count_nonzero(mesh)),hashes={k:{j:x[k][j]for j in ('dtype','shape','sha256')}for k in fields}))
  return out
 return dict(event=event,read=None if rd is None else decode(rd).numpy(),read_sha=None if rd is None else rd['sha256'],score=scores[0],score_sha=rank['score_f32_sha256'],decisions=a['decision_ids'],ticks=a['physical_ticks'],first_physical=frames(on),prep_physical=frames(ps),all_ranks=len(ranks),eventful_ranks=sum(x['eventful']for x in ranks),immediate_eos=a['immediate_eos'])
def relative(a,b):
 x,y=a.astype(np.float64),b.astype(np.float64);n=max(float(np.linalg.norm(x)),float(np.linalg.norm(y)));return float(np.linalg.norm(x-y)/n) if n>0 else None

def compare(x,y):
 p,q=x['proof'],y['proof'];a,b=x['feature'],y['feature'];good=p['qualified']and q['qualified'];event=a['event']and b['event'];return dict(qualified=good,both_eventful=event,same_rows=p.get('source_rows')==q.get('source_rows')if good else None,same_poles=p.get('ordered_poles')==q.get('ordered_poles')if good else None,reverse_poles=p['ordered_poles']==q['ordered_poles'][::-1]if good else None,same_motor=p.get('motor')==q.get('motor')if good else None,same_decoder=p.get('decoder')==q.get('decoder')if good else None,same_concepts=p.get('concepts')==q.get('concepts')if good else None,same_prep_first_two_outputs=a['prep_physical'][:2]==b['prep_physical'][:2],same_actual_first_read=a['read_sha']==b['read_sha']if event else None,read_relative_l2=relative(a['read'],b['read'])if event else None,same_full_first_score=a['score_sha']==b['score_sha']if event else None,score_relative_l2=relative(a['score'],b['score'])if event else None,same_decision=a['decisions']==b['decisions'],physical_ticks=[a['ticks'],b['ticks']],first_physical_spikes=[[x['spikes']for x in a['first_physical']],[x['spikes']for x in b['first_physical']]])
CONTRASTS=(('order_at_A','AB_A','BA_A'),('order_at_B','AB_B','BA_B'),('motor_at_AB','AB_A','AB_B'),('motor_at_BA','BA_A','BA_B'),('native_diagonal','AB_B','BA_A'))

def summarize_panels(panel_rows,pairs):
 out=[];cross=[]
 for (x,y) in pairs:
  for source in (x,y):
   k=source['source_id']
   for name,u,v in CONTRASTS:
    if (u,k)not in panel_rows or(v,k)not in panel_rows:continue
    z=compare(panel_rows[u,k],panel_rows[v,k]);
    if z['qualified']:
     require(z['same_rows']and z['same_decoder']and z['same_concepts'],'same exact raw source, row, decoder and concept list under factorial cells');require((z['reverse_poles']and z['same_motor'])if name.startswith('order')else(z['same_poles']and not z['same_motor'])if name.startswith('motor')else(z['reverse_poles']and not z['same_motor']),'exact independent factor intervention')
    out.append(dict(source=k,group=source['group'],split=source['split'],contrast=name,**z))
  for cell in CELLS:
   a,b=x['source_id'],y['source_id'];
   if (cell,a)in panel_rows and (cell,b)in panel_rows:
    z=compare(panel_rows[cell,a],panel_rows[cell,b]);
    if z['qualified']:require(z['reverse_poles']is False and z['same_poles']and z['same_motor'] and z['same_decoder'],'stable literal A/B cell gives identical actual physical inputs across opposite raw event order')
    cross.append(dict(left=a,right=b,group=x['group'],split=x['split'],cell=cell,**z))
 return out,cross

def factorial_effects(panel_rows,pairs,contrasts):
 """Fixed output diagnostics, no target. No vector/score effect if a cell is silent."""
 by={(x['source'],x['contrast']):x for x in contrasts};out=[];groups=[]
 def effect(vals):
  x,y,z,t=[q.astype(np.float64)for q in vals];n=max(float(np.linalg.norm(q))for q in (x,y,z,t));require(n>1e-12,'nonzero eventful actual factorial vectors');return dict(order=float(np.linalg.norm((x+y-z-t)/2)/n),motor=float(np.linalg.norm((x+z-y-t)/2)/n),interaction=float(np.linalg.norm((x-y-z+t)/2)/n))
 def edge(z,kind):
  return bool(z and z['qualified'] and z['both_eventful'] and z['read_relative_l2'] is not None and z['read_relative_l2']>=.01 and z['same_full_first_score'] is False and (kind!='motor' or z['same_prep_first_two_outputs']))
 for x,y in pairs:
  g=[]
  for source in (x,y):
   k=source['source_id'];rows=[panel_rows.get((c,k))for c in CELLS];complete=all(v is not None for v in rows);valid=bool(complete and all(v['proof']['qualified'] for v in rows));ev=bool(valid and all(v['feature']['event']for v in rows));order=valid and all(edge(by.get((k,c)),'order')for c in ('order_at_A','order_at_B'));motor=valid and all(edge(by.get((k,c)),'motor')for c in ('motor_at_AB','motor_at_BA'));r=dict(source=k,group=source['group'],split=source['split'],complete=complete,all_four_qualified=valid,all_four_eventful=ev,order_at_both_motors=bool(order),motor_at_both_orders=bool(motor),read_effects=effect([v['feature']['read']for v in rows])if ev else None,score_effects=effect([v['feature']['score']for v in rows])if ev and all(float(np.linalg.norm(v['feature']['score']))>1e-12 for v in rows)else None);out.append(r);g.append(r)
  groups.append(dict(group=x['group'],split=x['split'],both_literal_orders_qualified=all(r['all_four_qualified']for r in g),both_literal_orders_eventful=all(r['all_four_eventful']for r in g),independent_order_signal=all(r['order_at_both_motors']for r in g),motor_signal=all(r['motor_at_both_orders']for r in g)))
 return dict(source_effects=out,groups=groups,fit_cal_order_gate=all(r['independent_order_signal']for r in groups if r['split']in ('fit','cal')),fit_cal_motor_gate=all(r['motor_signal']for r in groups if r['split']in ('fit','cal')),scope='same-owner fixed factorial contrasts; relative L2 >=.01 in both factor conditions, full score difference and eventful committed reads required; not semantic learning')

def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();h=hashlib.sha256();by=collections.defaultdict(list);torch.set_num_threads(1)
 with a.raw.open('rb') as f:
  for l in f:h.update(l);x=json.loads(l);by[x['stage']].append(x)
 s=by['start'][0];t=by['terminal'][-1];packet=json.loads(PACKET.read_text());sources={r['source_id']:r for r in packet['rows']};pairs=paired_inventory(packet);panel_sources=[r for p in pairs for r in p];events0=inventory(packet);evmap={r['source']:r for r in events0};choice=verify_authority_choice(json.loads((D/'G13D_3663_AUDIT.json').read_text()));require(s['seed']==SEED and s['input_choice']==choice and s['targets_supplied']==t['targets_supplied']==0 and s['tick']==0 and t['source_train_ticks']==0 and s['cells']==list(CELLS)and s['pairs']==[[x['source_id'],y['source_id']]for x,y in pairs]and s['assignments']==[[assignment(r,k)for k in CELLS]for r in panel_sources]and s['event_sources']==events0 and s['sidecar']==sha(PACKET.read_bytes()),'actual fixed source-only factorial start');out=dict(raw_sha256=h.hexdigest(),terminal=t['status'])
 if t['status']=='ABSTAIN_NOT_PRISTINE_EMPTY':require(not by['event_admission_write'],'proper pristine refusal');a.out.write_text(canonical(out)+'\n');return
 obs={}
 for r in by['event_observation']:
  source=evmap[r['source']];v=r['receipt'];o=qualify_event(source,v['actual_ids'],v['actual_canonical'],v['actual_events'],v['start_tick'],v['end_tick'],v['owner_before'],v['owner_after'],v['W_before'],v['W_after']);require(o is not None and o.receipt_sha==r['receipt_sha'] and o.protected_receipt==r['protected'] and v['owner_before']==s['owner']and v['W_before']==s['W'],'independent exact native observed event sensory source');filter_audit(sources[source['parent_source']],source,INPUT_MODE,r['filter'],v['actual_events']);obs[r['source']]=o
 out['actual_observations']=len(obs)
 if t['status']=='ABSTAIN_FULL_TYPED_SOURCE':require(not by['event_admission_write']and (len(obs)<12 or not all(o.protected_receipt['overall']for o in obs.values())),'proper typed source refusal');a.out.write_text(canonical(out)+'\n');return
 require(len(obs)==12 and all(o.protected_receipt['overall']for o in obs.values()),'actual full typed current source observations');ct=by['common_observed_owner'][0];ledger=audit_memory(s,ct,by['event_admission_write'],obs);require(ct['actual_rows']==len(ledger.rows)==12 and ct['W']==s['W'] and ct['tick']==s['tick'] and ct['source_fingerprint']['ledger']==ledger.sha()and ct['source_fingerprint']['trace_status']==['missing']*12 and all(ct['source_fingerprint']['memory'][k]['sha256']==v for k,v in by['event_admission_write'][-1]['after'].items()),'actual common observed owner and exact source memory only');row_vectors={r['row']:r['actual_pole_after']for r in by['event_admission_write']};require(len(row_vectors)==12,'12 exact row vectors');initial=s['initial_source_fingerprint']['memory'];after=by['event_admission_write'][-1]['after'];mem=ct['source_fingerprint']['memory'];
 for k in SOURCE_MEMORY_FIELDS:
  shape=list(initial[k]['shape']);
  if k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience'):shape[0]=12
  require(mem[k]['shape']==shape and mem[k]['dtype']==initial[k]['dtype'] and mem[k]['sha256']==after.get(k,initial[k]['sha256']),'exact typed observed source bank/trace bytes and shape')
 seen={};bare={};ticks=0;scores=0;bad=[]
 for r in by['panel']:
  k=r['key'];source=sources[k];require(r['owner_after']==ct['owner']and r['W_after']==ct['W']and r['ledger_after']==ledger.sha()and r['source_fingerprint_after']==ct['source_fingerprint']and r['parity_sha']==signature(r),'actual exact read-only common owner, source ledger and signature');filter_audit(source,None,INPUT_MODE,r['filter'],r['events']);pr=qualify_panel(r,source,ledger,row_vectors);require(pr==r['proof'],'independent exact replay of physical source/motor qualification');ft=feature_panel(r);require(min(x['tick']for x in r['events']if x['stage']=='physical')==ct['tick']+1,'exact restored common clock before physical read');ticks+=ft['ticks'];scores+=ft['all_ranks'];dest=bare if r['bare']else seen;key=k if r['bare']else(r['cell'],k);require(key not in dest,'unique actual panel');dest[key]=dict(proof=pr,feature=ft,parity_sha=r['parity_sha']);
  if not pr['qualified']:bad.append(dict(source=k,cell=r['cell'],bare=r['bare'],reason=pr['reason']))
 bp=[]
 for k,x in bare.items():
  y=seen.get((diag_source_cell(sources[k]),k));
  if y is not None:bp.append(dict(source=k,exact=x['parity_sha']==y['parity_sha'],qualified=x['proof']['qualified']and y['proof']['qualified']))
 if t['status']=='COMPLETE_READ_ONLY_ORDER_MOTOR_FACTORIAL':
  require(len(by['cell_terminal'])==4 and {r['cell']for r in by['cell_terminal']}==set(CELLS)and all(r['panels']==12 and r['owner']==ct['owner']and r['W']==ct['W']and r['tick']==ct['tick']for r in by['cell_terminal']),'all four actual exact restored factorial cells');require(len(seen)==48 and len(bare)==2 and len(bp)==2 and all(r['exact'] and r['qualified']for r in bp)and t['owner']==ct['owner']and t['W']==ct['W']and t['tick']==ct['tick']and t['source_fingerprint']==ct['source_fingerprint'],'complete exact restored factorial terminal')
 elif t['status']=='ABSTAIN_NATURAL_SOURCE_OR_PARITY':require(bad or any(not x['exact']for x in bp),'proper baseline authority/diagonal parity refusal')
 contrasts,cross=summarize_panels(seen,pairs);effects=factorial_effects(seen,pairs,contrasts);require(t.get('within_source_contrasts',[])==contrasts and t.get('opposite_literal_same_cell',[])==cross and t.get('factorial_effects')==effects,'terminal exact factorial comparison reconstruction');out.update(actual_memory_writes=len(row_vectors),panels=len(seen)+len(bare),factorial_panels=len(seen),bare_parity=bp,bad_panels=bad,native_eval_ticks=ticks,full_score_arrays=scores,within_source_contrasts=contrasts,opposite_literal_same_cell=cross,factorial_effects=effects,scope='read-only actual source order×genuine event-derived motor; no teacher/knowledge acquisition or default promotion; fresh seed same source families');a.out.write_text(canonical(out)+'\n');print(canonical(dict(terminal=t['status'],panels=out['panels'],qualified=len(seen)+len(bare)-len(bad),eval_ticks=ticks,full_scores=scores)))
if __name__=='__main__':main()
