#!/usr/bin/env python3
"""Independent raw-only, fail-closed audit; no native owner and no donor audit import."""
import argparse,base64,collections,hashlib,json,math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'P11'))
from audit_v14_stock import req,sha,canon,native_sha,tensor_native_sha,tensor,tensors
EOS=50256
ARMS=('slack_capped','phase_capped','sham_capped')
PHASES=('ONSET','STOP')
def num(v): return type(v) in (float,int) and math.isfinite(v)
def key(r):return tuple(r[x] for x in ('lesson_id','position','role','target'))
def score_panel(r,case):
 a=r['actual']; events=r['events']; ranks=r['ranks']; rec=r['receipts']; z=a['raw_decisions']
 frames=[e for e in events if e['stage']=='physical'];ticks=[e['tick'] for e in frames]
 req(len(frames)==a['physical_ticks'] and ticks==list(range(ticks[0],ticks[-1]+1)), 'ticks')
 req(all(e['before']==e['tick']-1 for e in frames),'before tick')
 req(len(ranks)==len(rec)==len(z)>0,'score receipt count')
 req(native_sha(rec)==a['observed_receipt_sha256'],'native receipt hash')
 req(a['native_surface_verified'] is True,'native surface flag')
 vocab=native_sha(list(range(50257)));req(vocab==a['observed_vocab_order_sha256'],'native vocab order')
 req([e['prompt'] for e in events if e['stage']=='raw_query']==[case['prompt']],'actual source raw query')
 req(any(e['stage']=='stimulus_vector' and e['ids']==case['prompt_ids'] for e in events),'actual full BPE input')
 count=tensors(events);dec=[];read_count=0;eventless=0;phys_dec_ticks=0;last_zonal=0;window_zonal=0;window_spike=0
 for i,(x,y,b) in enumerate(zip(ranks,rec,z)):
  raw=base64.b64decode(x['score_f32_b64'],validate=True);s=np.frombuffer(raw,dtype='<f4')
  req(len(s)==50257 and np.isfinite(s).all() and sha(raw)==x['score_f32_sha256'],'actual complete score bytes')
  req(x['position']==y['position']==b['position']==i and x['prefix']==y['prefix']==dec,'decision lineage')
  req(type(x['eventful']) is bool and x['eventful']==y['eventful']==b['eventful'],'strict event availability')
  req(x['full_vocabulary_count']==y['vocabulary']==b['vocabulary']==50257 and y['vocabulary_sha256']==vocab,'vocab')
  ft=[f for f in frames if not f['prep'] and f['position']==i]; ftick=[f['tick'] for f in ft]
  req(ftick==y['physical_frame_ticks']==list(range(y['tick_before']+1,y['tick_after']+1)), 'actual physical frame join')
  req(sum(w['actual_ticks'] for w in y['windows'])==len(ftick) and len(y['windows'])<=2,'actual windows')
  phys_dec_ticks+=len(ftick)
  req(bool(y['windows'][-1]['final_zonal_event'])==x['eventful'],'real window availability')
  if x['eventful']:
   w=int(s.argmax());req(w==x['winner']==y['argmax']==b['argmax']==b['selected'],'full vocab argmax')
   reads=[e['read'] for e in events if e['stage']=='decoder_component' and e['pos']==i and e['prefix']==dec]
   req(any(tensor_native_sha(tensor(q),q['shape'],q['dtype'])==x['feature_sha256'] for q in reads),'actual decoder read digest')
   # Native final frame contains at least one zonal proposal, not merely recurrent -2.
   q=ft[-1]['final']; final=np.frombuffer(tensor(q),dtype=np.dtype(q['dtype']))
   last_zonal+=int((final>=0).any())
   window_zonal+=int(any((np.frombuffer(tensor(f['final']),dtype=np.dtype(f['final']['dtype']))>=0).any() for f in ft))
   window_spike+=int(any((np.frombuffer(tensor(f['spikes']),dtype=np.dtype(f['spikes']['dtype']))>0).any() for f in ft))
   read_count+=1;dec.append(w)
  else:
   eventless+=1;req(x.get('winner') is None and b['selected'] is None and y['status']==b['status']=='no_mesh_event' and y['raw_eos']['available'] is False and y['raw_eos']['winner_token_id'] is None and y['argmax']==b['argmax'] in (None,int(np.argmax(s))),'eventless diagnostic score argmax is not a committed token')
  req(y['raw_eos']==b['raw_eos'],'raw EOS join')
 req(dec==a['decision_ids'] and eventless==a['eventless_decisions'] and phys_dec_ticks==a['observed_distribution_ticks'],'actual decisions/ticks')
 learned=bool(dec and dec[-1]==EOS and not eventless);req(learned==a['learned_eos'],'learned EOS')
 exact=None if r['expected'] is None else dec==r['expected'] and learned and a['observed_output'].strip()==case['response']
 req(exact==r['exact'] or (exact is None and r['exact'] in (None,False)), 'exact full free')
 return dict(key=r['key'],split=r['split'],owner=r['owner_after'],expected=r['expected'],actual=dec,exact=exact,first_eventful=ranks[0]['eventful'],immediate_eos=dec==[EOS],learned_eos=learned,ticks=len(ticks),scores=len(ranks),eventless=eventless,read_count=read_count,tensor_count=count,last_zonal=last_zonal,window_zonal=window_zonal,window_spike=window_spike)
def audit(path,prior=None):
 c=collections.Counter(); panels=collections.defaultdict(dict); writers=collections.defaultdict(list); live=collections.defaultdict(list); train=collections.defaultdict(list); starts={}; restores={}; dose={}; terms={}; terminal=None; start=None; anchor=None; teacher=collections.defaultdict(list); ca3=collections.defaultdict(list); traces=collections.defaultdict(list); credit=collections.defaultdict(list); h=hashlib.sha256()
 for line in path.open('rb'):
  h.update(line);r=json.loads(line);s=r['stage'];c[s]+=1;arm=r.get('credit_arm','acquire_A')
  if s=='start':
   start=r; cases={x['key']:x for x in r['cases']};decl={x['source_id']:x for x in r['source_declaration']}
   req(len(cases)==len(decl)==51 and set(cases)==set(decl),'cohort inventory')
   rawset=set(); bpes=set(); role_map={}; a_map={}
   for k,x in cases.items():
    d=decl[k]; raw=x['prompt'].encode();req(d['prompt']==x['prompt'] and d['split']==x['split'] and d['requested_role']==x['source_role'] and d['raw_sha256']==sha(raw),'source declaration')
    rawset.add(sha(raw)); bpes.add(tuple(x['prompt_ids']))
    for o in d['occurrences']:req(raw[o['start']:o['end']].decode()==o['literal'],'source span')
    selected=[o['literal'] for o in d['occurrences'] if o['role']==x['source_role']]
    if x['split']!='negative':
     req(len(selected)==1 and d['status']=='witnessed','one witnessed role')
     if k.startswith('B-'):
      req(x['response'].lower() not in x['prompt'].lower() and x['response_ids'][0] not in x['prompt_ids'],'absent B answer')
      pair=(x['response'],tuple(x['response_ids']));req(role_map.setdefault(selected[0],pair)==pair,'consistent hidden label assignment')
     else:
      req(x['response']==selected[0],'A literal response');pair=tuple(x['response_ids']);req(a_map.setdefault(selected[0],pair)==pair,'consistent A token')
   req(len(rawset)==len(bpes)==51 and set(a_map)==set(role_map) and len(set(role_map.values()))==4,'unique source/BPE and disjoint four hidden labels')
  elif s=='panel':
   req(r['key'] in cases and r['split']==cases[r['key']]['split'],'panel split')
   if r['expected'] is not None:req(r['expected']==cases[r['key']]['response_ids']+[EOS],'fixed source target')
   p=score_panel(r,cases[r['key']]);
   if r['tag']=='negative':req(not any(x.get('authority') for x in r['scoped'] if x['stage']=='scoped_selected_row'),'negative authority')
   tag=(arm,r['tag']);req(r['key'] not in panels[tag],'duplicate panel')
   panels[tag][r['key']]=p
  elif s=='writer':writers[arm].append(r['receipt'])
  elif s=='live_W':live[arm].append(r)
  elif s=='training':train[arm].append(r)
  elif s=='scoped_ca3_write':ca3[arm].append(r)
  elif s=='scoped_native_trace':traces[arm].append(r)
  elif s=='native_pair_credit':credit[arm].append(r)
  elif s=='arm_start':starts[r['arm']]=r
  elif s=='arm_restored':restores[r['arm']]=r
  elif s=='same_owner_anchor':anchor=r
  elif s=='dose_terminal':dose[arm]=r
  elif s=='arm_terminal':terms[arm]=r
  elif s=='teacher_prefix':teacher[arm].append(r)
  elif s=='terminal':terminal=r
 req(terminal and terminal['status']=='COMPLETE' and terminal['release_permitted'] is False,'complete no release')
 req(anchor and terminal['exact_same_owner'] is True and terminal['final_owner']==anchor['owner'] and terminal['clock']==anchor['clock'],'strict final restore')
 if prior:
  with prior.open('rb') as f: old=json.loads(next(f))
  oldraw={sha(x['prompt'].encode()) for x in old['cases']}; oldbpe={tuple(x['prompt_ids'])for x in old['cases']}
  req(not rawset&oldraw and not bpes&oldbpe,'prior independent raw/BPE')
 for a,items in writers.items():
  req(len(items)==2*len(ca3[a])==2*len(traces[a])==2*len(credit[a]),'teacher counts')
  for i,(cw,t,p) in enumerate(zip(ca3[a],traces[a],credit[a])):
   k=cw['source'];req(cases[k]['split']=='train' and k==t['source'] and cw['row']==t['row'],'train-only CA3')
   teacher_ids=cases[k]['response_ids']+[EOS];req(t['actual_training_target_ids']==teacher_ids==[z['target_token_id']for z in p['actual']]==[z['target']for z in items[2*i:2*i+2]],'actual native teacher join')
  req(all(x['w_after']==y['w_before'] for x,y in zip(items,items[1:])), 'represented W chain')
  req(all(num(x['w_applied']) and x['w_applied']>=0 and type(x['scored']) is bool and (x['scored'] or (x['w_applied']==0 and x['w_before']==x['w_after'])) for x in items),'actual writer numeric/eventless')
 ref=writers['slack_compensated']; target={p:.65*math.fsum(x['w_applied']for x in ref if x['role']==p) for p in PHASES}
 req(set(starts)==set(restores)==set(ARMS)|{'slack_compensated'},'complete arm restore inventory')
 initial=panels[('acquire_A','pre-A-same-mode')];post=panels[('acquire_A',f'post-A-{anchor["clock"]//10}')]
 req(len(initial)==len(post)==24 and set(initial)==set(post) and all(x['exact']is True for x in post.values()), 'complete acquired A')
 prev_correct={k for k,x in post.items() if x['exact']}; old_eventful_wrong={k for k,x in initial.items() if x['first_eventful'] and not x['exact']}
 armout={}
 for a in ('slack_compensated',)+ARMS:
  w=writers[a];l=live[a]
  for x in (starts[a],restores[a]):req(all(x[k]==anchor[k] for k in ('owner','clock','sidecar','rng')),'same acquired owner')
  req(restores[a]['bank']==anchor['bank'] and len(l)==len(w)==len(ref)==192 and sum(x['physical_ticks']for x in train[a])==960,'exact bank/tick/slots')
  req(w[0]['w_before']==writers['acquire_A'][-1]['w_after'],'same actual initial W')
  pref=collections.defaultdict(list);angles=[];norms=[];distractors=[]
  for i,(x,y,rr) in enumerate(zip(w,l,ref)):
   req(key(x)==key(y)==key(rr) and x['scored']==y['scored'] and x['w_before']==y['w_before'] and x['w_after']==y['w_after'] and x['w_applied']==y['applied_native_norm'],'exact actual W receipt join')
   p=x['role'];pref[p].append(x['w_applied'])
   if a in ARMS:
    d=y['dose'];req(d['reference_slot']==i and d['reference_step']==rr['w_applied'] and abs(d['actual_prefix']-math.fsum(pref[p]))<1e-10 and math.fsum(pref[p])<=target[p]+2e-5,'actual chronological dose')
   if a=='sham_capped' and x['scored'] and p=='ONSET':
    q=y['phase_error'];angle=abs(q['matched_cosine']-q['actual_cosine']); norm=abs(q['sham_norm']/q['native_norm']-1)
    req(angle<2e-6 and norm<2e-6 and abs(q['sham_tangent_base_dot'])<1e-10,'local sham angle and norm')
    cols=[];j=0
    while len(cols)<4:
     v=int.from_bytes(hashlib.sha256(f'ask-wave5-phase-sham-v1|{x["lesson_id"]}|{x["position"]}|{j}'.encode()).digest()[:8],'big')%50257;j+=1
     if v not in cols and v not in (x['target'],EOS):cols.append(v)
    req(cols==q['actual_distractors'],'fixed SHA distractor columns')
    angles.append(angle);norms.append(norm);distractors.append(cols)
  actual={p:math.fsum(pref[p])for p in PHASES}
  o=dict(actual=actual,total=math.fsum(actual.values()),wave_totals=[math.fsum(x['w_applied']for x in w[i:i+64]) for i in (0,64,128)],eventful_by_phase={p:sum(x['scored'] for x in w if x['role']==p)for p in PHASES},meaningful_by_phase={p:sum(x['w_applied']>1e-6 for x in w if x['role']==p)for p in PHASES})
  if angles:o.update(local_sham_count=len(angles),max_angle_error=max(angles),max_norm_rel_error=max(norms))
  if a in ARMS:
   req(all(abs(actual[p]-target[p])<=max(.0002,1e-5*target[p]) and abs(actual[p]-dose[a]['actual'][p])<1e-10 for p in PHASES),'matched represented dose')
   pa=panels[(a,'final-A')];pb=panels[(a,'final-B')];neg=panels[(a,'negative')]
   req(len(pa)==len(pb)==24 and len(neg)==3 and set(pa)==set(post),'same complete old source cohort')
   req(all(x['owner']==terms[a]['final_owner'] for x in list(pa.values())+list(pb.values())+list(neg.values())),'comparison owner signature')
   got={k for k,x in pa.items() if x['exact']}; new={k for k,x in pb.items() if x['exact']}
   o.update(old_retained=sorted(got&prev_correct),old_lost=sorted(prev_correct-got),new_exact=sorted(new),new_class_counts=dict(collections.Counter(cases[k]['response'] for k in new)),new_held=sorted(k for k in new if pb[k]['split']=='heldout'),A_exact=len(got),B_exact=len(new),final_A=list(pa.values()),final_B=list(pb.values()))
   req(terms[a]['A_exact']==len(got) and terms[a]['B_exact']==len(new) and terms[a]['joint']==(len(got)==len(new)==24),'strict joint gate')
  armout[a]=o
 before_b=panels[('acquire_A','B-before-B')];req(len(before_b)==8 and all(x['first_eventful'] and not x['exact'] for x in before_b.values()),'actual independent B held pristine eventful incorrect')
 req(all(set(panels[(a,'final-B')])==set(panels[(ARMS[0],'final-B')]) for a in ARMS),'same B cohorts')
 spread=max(armout[a]['total'] for a in ARMS)-min(armout[a]['total'] for a in ARMS)
 req(spread<=max(.0002,1e-5*math.fsum(target.values())),'total actual matched')
 req(all(max(armout[a]['actual'][p] for a in ARMS)-min(armout[a]['actual'][p] for a in ARMS)<=max(.0002,1e-5*target[p])for p in PHASES),'pairwise phase actual matched')
 allpan=[x for p in panels.values() for x in p.values()]
 return dict(raw_sha=h.hexdigest(),records=sum(c.values()),seed=start['seed'],cohort_sha=sha(canon(start['source_declaration'])),source_bpe_count=len(bpes),same_owner=True,source_answer_map=role_map,prior_source_disjoint=prior is not None,prior_eventful_wrong_A=sorted(old_eventful_wrong),B_before=list(before_b.values()),B_held_gains={a:sorted(set(armout[a]['new_exact'])&set(before_b)) for a in ARMS},A_acquire_writer_path=math.fsum(x['w_applied']for x in writers['acquire_A']),A_acquire_ticks=sum(x['physical_ticks']for x in train['acquire_A']),full_scores=sum(x['scores']for x in allpan),physical_ticks=sum(x['ticks']for x in allpan),physical_tensor_receipts=sum(x['tensor_count']for x in allpan),decoder_read_joins=sum(x['read_count']for x in allpan),eventless_decisions=sum(x['eventless']for x in allpan),panels=len(allpan),dose_target=target,actual_total_spread=spread,arms=armout,terminal=terminal,release_qualified=False,release_reasons=['one qualified seed','strict A24+B24 joint failed','temporal/event/physiology unmatched','no independently stored W delta arrays or sham error arrays; exact native writer scalar/hash joins, not raw W reconstruction'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--prior',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 x=audit(a.raw,a.prior);a.out.write_text(json.dumps(x,indent=2,allow_nan=False));print(x['raw_sha'],x['panels'],x['physical_ticks'],x['full_scores'],x['actual_total_spread'])
