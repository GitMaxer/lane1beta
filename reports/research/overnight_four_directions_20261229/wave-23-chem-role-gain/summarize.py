"""Actual matched simulated ACh pulse × separate source-role sensory cue."""
import collections,statistics,json,sys
from pathlib import Path

def count(seq):return dict(collections.Counter(seq))
def stat(qs):
 return dict(n=len(qs),complete=sum(q['byte_complete'] for q in qs),strict_correct=sum(q['byte_complete'] and q['provenance']['all_positions_supported'] for q in qs),source_correct=sum(q['expected_owner'] is not None and q['lease_owner']==q['expected_owner'] for q in qs),source_any=sum(q['lease_owner'] is not None for q in qs),nonempty=sum(bool(q['epistemic']['selected_surface_token_ids']) for q in qs),first_correct=sum(bool(q['expected'] and q['decoder'] and q['expected'][0]==q['decoder'][0]) for q in qs),eos=sum(q['observed_eos'] for q in qs),negative_heads=sum(bool(e['head']) for q in qs if q['kind']=='negative' for d in q['distributions'] for e in d['evidence']),finish=count(q['epistemic']['generation_finish_reason'] for q in qs),ticks=sum(q['ticks'] for q in qs),vocab_checks=sum(len(q['distributions']) for q in qs),active_cue=sum(any(z['active'] for z in q['lane_observations']) for q in qs))
def first(q):
 x=q['lane_physical'][0];p=q['chem_pulses'][0];ds=q['distributions'][0];e=next(z for z in q['events'] if z['phase']=='decoder');r=next((z for z in q['actual_cortical_receiver'] if z['tick']==e['tick']),None)
 assert r is not None,(q['source'],q['pulse'],q['source_mode'],e['tick'],[z['tick'] for z in q['actual_cortical_receiver']])
 return x,p,ds,e,r

def pair(a,b):
 x,p,d,e,r=first(a);y,v,f,g,s=first(b)
 return dict(active=bool(x['active'] or y['active']),base_mix_equal=x['native_mix_sha']==y['native_mix_sha'],first_motor_input_changed=d['input']!=f['input'],first_full_logits_changed=d['full_logit_sha']!=f['full_logit_sha'],first_argmax_changed=d['decision_argmax']!=f['decision_argmax'],decoder_changed=a['decoder']!=b['decoder'],correct_a=a['byte_complete'],correct_b=b['byte_complete'],same_pre_ach=abs(x['actual_ach']-y['actual_ach'])<1e-8,pre_ach_delta=y['actual_ach']-x['actual_ach'],first_receiver_ach_delta=s['ach']-r['ach'],gain_a=x['measured_gain'],gain_b=y['measured_gain'],same_cue=x['cue_sha']==y['cue_sha'])

def avg(seq):return statistics.mean(seq) if seq else None

def aggregate(ps):
 keys=('active','base_mix_equal','first_motor_input_changed','first_full_logits_changed','first_argmax_changed','decoder_changed','correct_a','correct_b','same_pre_ach','same_cue')
 return dict(n=len(ps),**{k:sum(p[k] for p in ps) for k in keys},pre_ach_delta=avg([p['pre_ach_delta'] for p in ps]),first_receiver_ach_delta=avg([p['first_receiver_ach_delta'] for p in ps]),gain_a=avg([p['gain_a'] for p in ps]),gain_b=avg([p['gain_b'] for p in ps]))

def summarize(r):
 qs=r['queries'];s={k:r[k] for k in ('seed','event_mode','training_ticks','physical_ticks','sll','verified_owners','public_calls','teacher_calls','writer_ticks','role_training_ticks')};t=r.get('training');s['new_sll']=sum(z['sll'] for z in t['lessons']) if t else 0;s['arms']={};groups=collections.defaultdict(dict)
 for q in qs:groups[q['i']][(q['pulse'],q['source_mode'])]=q
 for pulse in ('natural','ach_low','ach_high'):
  for mode in ('none','fixed','adaptive'):
   a=[q for q in qs if q['pulse']==pulse and q['source_mode']==mode];k=pulse+'_'+mode;v={kind:stat([q for q in a if q['kind']==kind]) for kind in ('known','negative','lexical')};f=[first(q) for q in a];active=[x for x in f if x[0]['active']];v.update(first_actual_ACh=avg([x[0]['actual_ach'] for x in f]),first_actual_receiver_ACh=avg([x[4]['ach'] for x in f]),active_first_gain=avg([x[0]['measured_gain'] for x in active]),active_q=len(active),pulse_q=len(f),source_cue_ids=len({x[0]['cue_sha'] for x in active}));s['arms'][k]=v
 s['pairs']={}
 for pulse in ('natural','ach_low','ach_high'):
  for a,b in (('none','fixed'),('none','adaptive'),('fixed','adaptive')):
   ps=[pair(g[(pulse,a)],g[(pulse,b)]) for g in groups.values()];s['pairs'][pulse+'_'+a+'_to_'+b]=dict(all=aggregate(ps),active=aggregate([p for p in ps if p['active']]),inactive=aggregate([p for p in ps if not p['active']]))
 for mode in ('none','fixed','adaptive'):
  ps=[pair(g[('ach_low',mode)],g[('ach_high',mode)]) for g in groups.values()];s['pairs']['low_to_high_'+mode]=dict(all=aggregate(ps),active=aggregate([p for p in ps if p['active']]),inactive=aggregate([p for p in ps if not p['active']]))
 s['groups']=len(groups);s['queries']=len(qs);s['vocab_checks']=sum(len(q['distributions']) for q in qs);return s

def excerpt(r):
 rows=[]
 for q in r['queries']:
  if q['i'] not in (0,3) or q['source_mode']=='fixed':continue
  x,p,d,e,receiver=first(q);obs=q['lane_observations'][-1];rows.append(dict(i=q['i'],kind=q['context_kind'],mode=q['source_mode'],pulse=q['pulse'],source=q['source'],frame=obs['frame'],cue_sha=x['cue_sha'],owner=q['lease_owner'],source_onset=q['onset'],source_prep=q['prep_stats'],ACh_pulse=p,actual_pre_ACh=x['actual_ach'],gain=x['measured_gain'],actual_receiver=receiver,base_mix_sha=x['native_mix_sha'],mixed_sha=x['mixed_sha'],actual_motor_input=d['input'],actual_logit_sha=d['full_logit_sha'],decoder=q['decoder'],byte_complete=q['byte_complete'],finish=q['epistemic']['generation_finish_reason'],provenance=q['provenance']['output']))
 return rows
if __name__=='__main__':
 p=Path(sys.argv[1]);files=sorted(p.glob('chem_*.json'));rows={};e={}
 for f in files:
  z=json.loads(f.read_text());assert z['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b' and z['runtime_source_sha256']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71';r=z['result'];rows[f.stem]=summarize(r);e[f.stem]=excerpt(r)
 totals={k:sum(r[k] for r in rows.values()) for k in ('training_ticks','physical_ticks','sll','verified_owners','public_calls','teacher_calls','role_training_ticks','new_sll','groups','queries','vocab_checks')}
 (p/'summary.json').write_text(json.dumps(dict(runs=rows,totals=totals),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');(p/'evidence_excerpt.json').write_text(json.dumps(e,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print('totals',totals)
 for n,s in rows.items():
  print(n)
  for k,v in s['arms'].items():print(k,[(m,x['complete'],x['n'],x['nonempty'],x['source_correct'],x['finish']) for m,x in v.items() if m in ('known','negative','lexical')], 'ACh',v['first_actual_ACh'],v['first_actual_receiver_ACh'],'gain',v['active_first_gain'])
  for k,x in s['pairs'].items():print(k,x['active'])
