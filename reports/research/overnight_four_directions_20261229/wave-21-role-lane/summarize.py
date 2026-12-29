"""Summarize physical source-vs-motor cue effects, actual outcomes and role geometry."""
import collections,json,math,statistics,sys
from pathlib import Path
import numpy as np

def count(seq):return dict(collections.Counter(seq))
def stat(qs):
 return dict(n=len(qs),complete=sum(q['byte_complete'] for q in qs),strict_correct=sum(q['byte_complete'] and q['provenance']['all_positions_supported'] for q in qs),source_correct=sum(q['expected_owner'] is not None and q['lease_owner']==q['expected_owner'] for q in qs),source_any=sum(q['lease_owner'] is not None for q in qs),nonempty=sum(bool(q['epistemic']['selected_surface_token_ids']) for q in qs),first_correct=sum(bool(q['expected'] and q['decoder'] and q['expected'][0]==q['decoder'][0]) for q in qs),eos=sum(q['observed_eos'] for q in qs),negative_heads=sum(bool(e['head']) for q in qs if q['kind']=='negative' for d in q['distributions'] for e in d['evidence']),finish=count(q['epistemic']['generation_finish_reason'] for q in qs),ticks=sum(q['ticks'] for q in qs),vocab_checks=sum(len(q['distributions']) for q in qs),active_cue=sum(any(z['active'] for z in q['lane_observations']) for q in qs))
def cos(a,b):
 x=np.asarray(a,dtype=float);y=np.asarray(b,dtype=float);return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
def grouped(qs):
 d=collections.defaultdict(list)
 for q in qs:d[q['i']].append(q)
 return dict(d)
def obs(q):
 return next((z for z in reversed(q['lane_observations']) if z['cue_vector'] is not None),None)
def effect(qs):
 groups=grouped(qs);out={}
 for mode in sorted({q['source_mode'] for q in qs}-{'off'}):
  pairs=[]
  for g in groups.values():
   off=next(q for q in g if q['source_mode']=='off');q=next((q for q in g if q['source_mode']==mode),None)
   if q is None:continue
   d,e=off['distributions'][0],q['distributions'][0];a,b=off['lane_physical'][0],q['lane_physical'][0];# record baseline equality; physical source equality is checked at run time, but this is an independent motor pre-cue control
   pairs.append((off,q,d,e,a,b))
  active=[p for p in pairs if p[-1]['active']];inactive=[p for p in pairs if not p[-1]['active']]
  def r(pp):return dict(n=len(pp),first_native_mix_equal=sum(p[4]['native_mix_sha']==p[5]['native_mix_sha'] for p in pp),first_motor_input_changed=sum(p[2]['input']!=p[3]['input'] for p in pp),first_full_logits_changed=sum(p[2]['full_logit_sha']!=p[3]['full_logit_sha'] for p in pp),first_argmax_changed=sum(p[2]['decision_argmax']!=p[3]['decision_argmax'] for p in pp),decoder_changed=sum(p[0]['decoder']!=p[1]['decoder'] for p in pp),before_correct=sum(p[0]['byte_complete'] for p in pp),cue_correct=sum(p[1]['byte_complete'] for p in pp),mean_mix_cos=statistics.mean(p[-1]['mix_cos'] for p in pp) if pp else None,min_mix_cos=min((p[-1]['mix_cos'] for p in pp),default=None))
  out[mode]=dict(active=r(active),inactive=r(inactive))
 return out

def geometry(qs):
 out={}
 for mode in sorted({q['source_mode'] for q in qs}-{'off'}):
  g=collections.defaultdict(list)
  for q in qs:
   if q['source_mode']!=mode:continue
   z=obs(q)
   if z is not None:g[tuple(z['frame'])].append((z['cue_sha'],z['cue_vector'],q['source']))
  alias=[(f,items) for f,items in g.items() if len({s for _,_,s in items})>1];reverse=[]
  for f,z in g.items():
   rev=(f[0],f[2],f[1]);
   if rev in g and f<rev:reverse.append(dict(frame=f,reverse=rev,cos=cos(z[0][1],g[rev][0][1]),same_sha=z[0][0]==g[rev][0][0]))
  out[mode]=dict(frames=len(g),alias_classes=len(alias),exact_alias_classes=sum(len({h for h,_,_ in items})==1 for _,items in alias),reverse_pairs=reverse)
 return out

def run_summary(r):
 s={k:r[k] for k in ('seed','training_ticks','physical_ticks','sll','verified_owners','public_calls','teacher_calls','writer_ticks','role_training_ticks')};s['train_mode']=r.get('mode',r.get('train_mode'));s['event_mode']=r.get('event_mode',False);t=r.get('training');s['new_sll']=sum(z['sll'] for z in t['lessons']) if t else 0;s['training_active_cue']=sum(z['active'] for z in t['lane_observations']) if t else 0;s['training_stage_calls']=len(t['lane_physical']) if t else 0;s['old_lexical_controls']=sum(q['complete'] for q in r['controls']);s['old_lexical_controls_n']=len(r['controls']);s['projector_delta']=t['delta_norm'] if t else None
 s['stages']={}
 if r.get('geometry_audit'):
  gg={tuple(z['frame']):z for z in r['geometry_audit']};s['codec_audit']=[]
  for f,z in gg.items():
   rev=(f[0],f[2],f[1]);w=gg.get(rev)
   if w is None or f>=rev:continue
   s['codec_audit'].append(dict(frame=f,reverse=rev,token_multiset_equal=collections.Counter(t['id'] for t in z['tokens'])==collections.Counter(t['id'] for t in w['tokens']),partial_utf8=sum(t['partial_utf8'] for t in z['tokens']+w['tokens']),static_low_weight=sum(t['weight']==.25 for t in z['tokens']+w['tokens']),token_count=len(z['tokens'])+len(w['tokens']),canonical_pre_cos=cos(z['canonical_pre'],w['canonical_pre']),canonical_pre_equal=z['canonical_pre_sha']==w['canonical_pre_sha'],canonical_post_cos=cos(z['canonical_post'],w['canonical_post']),canonical_post_equal=z['canonical_post_sha']==w['canonical_post_sha'],factor_pre_cos=cos(z['factor_pre'],w['factor_pre']),factor_post_cos=cos(z['factor_post'],w['factor_post']),factor_post_equal=z['factor_post_sha']==w['factor_post_sha'],codec_reports=[z['canonical_codec_report'],w['canonical_codec_report'],z['factor_codec_report'],w['factor_codec_report']]))
 for stage in ('baseline_zero','before','after'):
  qs=r.get(stage,[])
  if not qs:continue
  modes={}
  for mode in sorted({q['source_mode'] for q in qs}):
   a=[q for q in qs if q['source_mode']==mode];detail=('n','complete','strict_correct','source_correct','source_any','nonempty','first_correct','active_cue','negative_heads');modes[mode]={k:{j:v for j,v in stat([q for q in a if q['context_kind']==k]).items() if j in detail} for k in sorted({q['context_kind'] for q in a})}
   modes[mode]['known_all']=stat([q for q in a if q['kind']=='known']);modes[mode]['negative_all']=stat([q for q in a if q['kind']=='negative']);modes[mode]['lexical_all']=stat([q for q in a if q['kind']=='lexical'])
  s['stages'][stage]=dict(modes=modes,effect=effect(qs),geometry=geometry(qs),queries=len(qs),groups=len(grouped(qs)),vocab_checks=sum(len(q['distributions']) for q in qs))
 return s

def excerpt(r):
 out=[]
 for stage in ('baseline_zero','before','after'):
  qs=r.get(stage,[]);groups=grouped(qs)
  # Keep first/opposed exact role, and one passive form; identify every receipt by actual source and mode.
  for i,g in groups.items():
   if not (g[0]['context_kind'] in ('same_text','train_source','text_witness_conflict','gap') or (i==1 and g[0]['kind']=='known')):continue
   if len(out)>=6:break
   for q in g:
    if q['source_mode'] not in ('off','factor','canonical','factor_reverse','canonical_reverse','bag','canonical_pre','factor_post'):continue
    if len(out)>=6:break
    z=obs(q) or (q['lane_observations'][-1] if q['lane_observations'] else {});d=q['distributions'][0];m=q['lane_physical'][0]
    out.append(dict(stage=stage,i=i,mode=q['source_mode'],kind=q['context_kind'],source=q['source'],source_frame=z.get('frame'),reason=z.get('reason'),history=z.get('history'),cue_sha=z.get('cue_sha'),mix_sha=m['mixed_sha'],native_mix_sha=m['native_mix_sha'],actual_transfer_pre_sha=d['transmissions'][-1]['pre_sha'],actual_input=d['input'],actual_logit_sha=d['full_logit_sha'],source_prep=q['prep_stats'],owner=q['lease_owner'],expected_owner=q['expected_owner'],decoder=q['decoder'],complete=q['byte_complete'],provenance=q['provenance']['output'],source_onset=q['onset'],ticks=q['ticks']))
 return out

if __name__=='__main__':
 p=Path(sys.argv[1]);files=sorted(p.glob('lane_*.json'))+sorted(p.glob('history_lane_*.json'))+sorted(p.glob('codec_*.json'));rows={};e={}
 for f in files:
  z=json.loads(f.read_text());assert z['source']=='4aa429014f4a06ddc96b5140081389e98d477b6b' and z['runtime_source_sha256']=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71';r=z['result'];rows[f.stem]=run_summary(r);e[f.stem]=excerpt(r)
 totals={k:sum(r[k] for r in rows.values()) for k in ('training_ticks','physical_ticks','sll','verified_owners','public_calls','teacher_calls','role_training_ticks','new_sll')};(p/'summary.json').write_text(json.dumps(dict(runs=rows,totals=totals),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');(p/'summary_totals.json').write_text(json.dumps(dict(totals=totals,runs=list(rows)),ensure_ascii=False,indent=2)+'\n');(p/'summary_structural.json').write_text(json.dumps({k:v for k,v in rows.items() if k.startswith('lane_')},ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');(p/'summary_history_codec.json').write_text(json.dumps({k:v for k,v in rows.items() if not k.startswith('lane_')},ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');(p/'evidence_excerpt.json').write_text(json.dumps(e,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print('totals',totals)
 for n,s in rows.items():
  print(n,'train ticks',s['role_training_ticks'],'new SLL',s['new_sll'],'lexical controls',s['old_lexical_controls'],'cue in train',s['training_active_cue'])
  for stage,r in s['stages'].items():
   print(stage,'groups',r['groups'],'queries',r['queries'],{mode:{kind:(v['complete'],v['n'],v['first_correct'],v['strict_correct'],v['nonempty'],v['source_correct'],v['active_cue']) for kind,v in m.items() if kind in ('train_source','heldout_form','same_text','passive_alias','known_all','negative_all','lexical_all')} for mode,m in r['modes'].items()})
   for mode,effect in r['effect'].items():print(mode,effect, 'geometry',r['geometry'].get(mode))
