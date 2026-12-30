"""Actual archived and new source-relative phase contrast audit (no simulated W)."""
from __future__ import annotations
import argparse,collections,hashlib,json,math,statistics
from pathlib import Path
import audit as donor
import cohort
EOS=50256
ARCHIVE_PINS={(4801,'contrast'):'f1b5b2c02095b533c8b41ca0bf1b078b7fbf8b2a9bf7f7d279ad4c28394da92b',(4801,'onset'):'77a66a59c887d9e4d58b8d515cb32ae41034d41ae83e69c74798bf6e2eb5f89c',(4813,'contrast'):'649a47d7b6d2c438a538ae080b0bbae9a2fb114ce25264f2b89f0cdb01006beb',(4813,'onset'):'c1e3303124b8b65f1d897bf2c1a2e8088d70523c09f30888dee79ae6dcc092ac'}
def req(b,m):
 if not b:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def exact(r):return donor.exact(r)
def phase1(r):
 if len(r['paths'])<2 or r['paths'][0]['winner']!=r['expected'][0] or not r['paths'][0]['event']:return None
 p=r['paths'][1];req(p['prefix']==r['expected'][:1] and p['phase']==1 and not p['broken'],'actual same-prefix/event phase receipt')
 return p
def detail(r):
 p=phase1(r)
 return dict(expected=r['expected'],ids=r['ids'],finish=r['finish'],exact=exact(r),source=r['sources'],ticks=r['ticks'],first_event=r['paths'][0]['event'],first_correct=r['paths'][0]['winner']==r['expected'][0],phase1_available=p is not None,phase1_event=p['event']if p else None,phase1_winner=p['winner']if p else None,phase1_repeat_minus_eos=p.get('repeat_minus_eos')if p else None,phase1_eos_margin=p.get('eos_margin')if p else None,phase1_read=p.get('read')if p else None,phase1_physical=p.get('physical')if p else None,phase1_mask=p.get('mask')if p else None,phase1_scores=p.get('scores')if p else None,phase1_winner_count=sum(w['winners']for w in p['windows'])if p else None,phase1_ticks=sum(len(w['ticks'])for w in p['windows'])if p else None,phase1_recovery=len(p['windows'])==2 if p else None,phase1_relative_receipt=p.get('relative_receipt')if p else None,receipt=r['receipt'])
def group_pair(a,b):
 req(a['prompt']==b['prompt'] and a['expected'][0]==b['expected'][0] and {len(a['expected']),len(b['expected'])}=={2,3},'same exact question and opposite expected duration')
 x,y=(a,b)if len(a['expected'])==2 else(b,a)
 sx,sy=x['sources'][0],y['sources'][0];req(sx['slot']==sy['slot']and sx['span']==sy['span']and sx['status']==sy['status']=='QUALIFIED','same literal source scope')
 q,r=phase1(x),phase1(y);available=bool(q and r);event=bool(available and q['event'] and r['event'])
 return dict(stop=detail(x),continuation=detail(y),source_expected_equal=sx['source']==sy['source'],source_direction_equal=sx['direction']==sy['direction'],source_row_equal=sx['row']==sy['row'],both_actual_same_prefix=available,both_actual_eventful=event,same_phase1_physical=q['physical']==r['physical']if event else None,same_phase1_read=q['read']==r['read']if event else None,same_phase1_mask=q['mask']==r['mask']if event else None,same_phase1_scores=q['scores']==r['scores']if event else None,phase1_tick_dose_equal=sum(len(w['ticks'])for w in q['windows'])==sum(len(w['ticks'])for w in r['windows'])if available else None,phase1_repeat_eos_sign_correct=q['repeat_minus_eos']<0<r['repeat_minus_eos']if event else None,phase1_winner_pair_correct=q['winner']==EOS and r['winner']==y['expected'][0]if event else None,exact_pair=exact(x)and exact(y))
def count_pairs(pairs):
 return dict(n=len(pairs),**{k:sum(r[k]is True for r in pairs)for k in ('source_expected_equal','source_direction_equal','source_row_equal','both_actual_same_prefix','both_actual_eventful','same_phase1_physical','same_phase1_read','same_phase1_mask','same_phase1_scores','phase1_tick_dose_equal','phase1_repeat_eos_sign_correct','phase1_winner_pair_correct','exact_pair')})
def teacher_records(o):
 out=[]
 for w in o['waves']:
  for r in w['records']:
   s=w['sources'][r['task']][0]
   out.append(dict(wave=w['wave'],task=w['tasks'][r['task']],phase=r['phase'],position=r['pos'],target=r['target'],prefix=r['prefix'],source=s,broken=r['broken'],event=r['event'],credit_calls=r['credit_calls'],delta=r['delta'],ticks=r['ticks'],physical_ticks=sum(len(z['ticks'])for z in r['windows']),winners=sum(z['winners']for z in r['windows']),pre=r['pre'],mask=r['mask'],physical=r['physical'],read=r['read'],scores=r['scores'],relative_receipt=r.get('relative_receipt')))
 return out
def teacher_summary(records):
 categories=collections.defaultdict(list)
 for r in records:categories[('broken'if r['broken']else str(r['phase']))+('/EOS'if r['target']==EOS else'/content')].append(r)
 return {k:dict(n=len(v),eventful=sum(x['event']for x in v),credit_calls=sum(x['credit_calls']for x in v),actual_delta_norm_sum=sum(x['delta']for x in v),physical_ticks=sum(x['physical_ticks']for x in v),native_credit_ticks=sum(x['ticks']for x in v),pre_target_winners=sum(x['pre']is not None and x['pre']['winner']==x['target']for x in v))for k,v in sorted(categories.items())}
def teacher_pair(a,b):
 ra,rb=teacher_records(a),teacher_records(b);aa={(r['wave'],r['task']):r for r in ra if r['position']==1};bb={(r['wave'],r['task']):r for r in rb if r['position']==1};req(aa.keys()==bb.keys() and len(aa)==48,'same teacher source and schedule')
 out=[]
 for k,x in sorted(aa.items()):
  y=bb[k];req(x['prefix']==y['prefix'] and (x['target']==EOS)!=(y['target']==EOS) and x['source']==y['source'],'same teacher source/prefix, opposite target only')
  stop,cont=(x,y)if x['target']==EOS else(y,x)
  ev=stop['event']and cont['event']and not stop['broken']and not cont['broken']and stop['phase']==cont['phase']==1
  out.append(dict(key=k,stop=stop,continuation=cont,actual_authorized_phase1_both=ev,actual_tick_match=stop['physical_ticks']==cont['physical_ticks'],actual_credit_count_match=stop['credit_calls']==cont['credit_calls'],delta_ratio=stop['delta']/cont['delta']if ev and cont['delta'] else None))
 return out
def pair_owner(owners):
 a,b=owners;req(a['start']['initial']==b['start']['initial']and a['start']['axes']==b['start']['axes'],'exact matched initial owner exports and axes')
 per={}
 for block in ('mid','final'):
  sa,sb=a['speech'][block],b['speech'][block];req(sa.keys()==sb.keys(),'same held cohort');pairs={k:group_pair(sa[k],sb[k])for k in sa};per[block]=dict(summary=count_pairs(list(pairs.values())),pairs=pairs)
 tc=teacher_pair(a,b);per['teacher_phase1']=dict(n=len(tc),actual_authorized_phase1_both=sum(x['actual_authorized_phase1_both']for x in tc),actual_tick_match=sum(x['actual_tick_match']for x in tc),actual_credit_count_match=sum(x['actual_credit_count_match']for x in tc),delta_ratios=[x['delta_ratio']for x in tc if x['delta_ratio'] is not None],pairs=tc)
 per['owners']=[]
 for o in owners:
  mid=o['speech']['mid'];final=o['speech']['final'];neg=o['speech']['negative'];rows=teacher_records(o)
  per['owners'].append(dict(initial=o['start']['initial'],flip=o['start']['flip'],mode=o['start']['mode'],teacher=teacher_summary(rows),teacher_physical_ticks=sum(w['ticks']for w in o['waves']),teacher_native_event_writes=sum(w['writes']for w in o['waves']),teacher_dendritic_updates=sum(w['dendritic']for w in o['waves']),trace_registrations=sum(len(w['traces'])for w in o['waves']),trace_status=dict(collections.Counter(t['status']for w in o['waves']for t in w['traces'])),mid_exact=sum(map(exact,mid.values())),old_both_wrappers_final_exact=sum(exact(v)for k,v in final.items()if k[:2]in {k[:2]for k in mid}),old_mid_wrapper_final_exact=sum(exact(final[k])for k in mid),old_lost=[k for k in mid if exact(mid[k])and not exact(final[k])],new_exact=sum(exact(v)for k,v in final.items()if k[:2]not in {k[:2]for k in mid}),final_exact=sum(map(exact,final.values())),negative={k:detail(v)for k,v in neg.items()},held_ticks=sum(r['ticks']for d in o['speech'].values()for r in d.values())))
 return per
def read_new(path,mode,flip):
 data=path.read_bytes();rows=iter(json.loads(l[6:])for l in data.splitlines()if l.startswith(b'EP339 '))
 setup=next(rows);req((setup['stage'],setup['seed'],setup['mode'],setup['flip'])==('p94_setup',6203,mode,flip),'P94 setup')
 st=next(rows);req((st['stage'],st['seed'],st['mode'],st['flip'])==('start',6203,mode,flip),'P94 start')
 cohort.FIRST[6203]=0;cohort.CONTRAST[6203]=0;cohort.FRESH[6203]=0
 req(st['labels']=={w:donor.CODES[w]for w in cohort.vocabulary(6203)},'actual native response vocabulary labels')
 out=dict(start=st,speech={},waves=[],restored={})
 def verify_relative(p,authorized):
  rr=p['relative_receipt'];req(rr['phase']==p['phase']and rr['phase_relative']==mode,'actual relative receipt')
  expected=64 if mode in ('relative','sham') and authorized and p['phase']>0 and not p['broken'] else 0
  req(rr['changed_signs']==expected and (not expected or rr['anchor_available']),'exact anchor eligibility and equal sign dose')
 for n in range(1,13):
  w=next(rows);req(w['stage']=='wave' and w['wave']==n,'native wave chronology')
  donor.teacher(w,6203,flip,'contrast')
  for p in w['records']:verify_relative(p,True)
  out['waves'].append(w)
  if n not in (6,12):continue
  block='mid'if n==6 else'final';out['speech'][block]={}
  for t in cohort.held(6203,n==6,flip):
   r=next(rows);req((r['stage'],r['block'],r['key'])==('speech',block,t.key),'native held order')
   donor.verify_answer(r,t)
   for p in r['paths']:verify_relative(p,True)
   out['speech'][block][t.key]=r
  if n==12:
   out['speech']['negative']={}
   for t in cohort.negatives():
    r=next(rows);req((r['stage'],r['block'],r['key'])==('speech','negative',t.key),'native negative order')
    donor.verify_answer(r,t)
    for p in r['paths']:verify_relative(p,False)
    out['speech']['negative'][t.key]=r
  restored=next(rows);req(restored['stage']=='restored'and restored['wave']==n,'actual native owner restored');out['restored'][n]=restored['owner']
 end=next(rows);done=next(rows);req(end['stage']=='end' and done['stage']=='p94_done'and done['initial']==st['initial']and done['owner_after']==out['restored'][12]and next(rows,None)is None,'completed exact actual run')
 out.update(end=end,done=done,raw_sha=sha(data));return out
def compare_new(a,b):
 req(a['start']['flip']==b['start']['flip'] and a['start']['initial']==b['start']['initial'] and a['start']['axes']==b['start']['axes'],'same freshly initialized owner control')
 out={}
 for block in ('mid','final','negative'):
  x,y=a['speech'][block],b['speech'][block];req(x.keys()==y.keys(),'same exact evaluation inventory');cases=[]
  for key in x:
   u,v=x[key],y[key];req(u['prompt']==v['prompt']and u['expected']==v['expected'],'same exact question and target only in evaluator')
   p,q=phase1(u),phase1(v);available=bool(p and q);event=bool(available and p['event']and q['event'])
   cases.append(dict(key=key,exact_control=exact(u),exact_candidate=exact(v),finish_control=u['finish'],finish_candidate=v['finish'],ids_control=u['ids'],ids_candidate=v['ids'],same_current_source=u['sources']==v['sources'],same_first_physical=u['paths'][0]['physical']==v['paths'][0]['physical'],same_first_mask=u['paths'][0]['mask']==v['paths'][0]['mask'],same_first_scores=u['paths'][0]['scores']==v['paths'][0]['scores'],same_first_event=u['paths'][0]['event']==v['paths'][0]['event'],same_actual_first_prefix=available,both_actual_eventful_phase1=event,same_phase1_physical=p['physical']==q['physical']if event else None,same_phase1_scores=p['scores']==q['scores']if event else None,phase1_tick_dose_equal=sum(len(w['ticks'])for w in p['windows'])==sum(len(w['ticks'])for w in q['windows'])if available else None,phase1_control=p['winner']if event else None,phase1_candidate=q['winner']if event else None,phase1_control_relative_receipt=p.get('relative_receipt')if p else None,phase1_candidate_relative_receipt=q.get('relative_receipt')if q else None,full_tick_dose_equal=u['ticks']==v['ticks']))
  out[block]=dict(n=len(cases),lost=[x['key']for x in cases if x['exact_control']and not x['exact_candidate']],gained=[x['key']for x in cases if x['exact_candidate']and not x['exact_control']],counts={k:sum(r[k]is True for r in cases)for k in ('same_current_source','same_first_physical','same_first_mask','same_first_scores','same_first_event','same_actual_first_prefix','both_actual_eventful_phase1','same_phase1_physical','same_phase1_scores','phase1_tick_dose_equal','full_tick_dose_equal')},cases=cases)
 aa={(r['wave'],r['task'],r['position']):r for r in teacher_records(a)};bb={(r['wave'],r['task'],r['position']):r for r in teacher_records(b)};req(aa.keys()==bb.keys(),'same teacher schedule')
 dose=[]
 for k,u in sorted(aa.items()):
  v=bb[k];req(u['target']==v['target'] and u['prefix']==v['prefix'] and u['source']==v['source'],'same actual teacher source/target/prefix')
  dose.append(dict(key=k,phase=[u['phase'],v['phase']],broken=[u['broken'],v['broken']],event=[u['event'],v['event']],ticks=[u['physical_ticks'],v['physical_ticks']],credit_ticks=[u['ticks'],v['ticks']],credit_calls=[u['credit_calls'],v['credit_calls']],delta=[u['delta'],v['delta']],exact_tick_dose=u['physical_ticks']==v['physical_ticks'],actual_event_both=u['event']and v['event'],relative_receipts=[u['relative_receipt'],v['relative_receipt']]))
 out['teacher']=dict(n=len(dose),both_actual_eventful=sum(x['actual_event_both']for x in dose),exact_tick_dose=sum(x['exact_tick_dose']for x in dose),same_event_count=sum(x['event'][0]==x['event'][1]for x in dose),same_credit_call_count=sum(x['credit_calls'][0]==x['credit_calls'][1]for x in dose),same_actual_credit_ticks=sum(x['credit_ticks'][0]==x['credit_ticks'][1]for x in dose),actual_delta_norm_sum=[sum(x['delta'][i]for x in dose)for i in range(2)],dose=dose)
 return out

def first_teacher_mechanism(owners,flip):
 # Additional exposed diagnostic, no qualification gate: first actual same
 # source/target and owner before any phase-dependent training history.
 rows={}
 for mode in ('contrast','relative','sham'):
  if (mode,flip) not in owners:return None
  o=owners[mode,flip];w=o['waves'][0];p,q=w['records'][:2]
  req(p['task']==q['task']==0 and p['pos']==0 and q['pos']==1,'first actual teacher utterance')
  rows[mode]=dict(source=w['sources'][0],phase0=p,phase1=q,initial=o['start']['initial'])
 base=rows['contrast'];comparisons={}
 for mode in ('relative','sham'):
  x=rows[mode];p,q=base['phase0'],x['phase0'];a,b=base['phase1'],x['phase1']
  req(base['source']==x['source']and base['initial']==x['initial']and p['prefix']==q['prefix'] and p['target']==q['target']and a['prefix']==b['prefix']and a['target']==b['target'],'exact first observed teacher source/prefix/target/initial')
  comparisons[mode]=dict(phase0_physical_equal=p['physical']==q['physical'],phase0_read_equal=p['read']==q['read'],phase0_full_score_equal=p['scores']==q['scores'],phase0_windows_equal=p['windows']==q['windows'],phase0_delta_equal=p['delta']==q['delta'],phase1_event_both=a['event']and b['event']and not a['broken']and not b['broken'],phase1_physical_equal=a['physical']==b['physical'],phase1_windows_equal=a['windows']==b['windows'],phase1_read_equal=a['read']==b['read'],phase1_score_equal=a['scores']==b['scores'],phase1_mask_equal=a['mask']==b['mask'],phase1_tick_dose_equal=a['ticks']==b['ticks'],phase1_delta=[a['delta'],b['delta']],phase1_pre=[a['pre'],b['pre']],phase1_previous_bound_cos=[a.get('relative_receipt',{}).get('previous_bound_cosine'),b.get('relative_receipt',{}).get('previous_bound_cosine')])
 return dict(flip=flip,scope='exposed same-first-teacher mechanism inspection, actual receipts; no explicit intermediate full owner/W hash, no later causal claim',comparisons=comparisons,rows=rows)

def main():
 a=argparse.ArgumentParser();a.add_argument('--archive',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--new',action='store_true');z=a.parse_args()
 result={'scope':'native historical/new actual receipts, relative-phase event/teacher credit audit; no simulated logits or retroactive W changes','owners':[],'release':False}
 if not z.new:
  for seed in (4801,4813):
   for mode in ('contrast','onset'):
    p,=z.archive.glob(f'*{seed}-{mode}.log');req(sha(p.read_bytes())==ARCHIVE_PINS[seed,mode],'exact authenticated archived log SHA');s,os=donor.read_log(p,seed,mode)
    r=pair_owner(os);r.update(seed=seed,mode=mode,log_sha=sha(p.read_bytes()),historical_source=s['source']);result['owners'].append(r)
 else:
  completed=[];all_owners={}
  for mode in ('contrast','relative','sham'):
   paths=[z.archive/f'new-{mode}-{flip}.log' for flip in range(2)]
   owners=[]
   for flip,p in enumerate(paths):
    if not p.exists():result.setdefault('incomplete',[]).append(dict(mode=mode,flip=flip,reason='not executed or absent'));continue
    try:o=read_new(p,mode,flip)
    except (StopIteration,ValueError,KeyError,RuntimeError,AssertionError)as e:result.setdefault('incomplete',[]).append(dict(mode=mode,flip=flip,reason=type(e).__name__+': '+str(e),raw_sha=sha(p.read_bytes())));continue
    owners.append(o);all_owners[mode,flip]=o;completed.append(dict(mode=mode,flip=flip,raw_sha=o['raw_sha'],initial=o['start']['initial'],axes=o['start']['axes'],restored=o['restored'],teacher_writes=sum(w['writes']for w in o['waves']),teacher_ticks=sum(w['ticks']for w in o['waves']),final_exact=sum(map(exact,o['speech']['final'].values()))))
   if len(owners)==2:r=pair_owner(owners);r.update(seed=6203,mode=mode,raw_sha=[o['raw_sha']for o in owners]);result['owners'].append(r)
  result['comparisons']=[]
  for mode in ('relative','sham'):
   for flip in (0,1):
    if (mode,flip)in all_owners and ('contrast',flip)in all_owners:
     result['comparisons'].append(dict(mode=mode,flip=flip,**compare_new(all_owners['contrast',flip],all_owners[mode,flip])))
  for flip in (0,1):
   if ('relative',flip)in all_owners and ('sham',flip)in all_owners:
    result['comparisons'].append(dict(mode='relative_vs_sham',flip=flip,**compare_new(all_owners['sham',flip],all_owners['relative',flip])))
  result['first_teacher_mechanism']=[x for f in (0,1) if (x:=first_teacher_mechanism(all_owners,f)) is not None]
  result['completed']=completed;result['all_initial_match']=len(completed)==6 and len({x['initial']for x in completed})==1 and all(x['axes']==completed[0]['axes']for x in completed)
 if z.new:
  by={x['mode']:x for x in result['owners']}
  sem={}
  for k,o in by.items():
   t=o['owners'];sem[k]=dict(exact_pairs=o['final']['summary']['exact_pair'],midpoint_exact=sum(x['mid_exact']for x in t),old_all_wrappers_exact=sum(x['old_both_wrappers_final_exact']for x in t),new_exact=sum(x['new_exact']for x in t),old_midpoint_lost=sum(len(x['old_lost'])for x in t),negative_true_immediate_eos=sum(v['ids']==[EOS]and v['finish']=='learned_eos'and v['first_event']for x in t for v in x['negative'].values()))
  g=dict(complete_matched_initializations=result['all_initial_match'],semantic=sem,original_improvement_gate=False,all_actual_teacher_tick_dose_match=False,all_actual_teacher_event_credit_dose_match=False,release=False)
  if set(by)=={'contrast','relative','sham'}:
   x=sem['relative'];g['relative_preserves_all_control_successes']=all(not r[b]['lost']for r in result['comparisons']if r['mode']in ('relative','relative_vs_sham')for b in ('mid','final','negative'))
   g['all_actual_teacher_tick_dose_match']=all(r['teacher']['exact_tick_dose']==120 for r in result['comparisons'])
   g['all_actual_teacher_event_credit_dose_match']=all(r['teacher']['same_event_count']==r['teacher']['same_credit_call_count']==r['teacher']['same_actual_credit_ticks']==120 for r in result['comparisons'])
   g['original_improvement_gate']=bool(g['complete_matched_initializations']and x['exact_pairs']>=8 and x['exact_pairs']>max(sem['contrast']['exact_pairs'],sem['sham']['exact_pairs'])and x['midpoint_exact']==8 and x['old_all_wrappers_exact']==16 and x['new_exact']==16 and x['negative_true_immediate_eos']==8 and x['old_midpoint_lost']==0 and g['relative_preserves_all_control_successes'])
  result['gate']=g
 z.out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
