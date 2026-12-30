"""Independent native full-score/read-window forensic and paired cap audit."""
import argparse,base64,collections,hashlib,json,math
from pathlib import Path
import numpy as np
from prior_ordered_reference import Reference,h,without_caller
from read_window_scope import POLICIES
def req(v,m):
 if not v:raise RuntimeError(m)
def prep_digest(r):
 events=without_caller([z for z in r['events']if z['stage']=='physical'and z['prep']])
 selected=[z for z in r['chronology']if z['stage'] in ('chronology_clause_cleanup','chronology_selected','chronology_canonical','chronology_prepared','chronology_actual_prep_step')]
 selected += [z for z in r['chronology']if z['stage']=='chronology_decoder'][:1]
 return h(dict(events=events,selected=selected,prep_options=r['prep_options'],filter=r['filter']))
def panel(r,case):
 want=r['expected'];a=r['actual'];rr=r['receipts'];ranks=r['ranks']
 req(len(rr)==len(ranks)>0 and want==list(case['response_ids'])+[50256] and r['exact']==(a['decision_ids']==want and a['learned_eos'] and a['eventless_decisions']==0 and a['observed_output'].strip()==case['response']),'actual exact output EOS and source surface')
 for q,rank in zip(rr,ranks):
  b=base64.b64decode(rank['score_f32_b64'],validate=True);v=np.frombuffer(b,dtype='<f4')
  req(len(v)==50257 and np.isfinite(v).all() and hashlib.sha256(b).hexdigest()==rank['score_f32_sha256'] and q['vocabulary']==50257,'actual full native score bytes')
  if q['eventful']:req(int(v.argmax())==rank['winner']==q['argmax'],'actual native full winner')
 phys=[z['tick']for z in r['events']if z['stage']=='physical'];req(len(phys)==a['physical_ticks']and phys==list(range(phys[0],phys[-1]+1)),'complete actual full physical clocks')
 wpol=r.get('window_policy')
 if wpol:
  p=next(x for x in POLICIES if x.name==wpol)
  req(r['inside_read_W']==r['W_after'] and len(r['actual_window_policy'])==len(rr) and r['window_cap']==p.cap,'actual inside-read W unchanged and fixed policy receipt')
  for row,q in zip(r['actual_window_policy'],rr):
   req(row['physical_ticks']==sum(z['actual_ticks']for z in q['windows']) and row['decoder_frames']==q['frame_ticks']==q['physical_frame_ticks'] and row['physical_ticks']<=p.cap and row['actual_windows']==len(q['windows']) and all(z['actual_ticks']==p.dwell for z in q['windows']),'actual full fixed-budget physical/decoder frame equality')
   req(len(row['allocation_receipts'])==row['actual_windows'] and all(z['actual_native_report']['allocated_ticks']==z['actual_native_report']['min_ticks']==z['actual_native_report']['max_ticks']==p.dwell for z in row['allocation_receipts']),'actual native allocator receipts')
   req(row['budget_filled']==(row['physical_ticks']==p.cap),'actual cap vs realized duration')
 return dict(exact=r['exact'],first_eventful=rr[0]['eventful'],winner=ranks[0].get('winner'),expected=want[0],eos=a['learned_eos'],immediate_eos=a['immediate_eos'],full_physical_ticks=a['physical_ticks'],first_read_ticks=sum(z['actual_ticks']for z in rr[0]['windows']),first_windows=[z['actual_ticks']for z in rr[0]['windows']],source_route=r['read_route_proof']['qualified'],prep_sha=prep_digest(r),W=r['W_after'],owner=r['owner_after'])
def pair(label,left,right,cap):
 req(set(left)==set(right),'complete pair same fixed source panel')
 same=[k for k in left if left[k]['first_read_ticks']==right[k]['first_read_ticks']]
 matched_cap=[k for k in same if left[k]['first_read_ticks']==cap]
 def stats(xs):
  return {a:dict(n=len(xs),eventful=sum(q[k]['first_eventful']for k in xs),exact=sum(q[k]['exact']for k in xs),eos=sum(q[k]['eos']for k in xs),immediate_eos=sum(q[k]['immediate_eos']for k in xs),first_ticks=sum(q[k]['first_read_ticks']for k in xs),full_ticks=sum(q[k]['full_physical_ticks']for k in xs))for a,q in (('left',left),('right',right))}
 return dict(pair=label,cap=cap,all_fixed_sources=stats(list(left)),actual_first_tick_matched_descriptive_subset=stats(same),actual_cap_filled_descriptive_subset=stats(matched_cap),source_prep_exact=sum(left[k]['prep_sha']==right[k]['prep_sha']for k in left),source_route_both=sum(left[k]['source_route']and right[k]['source_route']for k in left),no_posthoc_selection_for_primary=True)
def audit(path,prior):
 ref=Reference(prior);start=checkpoint=terminal=None;cases={};panels=collections.defaultdict(dict);ends={};post_rollback=None
 for l in Path(path).open():
  try:r=json.loads(l)
  except json.JSONDecodeError:break
  ref.observe(r);stage=r['stage']
  if stage=='start':start=r;cases={c['key']:c for c in r['cases']}
  elif stage=='read_window_checkpoint':
   checkpoint=r
   exp=ref.result(r['W'],r['tick'],r['current_trained_owner'])
   req(all(r[k]==v for k,v in exp.items()),'independent observed teacher/source/score parity')
  elif stage=='panel' and r['arm']in ('ordered_natural',*[p.name for p in POLICIES]):
   z=panel(r,cases[r['key']]);req(r['key'] not in panels[r['arm']],'one fixed source panel observation')
   if checkpoint:req(z['owner']==checkpoint['current_trained_owner']and z['W']==checkpoint['W'],'same actual current trained owner/W after read')
   panels[r['arm']][r['key']]=z
  elif stage=='read_window_arm_terminal':ends[r['policy']]=r
  elif stage=='arm_restored':post_rollback=r
  elif stage=='terminal':terminal=r
 out=dict(terminal=terminal,checkpoint=checkpoint,panels={k:dict(n=len(v),exact=sum(z['exact']for z in v.values()),first_eventful=sum(z['first_eventful']for z in v.values()),first_ticks=sum(z['first_read_ticks']for z in v.values()),immediate_eos=sum(z['immediate_eos']for z in v.values()),source_route=sum(z['source_route']for z in v.values()))for k,v in panels.items()},paired=[])
 if terminal and terminal['status']=='READ_WINDOW_DIAGNOSTIC_COMPLETE':
  req(checkpoint['all_observed_receipts_exact']and len(panels['ordered_natural'])==24 and all(len(panels[p.name])==24 for p in POLICIES)and len(ends)==4 and post_rollback is not None and all(z['owner']==checkpoint['current_trained_owner'] and z['W']==checkpoint['W']for z in panels['ordered_natural'].values()),'complete actual fixed source cap study')
  for p in POLICIES:
   d=ends[p.name];z=panels[p.name]
   req(d['owner']==checkpoint['current_trained_owner'] and d['W']==checkpoint['W'] and d['rng']==checkpoint['actual_owner_rng'] and d['tick']==checkpoint['tick'] and d['exact']==sum(q['exact']for q in z.values())and d['first_eventful']==sum(q['first_eventful']for q in z.values()),'actual complete trained owner/RNG/clock restoration')
  out['paired']=[pair('1+1 vs 2+0',panels['fixed_1plus1'],panels['fixed_2plus0'],2),pair('2+2 vs 4+0',panels['fixed_2plus2'],panels['fixed_4plus0'],4)]
  out['source_prep_parity_vs_stock']={p.name:sum(z['prep_sha']==panels['ordered_natural'][k]['prep_sha']for k,z in panels[p.name].items())for p in POLICIES}
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=audit(a.raw,a.prior);a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print(d['terminal'],d['panels'])
