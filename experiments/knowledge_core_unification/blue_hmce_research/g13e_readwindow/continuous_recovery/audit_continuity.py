"""Independent actual continuity rewalk; no native owner and no forced target."""
import argparse,collections,hashlib,json,base64,struct
from pathlib import Path
from continuity_reference import ContinuityReference,CONTROL_NAMES
from audit_readwindow import panel as audit_panel,pair as cap_pair
from run_continuity import PLANS
PLAN_NAMES=tuple(p.name for p in PLANS)
def require(v,why):
 if not v:raise RuntimeError(why)
def physical(r):
 return {z['tick']:z for z in r['events']if z['stage']=='physical'and not z['prep']}
def spike_count(z):
 t=z['spikes'];b=base64.b64decode(t['b64'],validate=True)
 require(hashlib.sha256(b).hexdigest()==t['sha256'] and t['dtype']=='float32','actual raw spikes hash')
 return sum(v!=0 for v, in struct.iter_unpack('<f',b))
def verify_receipts(r,p,expected_gate):
 frames=physical(r);wr=r['actual_window_policy'];require(len(wr)==len(r['receipts']),'one physical policy row per actual read')
 for row,q in zip(wr,r['receipts']):
  require(row['arm_plan']==p.name and row['policy']==p.base.name and row['cap']==2 and row['physical_ticks']==len(q['frame_ticks']),'actual underlying fixed cap and explicit named arm')
  c=row['continuity_receipt']
  if p.carry is None:require(c is None,'unwrapped native contiguous scope');continue
  require(c['carry'] is p.carry and c['physical_ticks']==row['physical_ticks']and c['window_ticks']==[1]*row['actual_windows'] and len(c['actual_ticks'])==len(q['frame_ticks']),'actual continuity receipt per decision')
  if p.carry:require(row['control_gate']==expected_gate and expected_gate['all_historical_control_observations_exact'],'actual carry after exact historical controls')
  else:require('control_gate'not in row,'no carry control unchanged')
  for i,t in enumerate(c['actual_ticks']):
   f=frames[t['tick']]
   require(t['tick']==q['frame_ticks'][i] and t['actual_active_route']==f['active'] and t['token_onset']==(i==0),'actual frame route and unique onset join')
   if i==0:require(not t['carried']and t['native_requested_route'] is None and t['applied_route']is None and t['native_auto_lock_phase']=='awake','no carry on first physical onset')
   if t['phase_before']==t['phase_after']=='awake':
    require(t['origin_route']==c['actual_ticks'][0]['actual_active_route'],'actual first observed endogenous route')
   if t['carried']:
    require(p.carry and i>=c['window_ticks'][0] and t['native_requested_route']is None and not t['token_onset']and t['native_auto_lock_phase']=='awake' and t['phase_before']=='awake' and t['applied_route']==c['origin_route'],'only actual prior awake route in recovery, no external route')
    if t['phase_after']=='awake':require(t['actual_active_route']==t['applied_route'] and not t['transition_invalidates_carry'],'awake carried route actual frame')
    else:require(t['transition_invalidates_carry'],'native transition guard receipt')
   else:require(t['applied_route']==t['native_requested_route'],'unchanged native route')
  if p.carry and len(c['actual_ticks'])==2 and all(t['phase_before']==t['phase_after']=='awake'for t in c['actual_ticks']):
   require(c['actual_ticks'][1]['carried'],'real two-window awake path carries endogenous route')
 return True
def audit(path,prior,window_prior):
 ref=ContinuityReference(prior,window_prior);cases={};checkpoint=None;terminal=None;restored=None;ends={};panels=collections.defaultdict(dict);raw_panels=collections.defaultdict(dict);hashraw=hashlib.sha256()
 for l in Path(path).open('rb'):
  hashraw.update(l);r=json.loads(l);ref.observe(r);s=r['stage']
  if s=='start':cases={x['key']:x for x in r['cases']}
  elif s=='read_window_checkpoint':
   checkpoint=r;exp=ref.result(r['W'],r['tick'],r['current_trained_owner']);require(all(r[k]==v for k,v in exp.items()),'independent exact historical source/teacher parity')
  elif s=='panel'and r.get('arm') in ('ordered_natural',*PLAN_NAMES):
   n=r['arm'];require(r['key']not in panels[n],'one fixed panel case per arm')
   if n=='ordered_natural':z=audit_panel(r,cases[r['key']])
   else:
    p=next(x for x in PLANS if x.name==n)
    z=audit_panel(dict(r,window_policy=p.base.name),cases[r['key']]);verify_receipts(r,p,ref.control_result())
   if checkpoint:require(z['owner']==checkpoint['current_trained_owner']and z['W']==checkpoint['W'],'same actual trained owner/W after read')
   panels[n][r['key']]=z;raw_panels[n][r['key']]=r
  elif s=='read_window_arm_terminal':ends[r['policy']]=r
  elif s=='arm_restored':restored=r
  elif s=='terminal':terminal=r
 out=dict(raw_sha256=hashraw.hexdigest(),terminal=terminal,checkpoint=checkpoint,control_gate=ref.control_result(),panels={k:dict(n=len(v),exact=sum(z['exact']for z in v.values()),first_eventful=sum(z['first_eventful']for z in v.values()),first_ticks=sum(z['first_read_ticks']for z in v.values()),immediate_eos=sum(z['immediate_eos']for z in v.values()),source_route=sum(z['source_route']for z in v.values()))for k,v in panels.items()},paired=[])
 if terminal and terminal['status']=='READ_WINDOW_DIAGNOSTIC_COMPLETE':
  require(not terminal['release_permitted'] and checkpoint['all_observed_receipts_exact'] and out['control_gate']['all_historical_control_observations_exact']and len(panels)==4 and all(len(z)==24 for z in panels.values())and len(ends)==3 and restored is not None,'complete exact control-qualified three arm study')
  for p in PLANS:
   d=ends[p.name];z=panels[p.name]
   require(d['owner']==checkpoint['current_trained_owner'] and d['W']==checkpoint['W'] and d['rng']==checkpoint['actual_owner_rng'] and d['tick']==checkpoint['tick'] and d['exact']==sum(q['exact']for q in z.values()),'actual current trained owner/RNG/clock terminal')
  for left,right in [('fixed_1plus1','fixed_1plus1_carry'),('fixed_1plus1_carry','fixed_2plus0'),('fixed_1plus1','fixed_2plus0')]:
   a,b=raw_panels[left],raw_panels[right];require(set(a)==set(b),'exact paired sources')
   field_match=collections.Counter();spikes=collections.defaultdict(collections.Counter);same2=0;first=0;scores=0;qualified_carry=0
   for k,x in a.items():
    y=b[k];px=list(physical(x).values());py=list(physical(y).values())
    if px and py:first+=px[0]==py[0]
    scores+= x['ranks'][0]['score_f32_sha256']==y['ranks'][0]['score_f32_sha256']
    if len(px)>=2 and len(py)>=2 and len(x['receipts'][0]['frame_ticks'])==len(y['receipts'][0]['frame_ticks'])==2:
     same2+=1
     for f in px[1]:field_match[f]+=px[1][f]==py[1][f]
     spikes['left'][spike_count(px[1])]+=1;spikes['right'][spike_count(py[1])]+=1
     if right=='fixed_1plus1_carry':qualified_carry+=int(y['actual_window_policy'][0]['continuity_receipt']['actual_ticks'][1]['carried']and y['actual_window_policy'][0]['continuity_receipt']['actual_ticks'][1]['phase_after']=='awake')
     if left=='fixed_1plus1_carry':qualified_carry+=int(x['actual_window_policy'][0]['continuity_receipt']['actual_ticks'][1]['carried']and x['actual_window_policy'][0]['continuity_receipt']['actual_ticks'][1]['phase_after']=='awake')
   pair=cap_pair(left+' vs '+right,panels[left],panels[right],2)
   pair.update(first_actual_physical_frame_exact=first,first_full_score_exact=scores,actually_matched_two_tick_first_reads=same2,second_physical_fields_equal=dict(field_match),second_spike_counts={k:dict(v)for k,v in spikes.items()},qualified_endogenous_carry_on_second_tick=qualified_carry)
   out['paired'].append(pair)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--prior',required=True,type=Path);p.add_argument('--window-prior',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 d=audit(a.raw,a.prior,a.window_prior);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print(d['panels'],d['control_gate'])
