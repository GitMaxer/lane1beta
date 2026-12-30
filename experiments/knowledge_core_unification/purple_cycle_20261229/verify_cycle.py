"""Detached, stdlib-only verification of the committed scalar cycle.
Not a replacement for native reproduction or a release authorizer.
"""
from pathlib import Path
import argparse,hashlib,json,re
HERE=Path(__file__).resolve().parent
COUNTERS=('physical_ticks','sll_updates','native_free_calls')
EXPECTED=set(range(4,18))
def req(condition,message):
 if not condition:raise ValueError(message)
def read_manifest(path):return json.loads(Path(path).read_text())
def arm_counts(z):
 if 'A' in z and 'B'in z:u=z['A']['updates']+z['B']['updates']
 elif 'A_updates'in z:u=z['A_updates']+z['B_updates']
 else:u=z['updates']
 return z['ticks'],u,z['native_free_calls']if 'native_free_calls'in z else z['free_calls']
def verified_scalar(root,m):
 req(m['production_release'] is False,'no release authority')
 req(m['branch']=='multidimensional-purple'and m['vocab']==50257,'scope or vocabulary changed')
 req(set(f['wave']for f in m['files'])==EXPECTED and len(m['files'])==15,'missing/duplicate wave summaries')
 req(len({f['path']for f in m['files']})==15,'duplicate summary path')
 out={}
 totals={k:0 for k in COUNTERS}
 for f in m['files']:
  n=f['wave'];base=f'purple_context_v{n}/'
  permitted={base+'summary.json'}|({base+'window_summary.json'}if n==4 else set())
  req(f['path']in permitted,'unapproved artifact path')
  req(re.fullmatch('[a-f0-9]{40}',f['commit'])is not None,'invalid commit pin')
  p=Path(root)/f['path'];data=p.read_bytes()
  req(hashlib.sha256(data).hexdigest()==f['sha256'],'scalar summary hash mismatch: '+f['path'])
  d=json.loads(data);req(d.get('release',d.get('released'))is False,'summary requests release')
  arms=d['arms']if 'arms'in d else[d['result']]
  nums=list(map(sum,zip(*(arm_counts(z)for z in arms))))
  for k,v in zip(COUNTERS,nums):
   req(type(v)is int and v>=0 and d[k]==v==f[k],f['path']+': counter mismatch '+k)
   totals[k]+=v
  out[n if f['path'].endswith('/summary.json')else'4b']=d
 for k,v in totals.items():req(m['total'][k]==v,'cycle total mismatch '+k)
 req(set(map(int,m['test_counts']))==EXPECTED and sum(m['test_counts'].values())==m['total']['focused_tests'],'test count mismatch')
 req(m['total']['waves']==14 and m['total']['summary_files']==15,'wave accounting')
 return out,totals
def arm(d,seed,mode):
 z=[x for x in d['arms']if x['seed']==seed and x['mode']==mode];req(len(z)==1,'arm cardinality');return z[0]
def exact(z,panel):return z['panels'][panel]['exact']
def evaluate(out):
 # Conservative integration gates derived from the exact published scalar
 # files, never from source cosine or a teacher-forced loss alone.
 bin_center=sum(exact(arm(out[7],s,'center'),'A4')for s in (4091,4093))
 bin_raw=sum(exact(arm(out[7],s,'raw'),'A4')for s in (4091,4093))
 bin_sham=sum(exact(arm(out[7],s,'sham'),'A4')for s in (4091,4093))
 tri_raw=sum(exact(arm(out[9],s,'raw'),'A4')for s in (4111,4113))+sum(exact(arm(out[12],s,'raw'),'A4')for s in (4131,4133))
 tri_center=sum(exact(arm(out[9],s,'center'),'A4')for s in (4111,4113))+sum(exact(arm(out[12],s,'center'),'A4')for s in (4131,4133))
 hard=arm(out[8],4103,'hard');dose=arm(out[8],4103,'dose')
 enrolled=sum(x['registration_equality']['scores']for x in out[10]['arms'])
 old_preserved=sum(x['policy_equality']['scores']for x in out[10]['arms']if x['mode']!='recenter')
 recenter_equal=sum(x['policy_equality']['scores']for x in out[10]['arms']if x['mode']=='recenter')
 inverse_unseen=sum(x['panels']['R6']['reverse_untrained_combo']['exact']for x in out[11]['arms']if x['mode']=='paired')
 inverse_direct=sum(x['panels']['R6']['reverse_trained_context']['exact']for x in out[11]['arms']if x['mode']=='paired')
 recovery=out[13]['result'];leaf=out[16]['result'];profile=out[14]['result']
 old_cache_safe=sum(x['scores']for x in profile['old_equality'].values())
 rec0=sum(exact(x,'A4')for x in out[17]['arms']if x['mode']=='center');rec1=sum(exact(x,'A4_recover')for x in out[17]['arms']if x['mode']=='center')
 req((bin_center,bin_raw,bin_sham)==(8,4,4),'binary claim changed')
 req((tri_raw,tri_center)==(11,8),'three-context descriptive count changed')
 req((enrolled,old_preserved,recenter_equal,old_cache_safe)==(24,16,0,16),'prelearning invariance claim changed')
 req((inverse_direct,inverse_unseen)==(4,0),'reverse inference claim changed')
 req((exact(hard,'A_after_B2'),exact(hard,'A_after_B8'),exact(hard,'B8'),exact(dose,'A_after_B8'),exact(dose,'B8'))==(0,4,2,0,2),'continual learning claim changed')
 req((exact(recovery,'Bbody_AW_A'),exact(recovery,'Abody_BW_A'),exact(recovery,'Bbody_recover_A'))==(0,4,4),'availability claim changed')
 req((exact(leaf,'metabolic_A'),exact(leaf,'membrane_A'),exact(leaf,'all_A'))==(2,2,2),'leaf-state claim changed')
 req((rec0,rec1)==(2,4),'three-context recovery claim changed')
 return dict(
  production_release=False,
  binary_contrast=dict(center=bin_center,raw=bin_raw,angle_sham=bin_sham,n=8,decision='bounded experimental candidate only'),
  three_context_contrast=dict(raw=tri_raw,center=tri_center,n=24,decision='reject universal center or whitening promotion'),
  hard_credit=dict(independent_A_gate_seeds=1,total_seeds=2,transient_old_exact=0,final_old_exact=4,final_new_exact=2,control_old_exact=0,decision='retain candidate; continuous availability required'),
  address_invariance=dict(registration_equal=enrolled,frozen_policy_equal=old_preserved,recenter_equal=recenter_equal,cache_enrollment_equal=old_cache_safe,decision='freeze existing coordinate frame; distinguish cache mutations'),
  reciprocal=dict(direct_trained=4,untrained_inverse=0,n=4,decision='requires native witnessed fact-trace qualification'),
  event_availability=dict(prior_W_on_B_body=0,prior_tick_roots_with_B_W=4,native_recovery_B_body=4,n=4,center_three_context_baseline=rec0,center_three_context_recovery=rec1,decision='qualify bounded event-specific native recovery; no state reset'),
  leaf_state=dict(metabolic=2,membrane=2,combined=2,n=4,decision='coupled physical states; no single leaf reset'),
  required_next=('prospective mixed-length STOP/CONTINUE, multi-context and reciprocal corpus; actual shared fact trace on/withheld, matched native credit and recovery; verify registration invariants and physical latency; GPU parity only after CPU gate'))
def verify_test_log(path,manifest):
 data=Path(path).read_bytes()
 req(hashlib.sha256(data).hexdigest()==manifest['serial_test_log_sha256'],'serial test log hash mismatch')
 lines=data.decode().splitlines();counts={};oks={};runs={};n=None
 for line in lines:
  m=re.fullmatch(r'=== P(\d+) ===',line)
  if m:
   n=int(m.group(1));req(n in EXPECTED and n not in counts,'test wave invalid');counts[n]=0;oks[n]=runs[n]=0;continue
  if n is None:continue
  m=re.fullmatch(r'Ran (\d+) tests? in .+',line)
  if m:counts[n]+=int(m.group(1));runs[n]+=1
  if line=='OK':oks[n]+=1
  req(not line.startswith(('FAILED','ERROR:','FAIL:','OK (skipped=')),'unsuccessful serial focused suite')
 req(counts=={int(k):v for k,v in manifest['test_counts'].items()},'serial wave test counts changed')
 req(all(oks[n]==runs[n]and runs[n]>0 for n in EXPECTED),'missing successful test receipt')
 return sum(counts.values())
def verify(root,manifest):
 out,totals=verified_scalar(root,manifest)
 return dict(status='SCALAR_RECEIPTS_VERIFIED_NOT_RELEASED',totals=totals,focused_tests=manifest['total']['focused_tests'],gates=evaluate(out))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=HERE.parent);p.add_argument('--manifest',type=Path,default=HERE/'CYCLE_MANIFEST.json');p.add_argument('--test-log',type=Path,default=HERE/'serial_tests.log');p.add_argument('--out',type=Path);a=p.parse_args()
 m=read_manifest(a.manifest);z=verify(a.root,m);z['serial_focused_tests_verified']=verify_test_log(a.test_log,m);s=json.dumps(z,indent=2,sort_keys=True)+'\n'
 if a.out:a.out.write_text(s)
 print(s,end='')
