"""Y571 source-free stock signed L1 transport calibration, no authority."""
from dataclasses import dataclass
from fractions import Fraction as F
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
GRID=(.25,.5,.75,1.,1.5,2.,3.,4.,8.)
Q=65536
MIN_OWNERS=8;MIN_PAIRS_OWNER=2;MIN_PAIRS_TOTAL=24
def need(c,msg):
 if not c:raise ValueError(msg)
def stamp(v):return dict(v,sha=digest(v))
def pin(s):return isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s)
def body(v):
 need(v['sha']==digest({k:x for k,x in v.items() if k!='sha'}),'receipt identity')
 return v
def pair(x):return (x.numerator,x.denominator)
def exact_l1(x):return sum((F(abs(float(v))) for v in x.ravel()),F(0))
def exact_vec_sum(x):return sum((F(float(v)) for v in x.ravel()),F(0))
def structural_norm(witness):
 """Effective signed block matrix F norm, combining duplicate indices.
 Only a structural norm, not current output or causal response."""
 idx=unpack(witness['indices']);w=unpack(witness['weights']);b=witness['block'];pre=witness['n_pre'];post=witness['n_post']
 need(b==32 and pre%32==post%32==0 and idx.dtype==np.int64 and idx.ndim==2 and idx.shape[0]==post//b and w.dtype==np.float32 and w.shape==idx.shape+(b,b) and np.all((idx>=0)&(idx<pre//b)),'actual signed connector layout')
 # Exact structural sum per duplicate tile in FP64 (reference proxy).
 # This is not a reconstruction of current connector.forward.
 blocks={}
 for r in range(idx.shape[0]):
  for j,c in enumerate(idx[r]):
   key=(r,int(c));blocks.setdefault(key,np.zeros((b,b),dtype=np.float64));blocks[key]+=w[r,j].astype(np.float64)
 norm=math.sqrt(math.fsum(float(np.sum(v*v,dtype=np.float64)) for v in blocks.values()))
 need(math.isfinite(norm),'finite structural norm')
 return norm
def distribute(logits,ids,T):
 """Positive Q16 softmax on candidate support, deterministic ties."""
 need(.25<=T<=8 and len(logits)==len(ids)>0 and len(set(ids))==len(ids) and all(math.isfinite(x) and -32<=x<=32 for x in logits),'finite prior candidate distribution')
 l=[x/T for x in logits];m=max(l);v=[F(math.exp(x-m)) for x in l];s=sum(v);n=len(v);q=[u*(Q-n)/s for u in v];base=[1+u.numerator//u.denominator for u in q]
 remain=Q-sum(base);need(0<=remain<n,'exact largest remainder')
 for i in sorted(range(n),key=lambda j:(-(q[j]-(base[j]-1)),ids[j]))[:remain]:base[i]+=1
 need(sum(base)==Q and min(base)>0,'exact positive represented share')
 return base
def prepare(owner,root,tick,target,edge_witnesses,events,scope_pin):
 """Does not accept any current output labels, chemistry, source identity
 or query semantics. Active receiver is already observed by native route."""
 need(type(owner) is int and pin(root) and pin(scope_pin) and type(tick) is int and tick>=1 and type(target) is int,'pre-only same current scope')
 need(len(edge_witnesses)==2 and len(events)==2,'complete configured observed incoming predecessor pair')
 rows=[]
 for w,payload in zip(edge_witnesses,events):
  eid=tuple(w['edge']);need(eid[1]==target and eid[0]!=target,'actual incoming edge')
  a=unpack(payload);n=w['n_pre'];need(a.shape==(1,n) and a.dtype==np.float32 and np.all((a==0)|(a==1)),'actual prior binary source event')
  k=int(np.count_nonzero(a));nf=structural_norm(w)
  rows.append(dict(edge=eid,spikes=k,population=n,norm=nf,input_sha=payload['sha'],structural_sha=digest([w['indices']['sha'],w['weights']['sha'],n,w['n_post'],w['block']]),logit_frob=math.log(math.sqrt(k/n)*nf) if k and nf>0 else None,logit_count=.5*math.log(k) if k and nf>0 else None))
 need(len({r['edge'] for r in rows})==2,'unique incoming edges')
 rows.sort(key=lambda r:r['edge'])
 return stamp(dict(kind='stock_before_connector_output',owner=owner,root=root,tick=tick,score_tick=tick-1,target=target,scope_pin=scope_pin,edges=rows,physical_authority=False))
def observe(pre,outputs,actual_sum):
 """Attach actual gain=1 stock edges only, exact signed L1. No candidate
 output, no observed winner selection in the predictor."""
 body(pre);need(pre['physical_authority'] is False and len(outputs)==2,'pre receipt')
 lookup={tuple(r['edge']):r for r in pre['edges']};need({tuple(r['edge']) for r in outputs}==set(lookup),'complete observed pair')
 measured=[];sum0=None
 for o in outputs:
  eid=tuple(o['edge']);r=lookup[eid];need(o['gain']==1. and o['input']['sha']==r['input_sha'] and o['tick']==[pre['tick']]*2,'same stock edge input/tick')
  a=unpack(o['raw']);b=unpack(o['delivered']);need(a.dtype==np.float32 and a.shape==(1,r['population']) and a.tobytes()==b.tobytes(),'actual unmodified signed output')
  v=exact_l1(a);need((r['spikes']>0 and r['norm']>0) or v==0,'zero structural/prior support cannot supply routed output')
  measured.append(dict(edge=eid,l1=pair(v),output_sha=o['raw']['sha']))
  sum0=a.copy() if sum0 is None else sum0+a
 need(np.array_equal(sum0,actual_sum),'ordered actual stock connector sum')
 total=sum((F(*r['l1']) for r in measured),F(0))
 # Cancellation of signed vectors, separately from transport L1 shares.
 # exact represented FP32 ordered sum, can be slightly above exact total
 # because rounding; no cancellation claim from negative residual.
 cancel=(total-exact_l1(sum0))/total if total else None
 measured.sort(key=lambda r:r['edge'])
 return stamp(dict(kind='observed_stock_signed_l1',pre_sha=pre['sha'],owner=pre['owner'],root=pre['root'],tick=pre['tick'],target=pre['target'],scope_pin=pre['scope_pin'],measures=measured,connector_sum_l1=pair(exact_l1(sum0)),cancellation=pair(cancel) if cancel is not None else None,physical_authority=False,causal_effect=False))
def label(pre,obs):
 body(pre);body(obs);need(obs['pre_sha']==pre['sha'] and all(obs[k]==pre[k] for k in ('owner','root','tick','target','scope_pin')) and pre['physical_authority'] is obs['physical_authority'] is False,'aligned original pre and stock evidence')
 ids=[tuple(r['edge']) for r in pre['edges']];need([tuple(r['edge']) for r in obs['measures']]==ids,'ordered original edge label')
 m=[F(*r['l1']) for r in obs['measures']];need(all(v>=0 for v in m),'nonnegative observed measures')
 return ids,m
def predictions(pre,T,method):
 body(pre);need(method in ('frob','count','uniform'),'fixed source-free prior')
 rows=pre['edges'];ids=[tuple(r['edge']) for r in rows];active=[i for i,r in enumerate(rows) if r['logit_frob'] is not None];p=[0]*len(rows)
 if active:
  q=distribute([0. if method=='uniform' else rows[i]['logit_'+method] for i in active],[ids[i] for i in active],T)
  for i,v in zip(active,q):p[i]=v
 return p
def metrics(rows,T,method):
 """Group means per owner, then owner mean. Includes complete zero/one
 cases separately; calibration loss only on two observed positive edges."""
 seen=set();owners={};all_zero=single=double=pred_positive=0;bad=0;cancel=[]
 for pre,obs in rows:
  ids,m=label(pre,obs);key=(pre['owner'],pre['root'],pre['tick'],pre['target']);need(key not in seen,'one stock observation per current group and target');seen.add(key)
  p=predictions(pre,T,method);n=sum(v>0 for v in m)
  all_zero+=n==0;single+=n==1;double+=n==2;pred_positive+=sum(v>0 for v in p)==2
  if obs['cancellation'] is not None:cancel.append(float(F(*obs['cancellation'])))
  if n!=2:continue
  if not all(p):bad+=1;continue
  y=[float(v/sum(m)) for v in m];pp=[v/Q for v in p]
  nll=-math.fsum(a*math.log(b) for a,b in zip(y,pp));entropy=-math.fsum(a*math.log(a) for a in y)
  mae=math.fsum(abs(a-b) for a,b in zip(y,pp))/2
  owners.setdefault(pre['owner'],[]).append((nll,nll-entropy,mae))
 av={str(k):dict(pairs=len(v),nll=math.fsum(x[0] for x in v)/len(v),kl=math.fsum(x[1] for x in v)/len(v),share_mae=math.fsum(x[2] for x in v)/len(v)) for k,v in sorted(owners.items())}
 avg={k: math.fsum(v[k] for v in av.values())/len(av) if av else None for k in ('nll','kl','share_mae')}
 return dict(groups=len(rows),all_zero=all_zero,single=single,double=double,predicted_two_positive=pred_positive,support_misses=bad,owners=av,owner_balanced=avg,cancellation_max=max(cancel,default=None),cancellation_mean=math.fsum(cancel)/len(cancel) if cancel else None)
def gate(rows,expected):
 expected=tuple(expected);need(len(set(expected))==len(expected),'unique preregistered owners')
 cnt={o:0 for o in expected};attempts={o:0 for o in expected};seen=set()
 for pre,obs in rows:
  ids,m=label(pre,obs);key=(pre['owner'],pre['root'],pre['tick'],pre['target']);need(pre['owner'] in cnt and key not in seen,'declared nonduplicate owner/group');seen.add(key);attempts[pre['owner']]+=1;cnt[pre['owner']]+=int(all(x>0 for x in m))
 # No cherry picking qualifying owners or silent removing missing attempts.
 success=len(expected)>=MIN_OWNERS and all(cnt[o]>=MIN_PAIRS_OWNER for o in expected) and sum(cnt.values())>=MIN_PAIRS_TOTAL
 return dict(admitted=success,owners=len(expected),pairs=cnt,attempts=attempts,total=sum(cnt.values()),minimum=dict(owners=MIN_OWNERS,pairs_per_owner=MIN_PAIRS_OWNER,total=MIN_PAIRS_TOTAL))
def fit_cal(cal,cal_owners):
 """Run and seal using CAL only; no HELD input or metadata."""
 cg=gate(cal,cal_owners);grid=[dict(T=t,metrics=metrics(cal,t,'frob')) for t in GRID]
 eligible=[r for r in grid if r['metrics']['owner_balanced']['nll'] is not None and r['metrics']['support_misses']==0]
 chosen=min(eligible,key=lambda r:(r['metrics']['owner_balanced']['nll'],abs(math.log(r['T'])),r['T']))['T'] if cg['admitted'] and eligible else None
 return stamp(dict(status='sealed_cal_observed_transport_only' if chosen is not None else 'calibration_refusal',temperature=chosen,cal_owners=list(cal_owners),cal_gate=cg,cal_grid_diagnostic=grid,cal_fixed={k:metrics(cal,1.,k) for k in ('uniform','count','frob')},original_rows_sha=digest(cal),physical_authority=False,causal_effect=False))
def verify_fit_cal(seal,cal,cal_owners):
 body(seal);need(digest(seal)==digest(fit_cal(cal,cal_owners)),'CAL seal replay from independent original records');return True
def evaluate_held(seal,held,held_owners):
 """Evaluate only fixed CAL seal on a distinct cohort. Never retune."""
 body(seal);need(not set(seal['cal_owners'])&set(held_owners) and seal['physical_authority'] is False,'owner-disjoint CAL and HELD cohorts')
 hg=gate(held,held_owners);chosen=seal['temperature'];need((chosen in GRID)==(seal['status']=='sealed_cal_observed_transport_only'),'sealed CAL temperature decision')
 hmetrics=metrics(held,chosen,'frob') if chosen is not None else None
 admitted=chosen is not None and hg['admitted'] and hmetrics['support_misses']==0
 return dict(status='observed_transport_only' if admitted else 'qualification_refusal',temperature=chosen if admitted else None,cal_only_selected_temperature=chosen,cal_gate=seal['cal_gate'],held_gate=hg,cal_grid_diagnostic=seal['cal_grid_diagnostic'],cal_fixed=seal['cal_fixed'],held_fixed={k:metrics(held,1.,k) for k in ('uniform','count','frob')},held_calibrated=hmetrics,cal_seal_sha=seal['sha'],physical_authority=False,causal_effect=False)
def calibrate(cal,held,cal_owners,held_owners):
 seal=fit_cal(cal,cal_owners);return evaluate_held(seal,held,held_owners)
