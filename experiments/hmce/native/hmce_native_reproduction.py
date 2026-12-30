#!/usr/bin/env python3
"""Reconstructed equivalent of H3 inline probe; not original byte-identical source."""
import sys, torch, itertools, math, time, resource, json, random
from pathlib import Path
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.spiking_language import SpikingLanguageLoop, without_prediction_credit, _PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256 as h
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
assert runtime_package_sha256(Path('.'))==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
assert sys.argv[1] in ('pilot','factorial','train')
torch.set_num_threads(1);torch.manual_seed(2961)
m=SparselyGatedCorticalMoE(2,32,64)
for c in m.columns:
 c.pyr.cfg.stochastic=False;c.pyr.cfg.c_m=.1;c.w_ff.w_slow.fill_(2.);c.w_ff.mask.fill_(True);c.w_ff.enable_block_sparse=False;c.dendrite.plateau.fill_(4.)
l=SpikingLanguageLoop(m,seed=2961);l.ensure_tokens(list(range(50257)))
def seal():return (m.export_state_dict(),l.export_state_dict(),torch.get_rng_state().clone())
def digest():return h({'moe':m.export_state_dict(),'sll':l.export_state_dict()})
def restore(s,expected):
 assert l not in _PREDICTIONS
 m.load_state_dict(s[0],remove_missing_attributes=True);l.load_state_dict(s[1],remove_missing_attributes=True);torch.set_rng_state(s[2]);assert digest()==expected
base=seal();base_digest=digest()
assert base_digest=='f5823e25562998eb9de7a3d1da7cf350e3d5ca3b9f836924344ce8497c5136e0'
MODES=('stock','A','B','C','sham')
events=list(itertools.product(range(2),repeat=4))
def vectors(e,pilot=False):
 r,c,t,q=e;timev=(.25,.75)[t];quality=(.5,1.)[q]
 gen=torch.Generator().manual_seed(c+1701)
 x=torch.zeros(64);x[:32]=2+torch.rand(32,generator=gen)*2;x=x/x.norm()*24
 a=torch.zeros(64);b=torch.zeros(64);a[32:36]=torch.tensor([timev,1-timev,quality,1-quality]);b[48+r]=1
 if not pilot:b[50+c]=1
 a=a/a.norm();b=b/b.norm();hy=(a+b)/math.sqrt(2);sham=torch.zeros(64);sham[32:]=hy[32:].roll(8)
 out={'stock':x}
 for key,d in [('A',a),('B',b),('C',hy),('sham',sham)]:
  out[key]=x*.9+d*(24*math.sqrt(1-.9**2 if pilot else .19))
  assert abs(float(out[key].norm())-24)<3e-6 and abs(float(torch.dot(out[key],x)/(24**2))-.9)<1e-6
 return out
def forward(x,training):
 out=[]
 for j in range(2):
  t=m.global_clock_tick+1
  if t==2:
   for c in m.columns:c.dendrite.plateau.zero_()
  o=m.step(x,route_lock_ids=[0,1],learn=False,organism_context=dict(tick=t,zone_atp=torch.ones(2),zone_ado=torch.zeros(2),p_release=1.,da_phasic=.2,is_sleep_tick=False,learning_enabled=training),capture_mesh_eligibility=True)
  out.append(o)
 o=out[-1];o.zone_event_frames=tuple(out[0].zone_event_frames)+tuple(o.zone_event_frames);return o
def observe(x,snapshot,expected):
 with without_prediction_credit(l):
  o=forward(x,False);scores=l.predict(o,l.token_ids);feat=l.last_features.clone();read=l.decoder_input(feat).clone()
  row=dict(eventful=bool(l.last_spike_nonzero),frames=len(o.zone_event_frames),mesh=sum(int((f.mesh_final_source>=0).sum()) for f in o.zone_event_frames),read_sha=h(read),score_sha=h(scores),winner=int(scores.argmax()),margin=float(scores.topk(2).values.diff().abs().item()))
 restore(snapshot,expected);return row,read,scores
def emit(v):print(json.dumps(v,allow_nan=False),flush=True)
t0=time.monotonic()
if sys.argv[1]=='pilot':
 panel=[(0,0,0,0),(1,0,1,1),(0,1,1,0),(1,1,0,1)]
 records={}
 for e in panel:
  x=vectors(e,True);records[e]={}
  for mode in MODES:
   v=observe(x[mode],base,base_digest);records[e][mode]=v;emit(dict(event=e,mode=mode,**v[0]))
  rr=observe(x['stock'],base,base_digest);old=records[e]['stock'];assert rr[0]==old[0] and torch.equal(rr[1],old[1]) and torch.equal(rr[2],old[2])
 for mode in MODES:
  for i,j in [(0,1),(2,3),(0,2),(1,3)]:
   a,b=records[panel[i]][mode],records[panel[j]][mode]
   emit(dict(mode=mode,pair=[i,j],read_l2=float((a[1]-b[1]).norm()),max_score_delta=float((a[2]-b[2]).abs().max()),winner_changed=a[0]['winner']!=b[0]['winner']))
elif sys.argv[1]=='factorial':
 for mode in MODES:
  r={e:observe(vectors(e)[mode],base,base_digest) for e in events}
  assert all(v[0]['eventful'] and v[0]['frames']==2 for v in r.values())
  stats={}
  for axis in range(4):
   pairs=[]
   for e in events:
    if e[axis]:continue
    f=list(e);f[axis]=1;f=tuple(f);a,b=r[e],r[f]
    pairs.append((float((a[1]-b[1]).norm()),float((a[2]-b[2]).abs().max()),int(a[0]['winner']!=b[0]['winner'])))
   stats[axis]=dict(read_min=min(x[0] for x in pairs),read_mean=sum(x[0] for x in pairs)/len(pairs),read_max=max(x[0] for x in pairs),score_max=max(x[1] for x in pairs),winner_changes=sum(x[2] for x in pairs),aliases=sum(x[0]==0 for x in pairs))
  emit(dict(mode=mode,rows=len(r),mesh_min=min(v[0]['mesh'] for v in r.values()),stats_role_context_time_quality=stats,raw_rows=[dict(event=e,**v[0]) for e,v in r.items()]))
else:
 train=[e for e in events if e[2]==e[3]];held=[e for e in events if e[2]!=e[3]];random.Random(2961).shuffle(train)
 targets=(101,102,103,104)
 def target(e):return targets[e[0]*2+e[1]]
 def score(o,e):
  scores=l.predict(o,l.token_ids);s=scores[target(e)]
  return dict(e=e,target=target(e),winner=int(scores.argmax()),rank=int((scores>s).sum())+1,margin=float(s-scores[torch.arange(50257)!=target(e)].max()),eventful=bool(l.last_spike_nonzero),score_sha=h(scores),read_sha=h(l.decoder_input(l.last_features)))
 emit(dict(train=train,held=held))
 for mode in MODES:
  restore(base,base_digest);learn_rows=[]
  for e in train:
   o=forward(vectors(e)[mode],True);r=score(o,e);assert l in _PREDICTIONS
   result=l.learn(o,target(e),l.token_ids);assert l not in _PREDICTIONS and getattr(o,'_credit_used',False)
   r.update(updated=result['updated'],status=result['loss_status'],loss=result['loss'],mesh_credit_ticks=result.get('mesh_credit_event_ticks',0));learn_rows.append(r)
  post=seal();post_digest=digest();out=[]
  for split,es in [('train',train),('held',held)]:
   for e in es:
    with without_prediction_credit(l):o=forward(vectors(e)[mode],False);r=score(o,e)
    restore(post,post_digest);r['split']=split;out.append(r)
  emit(dict(mode=mode,train_updates=sum(r['updated']for r in learn_rows),train_eventful=sum(r['eventful']for r in learn_rows),actual_training_ticks=int(m.global_clock_tick),eval_eventful=sum(r['eventful']for r in out),train_correct=sum(r['eventful']and r['winner']==r['target']for r in out if r['split']=='train'),held_correct=sum(r['eventful']and r['winner']==r['target']for r in out if r['split']=='held'),post_owner=post_digest,train_rows=learn_rows,eval_rows=out))
  del post;restore(base,base_digest)
  assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<1400000
emit(dict(terminal='COMPLETE',owner=base_digest,wall_s=time.monotonic()-t0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
