"""Actual native conditional-context learning, same BPE prompt different ACh context."""
import argparse,dataclasses,functools,json,random,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.cognition.language import query_preparation as qp
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2203,2213),required=True);p.add_argument('--arm',choices=('neutral','sham','transition'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
# Same fixed reciprocal transfer panel as Stage45/58, but source-only transition cue.
from ziwago.cognition.language.parts.readout_math import ReadoutMath

def mix_code(key,j):return int.from_bytes(hashlib.blake2b(str(key).encode('ascii')+bytes([j]),digest_size=8,person=b'CA3-address-v1').digest(),'little')%2048
def address(token_ids,normalize=True):
 seq=list(map(int,token_ids));unique={}
 for i,t in enumerate(seq):
  if t not in unique:unique[t]=(seq[i-1]if i else -1,seq[i+1]if i+1<len(seq)else -2)
 out=torch.zeros(2048,dtype=torch.float32);used=set()
 for t in sorted(unique):
  prev,nxt=unique[t]
  for j,key in enumerate((t,(t,prev),(t,nxt))):
   if len(used)==2048:break
   b=mix_code(key,j)
   while b in used:b=(b+1)%2048
   used.add(b)
 out[list(used)]=1.
 return torch.nn.functional.normalize(out+1e-8,p=2,dim=0)if normalize else out
ReadoutMath.compute_cortical_sdr2048=staticmethod(address)
names,objs,cal={2203:(('Alice','Bob'),('book','pen'),'folder'),2213:(('David','Mary'),('lamp','bowl'),'coin')}[a.seed]
cases=[]
def event(lhs,rhs,obj):return f'{lhs} handed {rhs} the {obj} and {rhs} handed {lhs} the {obj}.'
for i,obj in enumerate(objs):
 split='train'if i==0 else 'heldout'
 for ask in (0,1):
  order='first'if ask==0 else 'last'
  for ass in (0,1):
   lhs,rhs=names if ass==0 else names[::-1]
   answer=(rhs,lhs)[ask];target=c.encode_text(answer);assert len(target)==1
   prefix=event(lhs,rhs,obj)+' '
   cases.append(Case(f'A-{split}-{i}-{ask}-{answer}','A',split,'primary',prefix+f'Who received the {obj} {order}?',target[0],answer,f'A-{split}-{i}-{ask}',ass,ask))
   cases.append(Case(f'B-heldout-{i}-{ask}-{answer}','B','heldout','paraphrase',prefix+f'Who was the {order} receiver of the {obj}?',target[0],answer,f'B-heldout-{i}-{ask}',ass,ask))
cases.sort(key=lambda x:(x.family!='A',x.split!='train',x.pair,x.color));assert len(cases)==16
train=[z for z in cases if z.split=='train'];assert len(train)==4
# Exact source-only changing sites, with separate calibration object and no heldout prompts.
cal_events=[c.encode_text(event(*(names if ass==0 else names[::-1]),obj))for obj in (objs[0],cal)for ass in (0,1)]
nr=len(cal_events[0]);assert all(len(x)==nr for x in cal_events)
ref=[col[0]if len(set(col))==1 else None for col in zip(*cal_events)];slots=[i for i,t in enumerate(ref)if t is None]
actors=sorted(set.intersection(*[{i for i,(l,r)in enumerate(zip(cal_events[j],cal_events[j+1]))if l!=r}for j in (0,2)]));assert len(actors)==4 and set(actors)<=set(slots)
# Two source events share learned actor exchange sites, not a decoder target selector.
assert actors==sorted(actors) and actors[1]<actors[2]
question_diffs=[]
for ass in (0,1):
 rr=sorted([z for z in train if z.assignment==ass],key=lambda z:z.role);assert len(rr)==2
 x,y=[c.encode_text(z.prompt)for z in rr];assert x[:nr]==y[:nr] and x[:nr]==cal_events[ass] and len(x)==len(y)
 diff=[(l,r)for l,r in zip(x[nr:],y[nr:])if l!=r];assert len(diff)==1;question_diffs.append(diff[0])
assert question_diffs[0]==question_diffs[1];qfirst,qlast=question_diffs[0];assert qfirst!=qlast
source_fit={'reference':ref,'variable_sites':slots,'actor_sites':actors,'calibration_events':cal_events,'ordinal_source_ids':[qfirst,qlast],'train_ids':[c.encode_text(z.prompt)for z in train]}
mods=[];preps=[];native_prepare=c._prepare_language_query
@functools.wraps(native_prepare)
def prepare(prompt,q,*args,**kw):
 kw['query_preparation_mode']='consistent';out=native_prepare(prompt,q,*args,**kw)
 preps.append({'raw_sha':sha(q),'chosen_sha':sha(out[0]),'poles':[sha(v)for v in out[1]],'clock':int(c.chemistry.tick)})
 return out
c._prepare_language_query=prepare
original_residual=qp.prepare_ordered_residual_input
@functools.wraps(original_residual)
def colored(core,prompt,native,**kw):
 raw,r=original_residual(core,prompt,native,**kw);seq=r['sensory_ids'];support=len(seq)>nr and all(t is None or t==seq[i]for i,t in enumerate(ref))
 ords=[t for t in seq[nr:]if t in (qfirst,qlast)];support=support and len(ords)==1
 q=0.;transition=None
 if support:
  vs=[normalize(core.get_vec64(seq[i]).to(raw),dim=0)for i in slots];content=normalize(torch.stack(vs).sum(0),dim=0)
  u,v,w,z=[normalize(core.get_vec64(seq[i]).to(raw),dim=0)for i in actors]
  d0=u-v;d1=w-z;support=bool(d0.norm()>1e-6 and d1.norm()>1e-6)
  if support:
   delta=normalize(d0,dim=0)-normalize(d1,dim=0);support=bool(delta.norm()>1e-6 and content.norm()>1e-6)
  if support:
   transition=normalize(delta,dim=0);q=(.5 if ords[0]==qfirst else -.5)if a.arm=='transition'else .5 if a.arm=='sham'else 0.
   rel=normalize(content+q*transition,dim=0);out=normalize(raw+.5*rel,dim=0)
  else:out=raw
 else:out=raw
 r['ordered_input']=out.detach().cpu().numpy().copy()
 mods.append({'supported':bool(support),'q':q,'raw_sha':sha(raw),'new_sha':sha(out),'transition_sha':sha(transition)if transition is not None else None,'source_ids':seq,'actor_source_ids':[seq[i]for i in actors]if support else None,'ordinal':ords[0]if len(ords)==1 else None})
 return out,r
qp.prepare_ordered_residual_input=colored
original_generate=c.pure_neural_generate_response
@functools.wraps(original_generate)
def generate(*args,**kw):kw['query_preparation_mode']='consistent';return original_generate(*args,**kw)
c.pure_neural_generate_response=generate

def owner():
 r=c.dendritic_plateau_readout
 return {'digest':digest(c),'clock':int(c.chemistry.tick),'W':sha(l.w_projector),'bank':sha((r.w_ca3_attractors,r.w_ca3_sdr,r.w_ca3_salience,r.sdr_column_usage)),'ach':float(c.chemistry.s.ach)}
def evaluate(label):
 pin=owner()
 with ExternalEvaluationBackupCache() as cache:
  for case in cases:
   assert owner()==pin;preps.clear();mods.clear();row=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3);assert owner()==pin
   emit({'stage':'free','label':label,'case':case.key,'row':row,'mods':list(mods),'preps':list(preps)})
 assert owner()==pin;emit({'stage':'state_restore','label':label,'exact':True,'owner':pin})
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'arm':a.arm,'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in cases],'owner':owner(),'source_fit':source_fit})
 evaluate('initial')
 for wave in range(1,4):
  schedule=[]
  for rep in range(3):
   for j in range(2):
    pair=train[2*j:2*j+2];reverse=((wave-1)*3+rep+j)%2==1;schedule.extend(pair[::-1]if reverse else pair)
  pairs=[TokenizedDialogPair('ask_to_test_ca3_source',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
  before=owner();preps.clear();mods.clear();credit=[];original_learn=l.learn
  @functools.wraps(original_learn)
  def learn(out,target,*args,**kw):
   res=original_learn(out,target,*args,**kw);credit.append({'target':int(target),'updated':bool(res.get('updated')),'frames':[int(f.tick_id)for f in out.zone_event_frames]});return res
  l.learn=learn;c.life.cfg.language_full_window=True
  try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='consistent',mesh_recovery_extra_windows=0)
  finally:delattr(l,'learn');c.life.cfg.language_full_window=False
  after=owner();emit({'stage':'train','wave':wave,'schedule':[z.key for z in schedule],'ticks':after['clock']-before['clock'],'before':before,'after':after,'credits':credit,'updates':r.get('spiking_token_updates'),'mods':list(mods),'preps':list(preps)})
  check_vocab(c,ids)
 evaluate('after_training');emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
