#!/usr/bin/env python3
"""Generate and replay R11 literal source observation transition benchmark."""
import argparse, itertools, gzip, hashlib, json, re, time
from pathlib import Path
import numpy as np
from transition_bridge import Bridge,digest,NIN,NOUT
from source_protocol_common import canonical,sha,require
from chronological_source_protocol import PATT,S,R
PATT=(*PATT,re.compile(rb'(?P<context>Dawn|Night) file: (?P<label>[a-z]{3,16}) parcel (?P<s_role>sent by) '+S+rb' (?P<r_role>to) '+R))
SEEDS=(6131,6197); EPOCHS=8; SCHEDULES=(0,1,2,4,8)
NAMES=('Robert','Linda','Susan','George','Emily','Harry','Nora','Alice','Diana','Felix','Clara','Oscar','Anna','David','Helen','Peter','Laura','James','Maria','Frank','Julie','Simon','Karen','Victor')
BASE_LAW=((0,2,4,6,1,3,5,7),(4,6,0,2,5,7,1,3))
# World-specific signed feature permutations, learned only from observations.
def law(seed):
 rng=np.random.default_rng(seed+777);return [tuple((int(i),int(s))for i,s in zip(rng.permutation(8),rng.choice([-1,1],8))) for _ in range(2)]
def obj(name,ref,m,k,t):return f'{name} ref {ref} mass {7 if m==1 else 3} tags {"metal" if k==1 else "cloth"} {"smooth" if t==1 else "rough"}'
def render(ctx,label,s,r,t):
 return (f'{ctx} file: {s} sent the {label} parcel to {r}',f'{ctx} file: {r} received the {label} parcel from {s}',f'{ctx} file: {label} parcel sent by {s} to {r}')[t]
def event(raw):
 m=[p.fullmatch(raw)for p in PATT];m=[x for x in m if x];require(len(m)==1,'exact observed event grammar');m=m[0]
 def part(p):return {k:m.group(p+'_'+k).decode()for k in ('name','ref','mass','kind','texture')}
 return dict(context=m.group('context').decode(),label=m.group('label').decode(),sender=part('s'),recipient=part('r'))
def state(e):
 s,r=e['sender'],e['recipient'];return np.array([1 if int(s['mass'])==7 else -1,1 if int(r['mass'])==7 else -1,1 if s['kind']=='metal' else -1,1 if r['kind']=='metal' else -1,1 if s['texture']=='smooth' else -1,1 if r['texture']=='smooth' else -1,1 if e['label']=='copper' else -1,1 if s['ref']<r['ref'] else -1],dtype=np.float64)
def features(first):
 e=event(first);z=state(e);c=1. if e['context']=='Dawn' else -1.; pairs=z*np.roll(z,1)
 # Identity anchors retained separately; fixed deterministic nuisance chart drawn
 # from literal participant refs, no target/future fields.
 h=hashlib.sha256((e['sender']['ref']+'|'+e['recipient']['ref']).encode()).digest()
 nu=np.array([1. if b&1 else -1. for b in h[:8]])
 return np.r_[z,c*z,pairs,nu]
def observed_transition(first,second):
 a,b=event(first),event(second);require(a['context']==b['context'],'same source context');require({a['sender']['ref'],a['recipient']['ref']}=={b['sender']['ref'],b['recipient']['ref']},'observed same identity set')
 z=state(b);return np.r_[1. if a['sender']['ref']==b['sender']['ref'] else -1.,z[:7]]
def records(seed):
 rng=np.random.default_rng(seed);laws=law(seed);patterns=list(itertools.product((-1,1),repeat=8));rng.shuffle(patterns)
 rows=[]
 for index,bits in enumerate(patterns):
  split,template=('fit',0)if index<128 else ('cal',1)if index<192 else ('held',2)
  local=index-(0 if template==0 else 128 if template==1 else 192);group=4*template+local%4
  refs=[f'R{2*group+60}',f'R{2*group+61}'];names=NAMES[2*group:2*group+2]
  for domain,ctx in enumerate(('Dawn','Night')):
   z=np.array(bits);idx=0 if z[7]==1 else 1;j=1-idx
   a=obj(names[idx],refs[idx],z[0],z[2],z[4]);b=obj(names[j],refs[j],z[1],z[3],z[5]);first=render(ctx,'copper'if z[6]==1 else'bronze',a,b,template)
   y=np.array([z[i]*s for i,s in laws[domain]])
   if y[0]==-1:idx,j=j,idx
   a=obj(names[idx],refs[idx],y[1],y[3],y[5]);b=obj(names[j],refs[j],y[2],y[4],y[6]);second=render(ctx,'copper'if y[7]==1 else'bronze',a,b,template)
   # Parser emits relation/facts exclusively from exact witnessed second literal.
   x=features(first.encode());t=observed_transition(first.encode(),second.encode());require(np.array_equal(t,y),'exact observation reconstructed independent of generation law')
   raw=first+'; '+second;rows.append(dict(id=sha(raw.encode())[:32],split=split,template=template,group=group,domain=domain,pattern=list(bits),first=first,second=second,raw=raw,x=x.tolist(),y=t.tolist()))
 # distinct identities/first semantics combinations/templates across splits
 for a,b in itertools.combinations(('fit','cal','held'),2):
  ra=[r for r in rows if r['split']==a];rb=[r for r in rows if r['split']==b]
  require(not {tuple(r['pattern'])for r in ra}&{tuple(r['pattern'])for r in rb},'novel held combination');require(not {r['group']for r in ra}&{r['group']for r in rb},'ref disjoint');require(not {r['template']for r in ra}&{r['template']for r in rb},'template disjoint')
 return rows

def assess(m,rows):
 out=[]
 for r in rows:
  # Only the observed first event enters prediction. Separate second event read
  # after prediction for exact diagnostic membership, not teacher at inference.
  x=features(r['first'].encode());p=m.predict(x);yp=np.where(p>=0,1,-1);t=observed_transition(r['first'].encode(),r['second'].encode());ok=yp==t
  out.append(dict(id=r['id'],split=r['split'],domain=r['domain'],prediction=p.tolist(),correct=ok.tolist(),joint=bool(ok.all()),anchor_correct=bool(ok[0]),facts_correct=bool(ok[1:7].all()),label_correct=bool(ok[7]),reverse_first_prediction=m.predict(features(r['second'].encode())).tolist()))
 return out

def summary(pred):
 out={}
 for s in ('fit','cal','held'):
  for d in (0,1):
   r=[a for a in pred if a['split']==s and a['domain']==d];out[f'{s}{d}']=dict(n=len(r),joint=sum(a['joint']for a in r),anchor=sum(a['anchor_correct']for a in r),facts=sum(a['facts_correct']for a in r),label=sum(a['label_correct']for a in r),individual=sum(sum(a['correct'])for a in r))
 return out

def run(seed,rows,order,mode,schedule,emit,trial=False):
 m=Bridge('adaptive' if mode in ('adaptive','deranged')else mode,seed+100);x=np.array([r['x']for r in rows]);y=np.array([r['y']for r in rows]);rng=np.random.default_rng(seed+800+order[0]);last=None;prior=None;out=[]
 for ph,d in enumerate(order):
  ids=np.array([i for i,r in enumerate(rows)if r['split']=='fit'and r['domain']==d]);shuffle=np.roll(ids,1);deranged=dict(zip(ids,shuffle));require(all(i!=j for i,j in deranged.items()),'source derangement')
  for epoch in range(EPOCHS):
   for i in rng.permutation(ids):
    j=deranged[i]if mode=='deranged'else i;norm,hh,sup=m.update(x[i],y[j]);emit(dict(kind='write',seed=seed,order=order,mode=mode,schedule=schedule,trial=trial,phase=ph,epoch=epoch,source=rows[i]['id'],observed_target_source=rows[j]['id'],dose=norm,operator_sha=hh,support_sha=sup))
   # adapt after epochs that are multiples of predeclared interval; no held
   # inputs. Structural prune movement separate and exact.
   a=m.adapt(bool(schedule and (epoch+1)%schedule==0));emit(dict(kind='structure',seed=seed,order=order,mode=mode,schedule=schedule,trial=trial,phase=ph,epoch=epoch,**a))
  pred=assess(m,rows if not trial else [r for r in rows if r['split']!='held']);mat=m.matrix();support=(mat!=0);ret=None
  if last is not None:
   before={r['id']:r for r in last if r['domain']==order[0]};aft={r['id']:r for r in pred if r['domain']==order[0]};ret=dict(old_correct=sum(r['joint']for r in before.values()),old_retained=sum(r['joint']and aft[k]['joint']for k,r in before.items()),old_lost=[k for k,r in before.items()if r['joint']and not aft[k]['joint']],old_became_correct=[k for k,r in before.items()if not r['joint']and aft[k]['joint']],edges_before=int(np.count_nonzero(prior)),edges_survived=int(np.count_nonzero((prior!=0)&support)),old_edge_sign_retained=int(np.count_nonzero((prior*mat)>0)),old_edge_l2=float(np.linalg.norm((mat-prior)*(prior!=0))))
  sums=summary(pred);emit(dict(kind='panel',seed=seed,order=order,mode=mode,schedule=schedule,trial=trial,phase=ph,summary=sums,retention=ret,predictions=pred,operator=mat.tolist(),parameter_count=80,inference_multiply_count=80,sparse_index_bytes=80*8 if m.mode!='dense'else 0,correlation_diagnostic_multiplications=m.total_ops,actual_replacements=m.replacements));last=pred;prior=mat.copy();out.append(sums)
 return out

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 writefile=gzip.GzipFile(filename='',mode='wb',fileobj=(out/'receipts.jsonl.gz').open('wb'),mtime=0)
 def emit(r):writefile.write((canonical(r)+'\n').encode())
 results=[]
 for seed in SEEDS:
  rows=records(seed);(out/f'sources_{seed}.json').write_text(canonical(rows)+'\n');
  for order in ((0,1),(1,0)):
   scores=[]
   for sched in SCHEDULES:
    s=run(seed,rows,order,'adaptive',sched,emit,True);cal_joint=sum(s[ph][f'cal{d}']['joint']for ph,d in ((0,order[0]),(1,0),(1,1)));scores.append((cal_joint,-sched,sched))
   chosen=max(scores)[2];emit(dict(kind='selection',seed=seed,order=order,scores=scores,chosen=chosen))
   for mode in ('fixed','adaptive','dense','deranged'):
    s=run(seed,rows,order,mode,chosen if mode in ('adaptive','deranged')else 0,emit);results.append(dict(seed=seed,order=order,mode=mode,schedule=chosen,summaries=s))
 writefile.close();(out/'summary.json').write_text(canonical(results)+'\n')
if __name__=='__main__':main()
