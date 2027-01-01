import json,time,tracemalloc
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
from lineage import Capability,inventory,full_valid,query,mutation,full
from factor import sha
from world import packet,EMPTY,random_field
from experiments.knowledge_core_unification.hkb.contract import encode,decode,require
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
import numpy as np
# Use original Wave14 exact source world definitions. PYTHONPATH begins Wave14 folder.
from panel import create,dataset,SPLITS
from expert import util
TRIALS=(67101,67103,67109)
EXPECTED_WAVE14_POLICY_SHA='5349bb73d8cb26d4fe8a139ce71d50680592a1e683666452ce16900e76f1a574'

def lock():
 p=Path(__file__).parent.parent/'purple-hkb-expert-bank-jan01/locked.json';x=json.loads(p.read_bytes());assert sha(x['locked'])==x['sha256']==EXPECTED_WAVE14_POLICY_SHA;return x

def issue(train,cal,locked):
 policy=locked['locked'];assert sha(policy)==locked['sha256'];dataset(train,('old','drift'),True);dataset(cal,('old','drift'),True);a=util.train_lineage(train);b=util.train_lineage(cal);assert sha(a)==policy['train_lineage_sha'] and sha(b)==policy['cal_lineage_sha']
 items=tuple((f'{split}-{w["seed"]}',w['interface'],w['registry']) for split,ws in [('train',train),('cal',cal)] for w in ws);cap=Capability(items,policy,locked['sha256']);base={name:dict(v) for name,v in cap.refs.items()};return cap,base,a,b

def raw_packet(body,receipt):return next(raw for op,raw in reversed(body.owner._journal) if op=='write' and decode(raw)['source']==receipt[0])

def revise(body,receipt,field=None):
 obj=decode(raw_packet(body,receipt));obj['revision']=receipt[1]+1
 if field is not None:
  from experiments.knowledge_core_unification.hkb.contract import LABELS
  obj['after']={LABELS[i]:list(v) for i,l,v in field.rows};obj['after_levels']={LABELS[i]:l for i,l,v in field.rows}
 return Write(encode(obj),receipt[1])

def fresh_ops(w,purpose):
 body=w['interface'];reg=w['registry'];tag=reg[0];r=next(r for r in w['rows'] if r['factor']=='context' and r['label'] is not None);identity=r['key'][5];v=r['field'];place=(tag,'unrelated',0) if purpose=='unrelated' else reg
 pred='context-input' if purpose=='unrelated' else 'context-descriptor';dest='descriptor-value';tag2=f'{tag}-{purpose}'
 return tuple(Write(packet(tag2,f'{tag2}-witness-{g}',identity,pred,dest,EMPTY,v,place),None) for g in (0,1))

def answer(cap,world,row,mode,base,train,cal,a,c):
 body=world['interface'];f=row['factor'];reg=world['registry'];preds=('content','content2');scope=reg[0];clock=7
 if mode=='incremental':valid=cap.validity()
 elif mode=='exact':valid=full_valid(cap.items,base)
 else:
  # Original coarse full lineage check checks all qualified rows and exact owner state.
  valid={f:bool(util.lineage_live(train,a) and util.lineage_live(cal,c)) for f in ('context','role')}
 out=query(body,reg,scope,clock,preds,row,cap.policy,valid)
 if mode=='incremental':cap.current()
 return out

def timed(fn):
 t=time.perf_counter_ns();out=fn();ns=time.perf_counter_ns()-t;return out,ns

def summarize_query(out):return dict(status=out['status'],winner=out['winner'],state=out['state'],proof_sha=sha(out),source_authority=out['source_authority'],execution_permitted=out['execution_permitted'])

def run(seed):
 train=[create(s,'train') for s in SPLITS['train']];cal=[create(s,'cal') for s in SPLITS['cal']];w=create(seed,'held');locked=lock();t=time.perf_counter_ns();tracemalloc.start();cap,base,a,c=issue(train,cal,locked);_,bootstrap_heap=tracemalloc.get_traced_memory();tracemalloc.stop();bootstrap_ns=time.perf_counter_ns()-t
 # Baseline actual source proof at held marker; two factors independently.
 rows=[next(r for r in w['rows'] if r['factor']==f and r['domain']=='old' and r['kind']=='clean') for f in ('context','role')];phase=[]
 def evaluate(name,delta=None):
  rr=[]
  for row in rows:
   m={}
   for mode in ('incremental','exact','coarse'):
    out,ns=timed(lambda:answer(cap,w,row,mode,base,train,cal,a,c));m[mode]=dict(summarize_query(out),ns=ns)
   assert m['incremental']['proof_sha']==m['exact']['proof_sha'],(name,m);rr.append(dict(factor=row['factor'],key=row['key'],expected=row['label'],marker_pins=row['pins'],methods=m))
  phase.append(dict(name=name,delta=delta,valid=cap.validity(),reads=cap.reads,results=rr));print(seed,name,cap.validity(),[(r['factor'],r['methods']['incremental']['status'],r['methods']['coarse']['status']) for r in rr],flush=True)
 evaluate('initial')
 # graph-only unrelated source, same M+directory. This operation is intentionally
 # on a different dev owner in each trial, then distinct support modifications.
 index=TRIALS.index(seed);tw=train[index];name=f'train-{tw["seed"]}';body=tw['interface'];st=body._state();delta,tn=timed(lambda:cap.update(name,fresh_ops(tw,'unrelated')));assert st[1:]==body._state()[1:] and st[0]!=body._state()[0] and delta['relevant_count']==0;evaluate('unrelated_graph_only',delta|dict(ns=tn))
 # Actual rollback: first unrelated write succeeds, stale receipt then fails,
 # Gate rolls back entire owner+incidence transaction; no capability state moves.
 rr=next(r for r in tw['rows'] if r['label'] is not None);pin=rr['supervision_pins'][0];bad=tuple((*pin[:1],pin[1]+1,*pin[2:]));before=body._state();refsha=cap.index_sha;reads=cap.reads
 try:cap.update(name,fresh_ops(tw,'rollback')+(Revoke(bad),));raise AssertionError('rollback accepted')
 except (ValueError,TypeError,KeyError):pass
 assert body._state()==before and cap.reads==reads and cap.index_sha==refsha and cap.validity()=={'context':True,'role':True};evaluate('rolled_back_batch')
 # Factor support revision/revoke/missing competitor in distinct dev training/cal owner.
 target=cal[index] if index==1 else tw;nm=f'cal-{target["seed"]}' if index==1 else name;bd=target['interface'];f='role' if index==1 else 'context';r=next(r for r in target['rows'] if r['factor']==f and r['label'] is not None);p=r['supervision_pins'][0];before=bd._state()
 if index==0:ops=(Revoke(p),)
 elif index==1:ops=(revise(bd,p),)
 else:ops=fresh_ops(target,'hidden_competitor')
 delta,tn=timed(lambda:cap.update(nm,ops));assert before[1:]==bd._state()[1:] and before[0]!=bd._state()[0] and cap.validity()[f] is False and cap.validity()['context' if f=='role' else 'role'];evaluate('support_change',delta|dict(ns=tn))
 # ABA check: revise same currently present role/context support with exact same
 # semantic content twice; source revision changes pin, cannot restore capability.
 p2=next(r for r in target['rows'] if r['factor']==f and r['label'] is not None and r['supervision_pins'][0][0] in bd.owner._active)['supervision_pins'][0];old=bd.owner._active[p2[0]][0];from experiments.knowledge_core_unification.hkb.body import _receipt
 oldpin=_receipt(old);d1=cap.update(nm,(revise(bd,oldpin),));new=_receipt(bd.owner._active[p2[0]][0]);d2=cap.update(nm,(revise(bd,new),));assert cap.validity()[f] is False
 st2=bd._state()
 try:cap.update(nm,(Revoke(oldpin),));raise AssertionError('stale ABA receipt accepted')
 except (ValueError,TypeError,KeyError):pass
 assert bd._state()==st2;evaluate('aba_stale_receipt',dict(first=d1,second=d2,stale_rejected=True))
 # Hidden query descriptor duplicate in the still-valid factor. Query object has
 # no caller-provided descriptor subset; exact roster finds the extra identity.
 other='role' if f=='context' else 'context';qr=next(row for row in rows if row['factor']==other);qb=w['interface'];reg=w['registry'];original=qr['label'];v=w['banks'][other][original][0];identity=qr['key'][5];tag=reg[0];newops=tuple(Write(packet(f'{tag}-hidden-query',f'{tag}-hidden-query-{g}',identity,other+'-descriptor','descriptor-value',EMPTY,v,reg),None) for g in (0,1));qb.write(newops);evaluate('query_hidden_duplicate');last=phase[-1]['results'][0 if other=='context' else 1]['methods']['incremental'];assert last['winner'] is None
 # End-to-end traced query once for each access mode after mutations.
 heap={}
 for mode in ('incremental','exact','coarse'):
  tracemalloc.start();q=answer(cap,w,rows[0 if other=='context' else 1],mode,base,train,cal,a,c);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();heap[mode]=peak
 result=dict(seed=seed,width=w['width'],policy_sha=cap.policy_sha,bootstrap_ns=bootstrap_ns,bootstrap_peak_heap=bootstrap_heap,retained_digest_bytes=cap.footprint(),dependency_count=sum(map(len,cap.refs.values())),proof_reads=cap.reads,epoch_count=cap.epoch_count,heap=heap,phases=phase,policy_invalidations=cap.invalid,baseline_sha=cap.baseline_sha);Path(f'world-{seed}.json').write_bytes(encode(result));return result
if __name__=='__main__':
 out=[run(s) for s in TRIALS];Path('summary.json').write_bytes(encode(out))
