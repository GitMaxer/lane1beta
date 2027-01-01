"""Independent actual one-source training/held-prefix worlds and matched M controls."""
from pathlib import Path
from time import perf_counter
from collections import Counter
from dataclasses import replace
import json,sys,resource,os
import numpy as np
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.bound_world import paired
from ..hkb.contract import encode,decode
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA,FEATURES,request,field
from ..purple_hkb_fast_tape_jan01.law import train,admit,rebind
from ..purple_hkb_fast_tape_jan01.fixture import revision
from ..purple_hkb_same_owner_tape_jan01.observer import Observer
from ..purple_hkb_persistent_sole_jan01.gate import PersistentCompactGate,PersistentAtlas,CodecPolicy
from ..purple_hkb_delta_issuance_jan01.issuance import Write,Revoke
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_compact_sole_jan01.heap_probe import retained
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .exchange import issue,verify,scope,attach,binding
P=Path(__file__).parent
MODES=('stock_flat','shared_flat','shared_integer')
DEV=(25001,96,48,8)
HELD=((25011,160,64,16),(25013,160,64,16))
def prefix_ops(s):
 return tuple(Write(paired(s.tag+'-event-'+str(j),'held-'+s.tag+'-'+z,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=('lab',s.context,s.time-2+j)),None)for j,pred in enumerate((s.before_pred,s.middle_pred))for z in ('red','blue'))
def target_ops(s,rev=0,prior=None,states=None):
 return tuple(Write(paired(s.tag+'-event-2','held-'+s.tag+'-'+z,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3]if states is None else states,place=('lab',s.context,s.time),revision=rev),prior)for z in ('red','blue'))
class Arm:
 def __init__(self,mode,raw,seed):
  self.mode=mode;self.owner=KnowledgeBody.loads(raw);t=perf_counter();cap=32<<20
  if mode=='stock_flat':
   PersistentAtlas.attach(self.owner,share_metadata=True);self.g=PersistentCompactGate(self.owner,CodecPolicy(tuple(sorted(SCHEMA)),seed,representation='flat',locality='direct'),cap);self.a=Observer(self.g);self.obs=self.a
  else:
   self.a=Body.open(self.owner,Policy(tuple(sorted(SCHEMA)),seed,'geo'if mode=='shared_integer'else'flat',True,lattice_bits=40),cap,tape=True,share_metadata=True);self.g=self.a.gate;self.obs=self.a.tape
  self.build=(perf_counter()-t)*1e3;self.laws={};self.retired=[]
 def update(self,ops):
  n=len(self.owner._journal);t=perf_counter();old=self.g.issued;change=self.a.write(ops);change=change[0]if self.mode=='stock_flat'else change;ms=(perf_counter()-t)*1e3
  assert change.status=='source_and_memory_current'and self.g.transition.current()and self.g.transition.writes==len(ops)==len(self.owner._journal)-n and not old.current()and self.obs.status().law_ready
  return dict(ms=ms,writes=len(ops),atlas=self.owner._atlas._state.seal.hex(),epoch=self.owner._atlas.epoch,root=self.g.issued.source_seal,source_sha=binding(self.g)['journal_sha'],closure=self.g.transition.journal_digest,metrics=dict(self.g.issued.metrics))
 def fit(self,seed,features):
  t=perf_counter();_,rep,chosen,_,common=train(self.obs.tape,seed,features=features);ms=(perf_counter()-t)*1e3;self.laws=chosen
  return dict(ms=ms,feature_reports={str(f)+':'+fam:r for (f,fam),r in rep.items()},admitted={str(f):dict(family=l.spec.family,rank=l.spec.rank,mae=l.cal_mae,max=l.cal_max,fit=l.fit_count,cal=l.cal_count,digest=l.digest,scope=scope(self.obs.tape,l)['proof'])for f,l in chosen.items()},tape_heap=common)
 def qualify_same(self,ref):
  t=perf_counter();out={}
  for f,l in ref.laws.items():
   a,b=self.obs.tape.arrays(f);x,y=ref.obs.tape.arrays(f);assert b==y
   for p in ('fit','validate'):assert np.array_equal(a[p][0],x[p][0])and np.array_equal(a[p][1],x[p][1])
   assert self.obs.tape.roots_for(f)==ref.obs.tape.roots_for(f)
   z=np.abs(l.spec.predict(a['validate'][0])-a['validate'][1]);mae=float(z.mean());worst=float(z.max());assert abs(mae-l.cal_mae)<1e-14 and abs(worst-l.cal_max)<1e-14
   out[f]=admit(self.obs.tape,f,l.spec,mae,worst,l.fit_count,l.cal_count,b,l.support);assert out[f].digest==l.digest and scope(self.obs.tape,out[f])['proof']==scope(ref.obs.tape,l)['proof']
  self.laws=out;return dict(ms=(perf_counter()-t)*1e3,matched_spec_and_actual_calibration=list(out))
 def memory(self):
  s=self.g.allocation();return dict(combined=s['combined'],source=s['total'],m_wire=s['m_wire'],slots=s['slots'],pages=s['pages'],heap=retained(self.g,self.a,self.laws),law_wire=sum(len(l.packed())+64 for l in self.laws.values()),law_heap=sum(heap(l,{id(l.tape)})for l in self.laws.values()),tape_events=len(self.obs.tape.events),tape_chains=len(self.obs.tape.chains),cache=s.get('cache',{}),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 def query(self,feature,qs):
  l=self.laws.get(feature);t=perf_counter();wire=issue(self.a,l,qs);ms=(perf_counter()-t)*1e3;t=perf_counter();assert verify(wire,self.a,l,qs);vms=(perf_counter()-t)*1e3;d=json.loads(wire);return dict(issue_ms=ms,verify_ms=vms,bytes=len(wire),frame=d,status=dict(Counter(r['result']['status']for r in d['results'])))
def compare(xs):
 ref=xs['stock_flat']['frame'];out=0.;
 for m,x in xs.items():
  f=x['frame'];assert f['training_scope']==ref['training_scope']and f['request_sha']==ref['request_sha'];assert {k:v for k,v in f['binding'].items()if k!='generation'}=={k:v for k,v in ref['binding'].items()if k!='generation'}
  for a,b in zip(f['results'],ref['results'],strict=True):
   r=dict(a['result']);s=dict(b['result']);w=r.pop('weights');v=s.pop('weights');assert r==s,(m,r,s);assert a['factual']==b['factual']and a['model']==b['model'];assert (w is None)==(v is None)
   if w is not None:e=float(np.max(np.abs(np.asarray(w)-v)));out=max(out,e);assert e<1e-8
 return out

def run(seed,fit,cal,held):
 w=World(seed);samples=w.held[:held];o=KnowledgeBody('shared-law-'+str(seed),[i for s in w.fit[:fit+1]+w.cal[:cal]+samples for i in s.ids],SCHEMA,deep_limit=2048)
 w.install(o,w.fit[:fit],(0,1,2),'fit');w.install(o,w.cal[:cal],(0,1,2),'cal');raw=o.dumps();del o
 arms={}
 for m in MODES:
  arms[m]=Arm(m,raw,seed);print(seed,'built',m,round(arms[m].build,1),flush=True)
 a=arms['stock_flat'];fitting={};features=(8,17,27,35);fitting['stock_flat']=a.fit(seed,features);print(seed,'trained',fitting['stock_flat']['admitted'],flush=True)
 feat=int(os.getenv('FOCUS_FEATURE','17'))
 if feat not in a.laws:return dict(seed=seed,fit=fit,cal=cal,held=held,status='no_qualified_feature'+str(feat),fitting=fitting)
 for m,x in arms.items():
  if m!='stock_flat':fitting[m]=x.qualify_same(a)
 qs=tuple((request(s),feat)for s in samples);stages=[]
 def snap(name,updates=None):
  data={m:x.query(feat,qs)for m,x in arms.items()};error=compare(data);mem={m:x.memory()for m,x in arms.items()};print(seed,name,data['stock_flat']['status'],flush=True);stages.append(dict(phase=name,queries=data,updates=updates,model_memory=mem,cross_numeric=error));return data
 initial=snap('pre_prefix');old_laws={m:x.laws[feat]for m,x in arms.items()};roots={m:x.obs.tape.roots_for(feat)for m,x in arms.items()};pops=tuple(op for s in samples for op in prefix_ops(s));ups=[]
 for i in range(0,len(pops),60):ups.append({m:x.update(pops[i:i+60])for m,x in arms.items()})
 for m,x in arms.items():assert x.obs.tape.roots_for(feat)==roots[m]and x.obs.law_ready(old_laws[m]);assert len(set(x.laws[feat].groups)&set(g for s in samples for g in ('held-'+s.tag+'-red','held-'+s.tag+'-blue')))==0
 held_result=snap('postfit_prefix',ups);errs=[];w.install(w.truth,samples,(2,),'independent-hidden-target')
 for s,q in zip(samples,held_result['stock_flat']['frame']['results'],strict=True):
  r=q['result'];assert r['status']=='hypothesis';actual=field(factual(w.truth,_probe(request(s).target)))[feat][1];errs.append(float(np.max(np.abs(np.asarray(r['weights'])-actual))))
 # Fixture-only metadata does not affect law result or wire.
 altered=tuple((replace(r,cell=(9,)*6,tag='untrusted'),f)for r,f in qs);assert issue(a.a,a.laws[feat],altered)==issue(a.a,a.laws[feat],qs)
 # Actual acquisition, source-only target enters calibration chains; old law stale.
 s=samples[0];u={m:x.update(target_ops(s))for m,x in arms.items()};assert all(not x.obs.law_ready(old_laws[m])for m,x in arms.items());r=snap('acquired_stale_law',u);assert r['stock_flat']['frame']['results'][0]['result']['status']=='observed_fact'and all(z['result']['status']=='stale_or_unqualified_law'for z in r['stock_flat']['frame']['results'][1:])
 # Revision of newly acquired target with actual new source values; no parameter update.
 p=np.array(s.states[2][feat]);z=dict(s.states[3]);z[feat]=tuple(map(float,.8*p+.2*np.roll(p,1)));u={m:x.update(target_ops(s,1,0,z))for m,x in arms.items()};r=snap('revised_observed',u);assert np.max(np.abs(np.asarray(r['stock_flat']['frame']['results'][0]['result']['weights'])-z[feat]))<1e-8
 # Actual revoke; never let law fill tombstone. Explicit same-semantic rebind.
 u={m:x.update(tuple(Revoke(_receipt(p))for p,r in x.owner._active.values()if r.event==s.tag+'-event-2'))for m,x in arms.items()};r=snap('revoked_stale_law',u);assert r['stock_flat']['frame']['results'][0]['result']['status']=='revoked_disputed_or_unknown_exception'
 for m,x in arms.items():
  assert x.obs.tape.roots_for(feat)[0]==roots[m][0]and not old_laws[m].current();l=rebind(old_laws[m]);assert l.spec is old_laws[m].spec and l.current()and x.obs.law_ready(l);x.laws[feat]=l
 r=snap('explicit_rebind');assert r['stock_flat']['frame']['results'][0]['result']['status']=='revoked_disputed_or_unknown_exception'
 for z,q in zip(r['stock_flat']['frame']['results'][1:],held_result['stock_flat']['frame']['results'][1:],strict=True):assert z['result']['status']=='hypothesis'and np.array_equal(z['result']['weights'],q['result']['weights'])
 # Source rewrite equal content, changed exact provenance; still stale until explicit rebind.
 u={m:x.update(tuple(revision(w.fit[0],1,0,.2,restore=True)))for m,x in arms.items()};prior={m:x.laws[feat]for m,x in arms.items()};assert all(not l.current()for l in prior.values());snap('receipt_revision_stale',u)
 for m,x in arms.items():x.laws[feat]=rebind(prior[m]);assert x.laws[feat].spec is prior[m].spec and x.laws[feat].current()
 snap('receipt_rebind')
 # Current shared checkpoint retains exact source and numeric M; trained
 # capability intentionally process-local, new explicit same-spec admission.
 cp={}
 for m,x in arms.items():
  if m=='stock_flat':continue
  blob=export(x.a);y=restore(blob,h(blob));assert y.state()==x.a.state()and not y.tape.law_ready(x.laws[feat]);prior_l=x.laws[feat];z,groups=y.tape.tape.arrays(feat);calx,caly=z['validate'];err=np.abs(prior_l.spec.predict(calx)-caly);l=admit(y.tape.tape,feat,prior_l.spec,float(err.mean()),float(err.max()),prior_l.fit_count,prior_l.cal_count,groups,prior_l.support);assert l.current();new=issue(y,l,qs);assert verify(new,y,l,qs);cp[m]=dict(bytes=len(blob),new_model_digest=l.digest,prior_model_digest=prior_l.digest,prior_capability_foreign=True,exact_numeric=all(x['result']['weights']==z['result']['weights']for x,z in zip(json.loads(new)['results'],stages[-1]['queries'][m]['frame']['results'],strict=True)))
 return dict(seed=seed,fit=fit,cal=cal,held=held,status='complete',features=features,focus_feature=feat,fitting=fitting,build={m:x.build for m,x in arms.items()},stages=stages,held_max=max(errs),held_mean=float(np.mean(errs)),near_exact=sum(x<1e-6 for x in errs),checkpoints=cp)
if __name__=='__main__':
 seed=int(sys.argv[1]);fit=int(sys.argv[2]);cal=int(sys.argv[3]);held=int(sys.argv[4]);x=run(seed,fit,cal,held);(P/f'result_{seed}.json').write_text(json.dumps(x,indent=2)+'\n');print('done',seed,x['status'],flush=True)
