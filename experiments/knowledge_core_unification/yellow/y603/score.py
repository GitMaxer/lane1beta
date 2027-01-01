import argparse,json,hashlib
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y597.archive import cal
from experiments.knowledge_core_unification.yellow.y597.model import History,Gibbs,Counts,label,score,summarize
from experiments.knowledge_core_unification.yellow.y598.score import LOCK
from experiments.knowledge_core_unification.yellow.y603.context import ContextGibbs
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
SEEDS=(28601,28603,28607);POLICIES=('uniform','empirical','markov','gibbs','frozen','constant_context','context')

def evaluate(caldir,fresh,lock):
 seal,w,b=cal(caldir);assert digest(seal)==digest(lock) and seal['seal']==LOCK;out=dict(cal_seal=LOCK,owners=[],physical_authority=False);pooled={k:[] for k in POLICIES};half=[{k:[] for k in POLICIES} for _ in range(2)]
 for seed in SEEDS:
  a=json.loads((fresh/f'{seed}.audit.json').read_text());raw=(fresh/f'{seed}.natural.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==a['observation_sha'];h=History();model=Gibbs(.3,1.,w);frozen=Gibbs(.3,1.,w);ctx=ContextGibbs(w);control=ContextGibbs(w);const=np.eye(64)[0];emp=Counts('empirical',b[0]);mark=Counts('markov',b[1]);s={k:[] for k in POLICIES}
  for i,line in enumerate(raw.splitlines()):
   r=json.loads(line);assert r['context_index']==(i//8)%4 and r['frame']['tick']==r['pre']['tick']+1;x=unpack(r['actual_stimulus']);f=h.features(r['pre']);pg=model.predict(f);pc=ctx.predict(f,x);pconst=control.predict(f,const);pe=emp.predict(h);pm=mark.predict(h);pf=frozen.predict(f);y=label(r['frame']['active'])
   for k,v in [('uniform',np.ones(6)/6),('empirical',pe),('markov',pm),('gibbs',pg),('frozen',pf),('constant_context',pconst),('context',pc)]:s[k].append(score(v,y))
   model.advance(f,pg,y);ctx.advance(f,x,pc,y);control.advance(f,const,pconst,y);emp.advance(h,y);mark.advance(h,y);h.advance(y)
  for k,v in s.items():pooled[k].extend(v);half[0][k].extend(v[:1024]);half[1][k].extend(v[1024:])
  out['owners'].append(dict(seed=seed,raw_sha=a['raw_sha'],observation_sha=a['observation_sha'],observation_stop=a['observation_stop'],committed=a['committed'],speculative=a['speculative'],metrics={k:summarize(v) for k,v in s.items()}))
 out['pooled']={k:summarize(v) for k,v in pooled.items()};out['halves']=[{k:summarize(v) for k,v in a.items() if v} for a in half];out['full_coverage']=all(o['metrics']['gibbs']['rows']==2048 and o['observation_stop']=='horizon_no_eligible_crossing' for o in out['owners']);out['committed']=sum(o['committed'] for o in out['owners']);out['speculative']=sum(o['speculative'] for o in out['owners']);out['qualification']={}
 for target,controls in [('gibbs',('uniform','empirical','markov')),('context',('uniform','empirical','markov','gibbs','constant_context'))]:
  p=out['pooled'];base=min(controls,key=lambda k:(p[k]['nll'],k));g=(p[base]['nll']-p[target]['nll'])/p[base]['nll'];gain=[]
  for o in out['owners']:
   m=o['metrics'];b0=min(controls,key=lambda k:(m[k]['nll'],k));gain.append((m[b0]['nll']-m[target]['nll'])/m[b0]['nll'])
  ok=out['full_coverage'] and g>=.05 and p[target]['brier']<=p[base]['brier'] and all(x>0 for x in gain) and sum(x>=.05 for x in gain)>=2 and all(h[target]['nll']<h[base]['nll'] for h in out['halves']);out['qualification'][target]=dict(best_control=base,pooled_gain=g,per_owner_gains=gain,strict_contextual_potential=bool(ok))
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('cal',type=Path);p.add_argument('fresh',type=Path);p.add_argument('lock',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=evaluate(a.cal,a.fresh,json.loads(a.lock.read_text()));a.out.write_text(json.dumps(d,indent=2));print({k:v for k,v in d.items() if k not in ('owners','halves')})
