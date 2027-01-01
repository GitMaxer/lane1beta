"""Fresh prospective protected D-rest held committee evaluation, no fitting."""
import argparse,json
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y508 import availability_adapter as adapter
from experiments.knowledge_core_unification.yellow.y508.availability_train import meta,typed_accepted
from experiments.knowledge_core_unification.yellow.y519.committee import from_dict,evaluate,summary,pre_gate
from experiments.knowledge_core_unification.yellow.y491.domain_model import Policy
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
import numpy as np
FRESH=(28191,28193,28195,28197,28199)
SEAL_SHA='4510446fbdeb434ba13123564afe24f73a522ae1248089770af3c6e143bd73b5'
def load(p):
 old=adapter.TRAINED
 try:
  adapter.TRAINED=tuple(old[:9])+FRESH;return adapter.load(p)
 finally:adapter.TRAINED=old
class Union:
 def __init__(self,a,b):self.a=a;self.b=b
 def predict(self,r):
  x=self.a.predict(r);y=self.b.predict(r);return dict(accepted=bool(x['accepted'] or y['accepted']))
def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.seal.read_bytes();s=json.loads(raw);assert sha256(raw).hexdigest()==SEAL_SHA and s['status']=='sealed' and tuple(s['held_ids'])==FRESH;allh=[load(a.directory/f'{seed}.json') for seed in FRESH];h=[p for p in allh if p['admitted']];out=dict(scope='fresh prospective trained D-rest union availability only, no native tonic/branch intervention, no post-seal tuning',seal_sha=sha256(raw).hexdigest(),held_all=list(map(meta,allh)),attempted_count=len(allh),admitted_count=len(h),physical_ticks_all_attempted=sum(p['physical_ticks'] for p in allh),models={},controls={})
 if not h:out['status']='no_admitted_owners';a.out.write_text(json.dumps(out,indent=2));return
 for m,d in s['models'].items():
  q=from_dict(d['committee']);r=evaluate(q,h);diagnostic=evaluate(q,h,diagnostic=True) if not q.admitted else r;out['models'][m]=dict(admitted_CAL=q.admitted,owners=r,summary=summary(r),diagnostic_if_refused=summary(diagnostic) if not q.admitted else None);print(m,q.admitted,summary(r),'diagnostic',summary(diagnostic),flush=True)
 policies={'history':Policy(**s['controls']['history']),'union_phys':Policy(**s['controls']['union_phys']),'stock_reach_OR':Union(Policy(**s['controls']['stock_phys']),Policy(**s['controls']['reach_phys']))}
 for name,q in policies.items():
  rr=typed_accepted(q,h,'union');ss={k:sum(r[k] for r in rr) for k in ('tp','fp','unknown','accepted_stock','accepted_reach','episodes_both2','episodes_both3')};out['controls'][name]=dict(owners=rr,summary=ss);print(name,ss,flush=True)
 source=[]
 for owner in h:
  seed=owner['owner'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=seed);name=np.random.default_rng(seed+123).permutation(sorted(w.states))[0];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',str(name),'patient'));packet=q.validate(m);rawdoc=json.loads((a.directory/f'{seed}.json').read_text());assert packet.h_sha==rawdoc['source_field_sha'];source.append(dict(owner=seed,field_sha=packet.h_sha,source_pin=packet.source_pin))
 out['source_audit']=source;out['status']='complete';a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
