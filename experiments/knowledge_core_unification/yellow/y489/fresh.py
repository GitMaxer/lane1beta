"""Fresh prospective held evaluation of sealed Y489 configs; no tuning."""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
from experiments.knowledge_core_unification.yellow.y483 import adapter
from experiments.knowledge_core_unification.yellow.y483.opportunity import Policy
from experiments.knowledge_core_unification.yellow.y489.adaptive import Config,config,replay
from experiments.knowledge_core_unification.yellow.y489.train2 import attach
FRESH=(27951,27953,27955,27957,27959,27961)

def load_fresh(p):
 # Reuse exact Y483 raw receipt verifier with additional explicit held IDs.
 old=adapter.HELD
 try:
  adapter.HELD=FRESH;d=adapter.load(p)
 finally:adapter.HELD=old
 if d['owner'] not in FRESH or d['cohort']!='held':raise ValueError('fresh held owner only')
 return d

def summary(rows):
 return dict(tp=sum(r['tp'] for r in rows),fp=sum(r['fp'] for r in rows),tp64=sum(r['tp64'] for r in rows),fp64=sum(r['fp64'] for r in rows),both1=sum(r['both64']>=1 for r in rows),both2=sum(r['both64']>=2 for r in rows),both3=sum(r['both64']>=3 for r in rows),owners_positive=sum(r['tp']>0 for r in rows),owners_false=sum(r['fp']>0 for r in rows),changes=sum(r['learned_changes'] for r in rows))
def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--policy',type=Path,required=True);p.add_argument('--seal',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('fresh.json'));p.add_argument('--trace',type=Path,default=Path('fresh_trace.json'));a=p.parse_args();raw=a.seal.read_bytes();seal=json.loads(raw);pr=a.policy.read_bytes();assert sha256(pr).hexdigest()==seal['policy_sha'];s=json.loads(pr);panels=[load_fresh(a.directory/f'{seed}.json') for seed in FRESH];assert tuple(p['owner'] for p in panels)==FRESH and not set(FRESH)&(set(seal['fit_ids'])|set(seal['cal_ids']));phys=Policy(**s['models']['phys']);chem=Policy(**s['models']['chem']);vol=Policy(**s['models']['threshold']);attach(panels,phys,'phys');attach(panels,chem,'chem')
 for p in panels:
  for r in p['rows']:
   _,domain=vol.score(r);r['pre']['voltage_domain']=domain
 out=dict(scope='fresh prospective owner-disjoint prequential observation; no native intervention; no post-seal tuning',seal_sha=sha256(raw).hexdigest(),policy_sha=sha256(pr).hexdigest(),held_ids=FRESH,source_pins={str(x['owner']):x['archive_sha'] for x in panels},physical_ticks_reported_by_capture=sum(p['physical_ticks'] for p in panels),models={});traces={}
 for score in ('voltage','phys'):
  m=seal['models'][score];assert m['selected'];cfg=Config(**m['selected']);sh=Config(**m['shuffle']);frozen=config(0,0.,m['base_cut'],m['base_cut'],'frozen');out['models'][score]={};traces[score]={}
  for name,q in [('adaptive',cfg),('frozen',frozen),('shuffle',sh)]:
   rows=[];tr=[]
   for p in panels:
    r,t=replay(p,q,score=score);rows.append(r);tr.extend(t)
   out['models'][score][name]=dict(config=asdict(q),owners=rows,summary=summary(rows));traces[score][name]=tr;print(score,name,summary(rows),[(r['owner'],r['tp'],r['fp'],r['both64']) for r in rows],flush=True)
 out['chemistry']=dict(status='sealed chemistry-only refused',predicted=sum(chem.predict(r)['accepted'] for p in panels for r in p['rows']),adaptive_selected=seal['models']['chem']['selected']);assert out['chemistry']['predicted']==0 and out['chemistry']['adaptive_selected'] is None
 a.out.write_text(json.dumps(out,indent=2,allow_nan=False));a.trace.write_text(json.dumps(traces,separators=(',',':'),allow_nan=False))
if __name__=='__main__':main()
