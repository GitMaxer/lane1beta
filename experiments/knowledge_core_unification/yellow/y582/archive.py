"""Existing Y573 actual continuous stock archives. CAL seal precedes
loading any archived HELD frame. Retrospective opportunity diagnosis."""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import digest,pair
from experiments.knowledge_core_unification.yellow.y582.phase import evaluate,GRID
CAL=(28411,28413,28417,28419,28421,28423,28427,28429)
HELD=(28431,28433,28437,28439,28441,28443,28447,28449)
CONTROL=(('uniform',F(1)),('persist',F(1)),('iid',F(1)),('iid',F(7,8)),('iid',F(31,32)))
def read(directory,meta,seeds):
 assert tuple(m['seed'] for m in meta)==seeds
 o=[]
 for m in meta:
  b=(directory/f"{m['seed']}.json").read_bytes();doc=json.loads(b);assert hashlib.sha256(b).hexdigest()==m['archive_sha'] and doc['status']=='complete' and doc['speculative_ticks']==0 and m['eligible'] and doc['observed_ticks']==64
  fs=[r['stock']['frame'] for r in doc['groups']];assert len(fs)==64 and [f['tick'] for f in fs]==list(range(fs[0]['tick'],fs[0]['tick']+64))
  o.append((m['seed'],doc['rest_sha'],fs,m['archive_sha']))
 return o
def aggregate(owners,mode,lam):
 a=[dict(seed=seed,archive_sha=sha,**evaluate(owner,fs,mode,lam))for seed,owner,fs,sha in owners]
 return dict(mode=mode,retention=pair(lam),owners=a,owner_balanced={k:sum(r[k]for r in a)/len(a)for k in ('nll','brier','zone_mae')},top_exact=sum(r['top_exact']for r in a),frames=sum(r['observed']for r in a))
def run(directory,out):
 ca=json.loads((directory/'cal_seal.json').read_text());hemeta=directory/'held_summary.json';cal=read(directory,ca['cal_meta'],CAL)
 grid=[aggregate(cal,m,l) for m,l in GRID]
 best=min(range(len(grid)),key=lambda i:(grid[i]['owner_balanced']['nll'],i));s=dict(owners=list(CAL),original_cal_sha=ca['sha'],grid=grid,selected=best,physical_authority=False);s['sha']=digest(s)
 (out/'cal_seal.json').write_text(json.dumps(s,indent=2))
 # Only here open existing provisional held frames; never choose by this.
 he=json.loads(hemeta.read_text());assert he['cal_receipt_sha']==ca['sha']
 held=read(directory,he['held_meta'],HELD);mode,lam=GRID[best];c=aggregate(held,mode,lam);controls=[aggregate(held,m,l) for m,l in CONTROL]
 iid=next(v for v in controls if v['mode']=='iid' and v['retention']==(7,8));persist=next(v for v in controls if v['mode']=='persist')
 n=c['owner_balanced']['nll'];improvement=1-n/iid['owner_balanced']['nll'];persist_gain=1-n/persist['owner_balanced']['nll'];wins=sum(x['nll']<y['nll']for x,y in zip(c['owners'],iid['owners'],strict=True))
 res=dict(status='detached_potential' if improvement>=.05 and persist_gain>=.05 and wins>=5 else 'potential_refusal',cal_seal_sha=s['sha'],original_held_sha=he['sha'],prior_edge_temperature_qualification_refused=he['status']=='qualification_refusal',held_candidate=c,held_controls=controls,iid_nll_improvement=improvement,persist_nll_improvement=persist_gain,owners_lower_nll_than_iid=wins,additional_ticks=0,physical_authority=False)
 (out/'summary.json').write_text(json.dumps(res,indent=2))
 print(res['status'],mode,lam,improvement,persist_gain,wins)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
