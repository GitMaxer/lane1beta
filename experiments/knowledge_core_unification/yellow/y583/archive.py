"""Existing independently audited Y573 stock current-route provenance.
CAL-only seal before loading any recorded HELD frames in this replay.
No new physical computations, no native activation authority."""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.online import digest,pair
from experiments.knowledge_core_unification.yellow.y583.learn import evaluate,GRID
CAL=(28411,28413,28417,28419,28421,28423,28427,28429)
HELD=(28431,28433,28437,28439,28441,28443,28447,28449)
CONTROL=(('uniform',F(1)),('persist',F(1)),('global',F(7,8)),('global',F(1)),('global',F(31,32)))
def read(directory,meta,seeds):
 assert tuple(m['seed'] for m in meta)==seeds
 o=[]
 for m in meta:
  b=(directory/f"{m['seed']}.json").read_bytes();doc=json.loads(b);assert hashlib.sha256(b).hexdigest()==m['archive_sha'] and doc['status']=='complete' and doc['speculative_ticks']==0 and m['eligible'] and doc['observed_ticks']==64
  gs=[]
  for r in doc['groups']:
   pre={**r['pre_route'],'previous':r['stock']['previous']};f=r['stock']['frame'];assert 'candidate' not in r and 'actual' not in r
   gs.append(dict(pre_route=pre,stock=dict(frame=f)))
  assert len(gs)==64 and [g['stock']['frame']['tick'] for g in gs]==list(range(doc['warmup'][-1]['tick']+1,doc['warmup'][-1]['tick']+65))
  o.append((m['seed'],doc['rest_sha'],doc['warmup'],gs,m['archive_sha']))
 return o
def aggregate(owners,mode,lam):
 a=[dict(seed=seed,archive_sha=sha,**evaluate(owner,warm,gs,mode,lam))for seed,owner,warm,gs,sha in owners]
 return dict(mode=mode,retention=pair(lam),owners=a,owner_balanced={k:sum(r[k]for r in a)/len(a)for k in ('nll','brier','mae')},accuracy_correct=sum(r['accuracy_correct']for r in a),observed=sum(r['observed']for r in a))
def run(directory,out):
 ca=json.loads((directory/'cal_seal.json').read_text());cal=read(directory,ca['cal_meta'],CAL);grid=[aggregate(cal,m,l) for m,l in GRID]
 best=min(range(len(grid)),key=lambda i:(grid[i]['owner_balanced']['nll'],i));s=dict(owners=list(CAL),original_cal_sha=ca['sha'],grid=grid,selected=best,physical_authority=False);s['sha']=digest(s)
 (out/'cal_seal.json').write_text(json.dumps(s,indent=2))
 he=json.loads((directory/'held_summary.json').read_text());assert he['cal_receipt_sha']==ca['sha'];held=read(directory,he['held_meta'],HELD);mode,lam=GRID[best]
 c=aggregate(held,mode,lam);controls=[aggregate(held,m,l) for m,l in CONTROL]
 base=next(v for v in controls if v['mode']=='global' and v['retention']==(7,8));persist=next(v for v in controls if v['mode']=='persist')
 n=c['owner_balanced']['nll'];improvement=1-n/base['owner_balanced']['nll'];persist_gain=1-n/persist['owner_balanced']['nll'];wins=sum(x['nll']<y['nll']for x,y in zip(c['owners'],base['owners'],strict=True));brier_ok=c['owner_balanced']['brier']<=base['owner_balanced']['brier']
 res=dict(status='detached_potential' if improvement>=.05 and persist_gain>=.05 and wins>=5 and brier_ok else 'potential_refusal',cal_seal_sha=s['sha'],original_held_sha=he['sha'],prior_edge_temperature_qualification_refused=he['status']=='qualification_refusal',held_candidate=c,held_controls=controls,global_nll_improvement=improvement,persist_nll_improvement=persist_gain,owners_lower_nll_than_global=wins,brier_ok=brier_ok,additional_ticks=0,physical_authority=False)
 (out/'summary.json').write_text(json.dumps(res,indent=2));print(res['status'],mode,lam,improvement,persist_gain,wins,brier_ok)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
