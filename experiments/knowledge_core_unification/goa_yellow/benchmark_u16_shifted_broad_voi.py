"""Fixed fresh broad shifted validation, exact frozen learned policy only."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter
from fractions import Fraction as F
import benchmark_u16_tight_reach_voi as T
from benchmark_u16_switch_cohort import freeze,prepare,resolve
from benchmark_u16_voi import load_reference,bind_hkb_read,PIN
from benchmark_u16_multi_removal_voi import FAMILIES
from frozen_voi_shadow import load_frozen,suggest
N=768;BASE=751101;LEVEL=F(1,320)
def signed_risk(base,learner):
 ds=[y[2]['quality']-x[2]['quality'] for x,y in zip(base,learner)]
 n=len(ds);sw=[i for i,y in enumerate(learner) if y[2]['switched']]
 losses=sum(ds[i]<0 for i in sw);wins=sum(ds[i]>0 for i in sw)
 lo=sum((T.lower_cp(n,sum(d>=j for d in ds),LEVEL)-T.upper_cp(n,sum(d<=-j for d in ds),LEVEL) for j in (1,2,3)),F(0))
 return dict(groups=n,switched_owners=len(sw),switched_loss_owners=losses,switched_win_owners=wins,switched_tie_owners=len(sw)-losses-wins,loss_upper=float(T.upper_cp(len(sw),losses,LEVEL)),paired_mean_gain_lower=float(lo),risk_level=str(LEVEL))
def summarize(rows,champ,tab):
 arms={m:T.scores(rows,m) for m in T.STATIC};arms['learn']=T.scores(rows,'learn',champ,tab)
 base=arms[champ];learner=arms['learn'];r=signed_risk(base,learner)
 ds={m:T.diff(z,learner) for m,z in arms.items() if m!='learn'}
 bound_errors=sum(len(x.get('bound_errors',[])) for x in rows)
 qa=all(d['gain']>=3 and not d['group_loss'] and d['matched_work_increase']<=.05 for d in ds.values())
 gated=bool(bound_errors==0 and qa and r['switched_owners']>=26 and r['switched_loss_owners']==0 and r['loss_upper']<=.20)
 subset=[x for x in rows if x['oracle_subset']]
 subarms={m:T.scores(subset,m) for m in (*T.STATIC,'oracle_free','oracle_paid')};subarms['learn']=T.scores(subset,'learn',champ,tab)
 sr=T.risk(subarms[champ],subarms['learn'],subarms['oracle_paid'])
 return dict(planned=len(rows),eligible=sum(x['eligible'] for x in rows),refused=sum(not x['eligible'] for x in rows),family_counts=dict(Counter(x['family'] for x in rows)),bound_errors=bound_errors,shadow_parity=sum(x.get('shadow_parity',False) for x in rows),metrics={m:T.metric(z) for m,z in arms.items()},learn_vs_static=ds,risk=r,diagnostic_gate_pass=gated,
  by_family={f:{m:T.metric([x for x in z if x[1]==f]) for m,z in arms.items()} for f in FAMILIES},
  family_risk_descriptive={f:signed_risk([x for x in base if x[1]==f],[x for x in learner if x[1]==f]) for f in FAMILIES},
  oracle_subset=dict(planned=len(subset),eligible=sum(x['eligible'] for x in subset),metric={m:T.metric(z) for m,z in subarms.items()},delta_champion={m:T.diff(subarms[champ],z) for m,z in subarms.items()},risk_only_subset=sr))
def run(ref,path):
 champ,tab=freeze(path);policy_bytes=load_frozen(path)
 core,_,bench,worlds,pins=load_reference(ref);b=bind_hkb_read(core.read)
 rows=[];stats=Counter()
 for i in range(N):
  seed=BASE+i*13;fam=random.Random(seed+259311).choice(FAMILIES)
  r,ctx=prepare(core,worlds,bench,b,seed,fam,True,stats)
  r['oracle_subset']=i%4==0
  if not r['eligible']:rows.append(r);continue
  # Exact observable choice computed before any external outcome.
  assert all(set(a)=={'features'} for a in r['actions'])
  c=T.choose(r,champ);a,sw=T.policy(r,champ,tab)
  z=suggest(tuple(x['features'] for x in r['actions']),policy_bytes)
  assert (z.baseline_index,z.suggested_index,z.switched,z.inference_work)==(c,a,sw,r['model_fee'])
  assert not any((z.authoritative_current_view,z.hkb_write_permitted,z.execution_permitted,z.production_admitted))
  r.update(champion_action=c,policy_action=a,switched=sw,shadow_parity=True,shadow_status=z.status)
  selected={m:T.choose(r,m) for m in T.STATIC};selected['learn']=a
  r['selected_before_outcome']=selected
  ids=range(len(r['actions'])) if r['oracle_subset'] else tuple(set(selected.values()))
  resolve(r,ctx,b,ids,stats)
  r['champion_result']=T.run_action(r,c,champ);r['policy_result']=T.run_action(r,a,'learn')
  rows.append(r)
 return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('U16_SHIFTED_BROAD_VOI_PROTOCOL.md').read_bytes()).hexdigest(),shadow_source_sha256=sha256(Path(__file__).with_name('frozen_voi_shadow.py').read_bytes()).hexdigest(),policy_sha256=sha256(policy_bytes).hexdigest(),author_pin=PIN,source_files=pins,champion=champ,rows=rows,summary=summarize(rows,champ,tab),research_work=dict(stats),production_admitted=False,previous_cal_veto_preserved=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--policy',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 d=run(a.reference,a.policy);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='rows'},indent=2))
