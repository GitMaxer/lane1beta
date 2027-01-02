"""Frozen learned policy, prospective pre-outcome switch cohort and broad shift."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from time import perf_counter_ns
from fractions import Fraction as F
import benchmark_u16_tight_reach_voi as T
from benchmark_u16_voi import load_reference,bind_hkb_read,read,question_menu,reveal,CAP,PIN,Query
from benchmark_u16_multi_removal_voi import fixture,FAMILIES
from benchmark_u16_one_step_voi import Meter,rich_features
COHORT_BASE=726101;COHORT_N=640;BROAD_BASE=736101;BROAD_N=192
POLICY_SHA='13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b'
def freeze(path):
 raw=Path(path).read_bytes();assert sha256(raw).hexdigest()==POLICY_SHA
 p=json.loads(raw);assert sha256(Path(T.__file__).read_bytes()).hexdigest()==p['policy_source_sha256']
 return p['champion'],{tuple(k):v for k,v in p['learned_table']}
def prepare(core,worlds,bench,b,seed,fam,held,stats):
 """Identical pre-action observable state and fees as frozen T.evaluate."""
 x=fixture(worlds,bench,seed,fam,held)
 if x is None:return dict(seed=seed,family=fam,eligible=False),None
 split,provider,w,laws,scope,qs,removed=x;before=w.version;menus=[];vals=[];costs=[];sigs=[];errors=[]
 for s in qs:
  r,p,c=read(b,w,laws,scope,Query(s,'h'));qm,fee=question_menu(w,scope,r);assert c+fee<=CAP
  sig,vs,ok=T.check_receipt(w,scope,s,laws,r,stats)
  if not ok:errors.append(dict(stage='initial_receipt',query_index=len(sigs)))
  vals.append(vs);sigs.append(sig);menus.append(tuple(k for k in qm if k[1] in ('a','b','mode')));costs.append(c+fee)
 base=sum(costs);base_q=sum(bool(v) for v in vals);stats['queries']+=3;stats['work']+=base
 candidates=sorted(set(k for qm in menus for k in qm))
 cheap_fee=1+sum(len(qm) for qm in menus)+sum(3+len(qs)+len(candidates) for _ in candidates)
 rich_meter=Meter();actions=[]
 bound_fee=2+sum(len(sig)+len(laws)+2 for sig in sigs)+sum(6+len(qs) for _ in candidates)
 for key in candidates:
  qids=[i for i,qm in enumerate(menus) if key in qm and not vals[i]]
  allids=[i for i,qm in enumerate(menus) if key in qm]
  sk=key[:2];independent_reach=sum(not vals[i] and sk in sig and sig[sk][1]=='missing' for i,sig in enumerate(sigs))
  if independent_reach!=len(qids):errors.append(dict(stage='reach_mismatch',action_index=len(actions),independent=independent_reach,menu=len(qids)))
  miss=min((len(menus[i]) for i in qids),default=100)
  opposite='b' if key[1]=='a' else 'a' if key[1]=='b' else ''
  f=dict(role=key[1],reach=len(qids),completion=1/miss if miss<100 else 0.,cheapest=min((costs[i] for i in allids),default=CAP),pair=int(bool(opposite) and any(k[1]==opposite and k!=key for k in candidates)),guard=int(key[1]=='mode'))
  f.update(rich_features(w,scope,qs,laws,menus,vals,key,rich_meter));f['upper']=min(f['reach'],f['guard_paths']) if f['guard'] else f['reach']
  if not 0<=f['guaranteed']<=f['upper']:errors.append(dict(stage='deterministic_bound',action_index=len(actions)))
  actions.append(dict(features=f))
 rich_fee=rich_meter.work;model_fee=6+3*len(candidates);assert cheap_fee+rich_fee+bound_fee+model_fee<=512
 stats['work']+=cheap_fee+rich_fee+bound_fee+model_fee
 r=dict(seed=seed,family=fam,eligible=True,base_quality=base_q,base_work=base,cheap_fee=cheap_fee,rich_fee=rich_fee,bound_fee=bound_fee,model_fee=model_fee,actions=actions,removed=len(removed),bound_errors=errors)
 return r,(split,provider,w,laws,scope,qs,removed,vals,sigs,candidates,before)
def resolve(r,ctx,b,ids,stats):
 """Only after policy selection; actual original single insert, independent reread."""
 split,provider,w,laws,scope,qs,removed,vals,sigs,candidates,before=ctx;after_vectors=[];base_q=r['base_quality']
 for ai in sorted(set(i for i in ids if i is not None)):
  key=candidates[ai];a=r['actions'][ai];rr=provider.lookup(scope,key[0],key[1]);assert len(rr)==1 and rr[0].key in removed
  nw,ext,wall=reveal(provider,w,scope,key);assert nw is not None
  t=perf_counter_ns()
  same=(len(nw.records)==len(w.records)+1 and nw.records[rr[0].key]==rr[0] and all(nw.records.get(k)==v for k,v in w.records.items()) and w.schema==nw.schema and w.entities==nw.entities and all(nw.scope_versions[s]==v for l in laws for s,v in l.fit_versions))
  stats['external_census_rows']+=len(w.records)+1;stats['external_census_wall_ns']+=perf_counter_ns()-t
  if not same:r['bound_errors'].append(dict(stage='non_single_insert',action_index=ai))
  after=[];post=0;unaffected=affected=new_slots=0;sk=key[:2]
  for i,s in enumerate(qs):
   q,p,c=read(b,nw,laws,scope,Query(s,'h'));_,fee=question_menu(nw,scope,q);assert c+fee<=CAP
   sig,vs,ok=T.check_receipt(nw,scope,s,laws,q,stats)
   if not ok:r['bound_errors'].append(dict(stage='post_receipt',action_index=ai,query_index=i))
   if sk not in sigs[i]:
    unaffected+=1
    if sig!=sigs[i] or vs!=vals[i]:r['bound_errors'].append(dict(stage='unaffected_divergence',action_index=ai,query_index=i,before_slots=len(sigs[i]),after_slots=len(sig)))
   else:affected+=1;new_slots+=len(set(sig)-set(sigs[i]))
   after.append(vs);post+=c+fee
  q=sum(bool(v) for v in after);gain=q-base_q;f=a['features']
  if not f['guaranteed']<=gain<=f['upper']<=f['reach']:r['bound_errors'].append(dict(stage='gain_bound',action_index=ai,gain=gain,reach=f['reach'],upper=f['upper'],floor=f['guaranteed']))
  assert ext+post+r['cheap_fee']+r['rich_fee']+r['bound_fee']+r['model_fee']<=T.GRANT
  a.update(gain=gain,quality=q,external=ext,post_work=post,unaffected=unaffected,affected=affected,new_slots_affected=new_slots)
  after_vectors.append((ai,after));stats['queries']+=3;stats['revisions']+=1;stats['work']+=ext+post;stats['revision_wall_ns']+=wall
 truth={f.subject:f.obj for f in split.hidden if f.scope==scope}
 assert sum(v==(truth[s],) for s,v in zip(qs,vals))==base_q
 for ai,vec in after_vectors:assert sum(v==(truth[s],) for s,v in zip(qs,vec))==r['actions'][ai]['quality']
 assert w.version==before
def parity(ref,old_path,champ,tab):
 import gzip
 core,_,bench,worlds,pins=load_reference(ref);b=bind_hkb_read(core.read)
 with gzip.open(old_path,'rt') as f:old=json.load(f)
 checked=0
 for part in ('fit','cal','gate','held'):
  for family in FAMILIES:
   r=next((x for x in old['parts'][part] if x['eligible'] and x['family']==family),None)
   if r is None:continue
   n,_=prepare(core,worlds,bench,b,r['seed'],family,part=='held',Counter())
   keys=('seed','family','eligible','base_quality','base_work','cheap_fee','rich_fee','bound_fee','model_fee','removed','bound_errors')
   assert all(n[k]==r[k] for k in keys)
   assert [a['features'] for a in n['actions']]==[a['features'] for a in r['actions']]
   assert T.policy(n,champ,tab)==T.policy(r,champ,tab)
   checked+=1
 return checked
def panel(core,worlds,bench,b,champ,tab,cohort):
 n=COHORT_N if cohort else BROAD_N;base=COHORT_BASE if cohort else BROAD_BASE
 rows=[];stats=Counter()
 for i in range(n):
  seed=base+i*13;fam=random.Random(seed+259311).choice(FAMILIES)
  r,ctx=prepare(core,worlds,bench,b,seed,fam,not cohort,stats)
  if not r['eligible']:rows.append(r);continue
  # Persist explicit choice before any action outcome exists.
  assert all(set(a)=={'features'} for a in r['actions'])
  c=T.choose(r,champ);a,sw=T.policy(r,champ,tab)
  r.update(champion_action=c,policy_action=a,switched=sw)
  if sw:assert c!=a
  if not cohort or sw:
   resolve(r,ctx,b,range(len(r['actions'])) if not cohort else (c,a),stats)
   r['champion_result']=T.run_action(r,c,champ);r['policy_result']=T.run_action(r,a,'learn')
  rows.append(r)
 return rows,dict(stats)
def cohort_summary(rows):
 eligible=[r for r in rows if r['eligible']];sw=[r for r in eligible if r['switched']]
 ds=[r['policy_result']['quality']-r['champion_result']['quality'] for r in sw]
 loss=sum(d<0 for d in ds);win=sum(d>0 for d in ds);level=F(1,320)
 n=len(sw);old=sum(r['champion_result']['work'] for r in sw);new=sum(r['policy_result']['work'] for r in sw)
 matched=[r for r,d in zip(sw,ds) if d==0];mold=sum(r['champion_result']['work'] for r in matched);mnew=sum(r['policy_result']['work'] for r in matched)
 subgroup={}
 for fam in FAMILIES:
  x=[r for r in sw if r['family']==fam];z=[r['policy_result']['quality']-r['champion_result']['quality'] for r in x]
  subgroup[fam]=dict(switched=len(x),wins=sum(d>0 for d in z),losses=sum(d<0 for d in z),gain=sum(z),conditional_upper_loss=float(T.upper_cp(len(x),sum(d<0 for d in z),level)))
 return dict(planned=len(rows),eligible=len(eligible),screened_refusal=len(rows)-len(eligible),switches=n,non_switch=len(eligible)-n,champion_quality=sum(r['champion_result']['quality'] for r in sw),policy_quality=sum(r['policy_result']['quality'] for r in sw),gain=sum(ds),wins=win,losses=loss,ties=n-win-loss,champion_work=old,policy_work=new,matched_old=mold,matched_new=mnew,loss_upper=float(T.upper_cp(n,loss,level)),positive_group_lower=float(T.lower_cp(n,win,level)),paired_mean_gain_lower=float(T.lower_cp(n,win,level)-T.upper_cp(n,loss,level)),risk_level=str(level),subgroup=subgroup,
  conditional_gate=bool(n>=26 and loss==0 and sum(ds)>=3 and float(T.upper_cp(n,loss,level))<=.20 and all(x['gain']>=0 for x in subgroup.values()) and (mnew-mold)<=.05*mold))
def broad_summary(rows,champ,tab):
 z={m:T.scores(rows,m) for m in (*T.STATIC,'oracle_free','oracle_paid')};z['learn']=T.scores(rows,'learn',champ,tab)
 r=T.risk(z[champ],z['learn'],z['oracle_paid'])
 return dict(planned=len(rows),eligible=sum(r['eligible'] for r in rows),refused=sum(not r['eligible'] for r in rows),metric={m:T.metric(x) for m,x in z.items()},delta_champ={m:T.diff(z[champ],x) for m,x in z.items()},risk_descriptive_shift_only=r,by_family={f:{m:T.metric([x for x in v if x[1]==f]) for m,v in z.items()} for f in FAMILIES})
def run(ref,policy_path,previous):
 champ,tab=freeze(policy_path)
 checked=parity(ref,previous,champ,tab)
 # Fresh reference import same module object pinned by load_reference.
 core,_,bench,worlds,pins=load_reference(ref);b=bind_hkb_read(core.read)
 cr,cs=panel(core,worlds,bench,b,champ,tab,True);br,bs=panel(core,worlds,bench,b,champ,tab,False)
 errors=sum(len(r.get('bound_errors',[])) for r in cr+br)
 return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('U16_SWITCH_COHORT_PROTOCOL.md').read_bytes()).hexdigest(),policy_sha256=POLICY_SHA,author_pin=PIN,source_files=pins,preaction_parity_previous=checked,champion=champ,bound_errors=errors,cohort=cr,broad=br,cohort_summary=cohort_summary(cr),broad_summary=broad_summary(br,champ,tab),research_work=dict(cohort=cs,broad=bs),production_admitted=False,previous_cal_veto_preserved=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--policy',required=True);p.add_argument('--previous',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 d=run(a.reference,a.policy,a.previous);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k not in ('cohort','broad')},indent=2))
