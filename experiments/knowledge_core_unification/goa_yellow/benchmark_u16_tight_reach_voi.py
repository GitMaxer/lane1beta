"""Fresh independently checked reach theorem, owner-level exact gain tail risk."""
import argparse,json,random,math
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from fractions import Fraction as F
from time import perf_counter_ns
from benchmark_u16_voi import load_reference,bind_hkb_read,read,question_menu,reveal,CAP,PROVIDER_FEE,PIN,Query
from benchmark_u16_multi_removal_voi import fixture,FAMILIES
from benchmark_u16_one_step_voi import Meter,actual_slot,rich_features,choose as old_choose,bucket as old_bucket
SPLITS={'fit':712101,'cal':713101,'gate':714101,'held':715101}
STATIC=('reach','completion','cheapest','pair','uniform','guarantee','terminal','upper_safe')
GRANT=3*CAP+PROVIDER_FEE+1+512

# Exact CP arithmetic from goa_native/group_event_risk_certificate.py,
# standalone excerpt, no dependency on its other certificate contracts.
def _tail_leq(n,k,a,b,level):
 if a==0:return F(1)<=level
 if a==b:return k<n or F(1)<=level
 q=b-a;term=q**n;total=term
 for j in range(1,k+1):
  term=term*(n-j+1)*a//(j*q);total+=term
 return total*level.denominator<=level.numerator*b**n
def upper_cp(n,k,level,scale=10**6):
 if type(n) is not int or type(k) is not int or not 0<=k<=n or type(level) is not F or not 0<level<1 or type(scale) is not int or scale<1:raise ValueError('invalid binomial arguments')
 if n==0 or k==n:return F(1)
 lo,hi=0,scale
 while hi-lo>1:
  mid=(lo+hi)//2
  if _tail_leq(n,k,mid,scale,level):hi=mid
  else:lo=mid
 return F(hi,scale)
def lower_cp(n,k,level):return 1-upper_cp(n,n-k,level)
def ff(x):return float(x)

def demand_signature(w,scope,q,laws):
 """Independent literal directed demand replay, not prior extraction engine."""
 m=Meter();sig={}
 def slot(s,p):
  vals=actual_slot(w,scope,s,p,m)
  assert vals is not None # theorem restricted non-conflict exact path
  rs=w.lookup(scope,s,p);m.pay(1+len(rs))
  sig[s,p]=(w.schema[p].functional,'observed' if rs else 'missing',tuple(sorted((f.key,f.obj,f.scope,f.source) for f in rs)))
  return vals
 direct=slot(q,'h');out=set(direct)
 for l in laws:
  m.pay(2+len(l.path));assert l.head=='h' and 'h' not in l.path and l.guard and l.guard[0]=='mode'
  g=slot(q,l.guard[0])
  if l.guard[1] not in g:continue
  front=(q,)
  for p in l.path:
   m.pay(len(front));front=tuple(sorted({v for s in front for v in slot(s,p)}))
   if not front:break
  out.update(front)
 assert w.schema['h'].functional and len(out)<=1
 return sig,tuple(sorted(out)),m.work

def check_receipt(w,scope,q,laws,r,stats):
 sig,values,c=demand_signature(w,scope,q,laws);stats['external_literal_audit_work']+=c
 v=r.primary.extraction.view;by={e.id:e for e in v.edges}
 ss={(s.subject,s.predicate):(s.functional,s.status,tuple(sorted((e.id,e.object,e.context,e.source) for e in (by[i] for i in s.edge_ids)))) for s in v.slots}
 good=(sig==ss and set(sig)==set(r.primary.verification.required_slots) and values==tuple(v for v,_ in r.values) and r.primary.verification.independently_closed and v.generation==w.version and v.scope_version==w.scope_versions[scope] and v.context==scope)
 return sig,values,good

def evaluate(core,worlds,bench,b,seed,fam,held,stats):
 x=fixture(worlds,bench,seed,fam,held)
 if x is None:return dict(seed=seed,family=fam,eligible=False)
 split,provider,w,laws,scope,qs,removed=x;before=w.version;menus=[];vals=[];costs=[];sigs=[];errors=[]
 for s in qs:
  r,p,c=read(b,w,laws,scope,Query(s,'h'));qm,fee=question_menu(w,scope,r);assert c+fee<=CAP
  sig,vs,ok=check_receipt(w,scope,s,laws,r,stats)
  if not ok:errors.append(dict(stage='initial_receipt',query_index=len(sigs)))
  vals.append(vs);sigs.append(sig);menus.append(tuple(k for k in qm if k[1] in ('a','b','mode')));costs.append(c+fee)
 base=sum(costs);base_q=sum(bool(v) for v in vals);stats['queries']+=3;stats['work']+=base
 candidates=sorted(set(k for qm in menus for k in qm))
 cheap_fee=1+sum(len(qm) for qm in menus)+sum(3+len(qs)+len(candidates) for _ in candidates)
 rich_meter=Meter();actions=[];after_vectors=[]
 # Pre-action actual verified-current bound contract and feature calculation.
 bound_fee=2+sum(len(sig)+len(laws)+2 for sig in sigs)+sum(6+len(qs) for _ in candidates)
 for key in candidates:
  qids=[i for i,qm in enumerate(menus) if key in qm and not vals[i]]
  allids=[i for i,qm in enumerate(menus) if key in qm]
  sk=key[:2]
  independent_reach=sum(not vals[i] and sk in sig and sig[sk][1]=='missing' for i,sig in enumerate(sigs))
  if independent_reach!=len(qids):errors.append(dict(stage='reach_mismatch',action_index=len(actions),independent=independent_reach,menu=len(qids)))
  miss=min((len(menus[i]) for i in qids),default=100)
  opposite='b' if key[1]=='a' else 'a' if key[1]=='b' else ''
  f=dict(role=key[1],reach=len(qids),completion=1/miss if miss<100 else 0.,cheapest=min((costs[i] for i in allids),default=CAP),pair=int(bool(opposite) and any(k[1]==opposite and k!=key for k in candidates)),guard=int(key[1]=='mode'))
  f.update(rich_features(w,scope,qs,laws,menus,vals,key,rich_meter));f['upper']=min(f['reach'],f['guard_paths']) if f['guard'] else f['reach']
  if not 0<=f['guaranteed']<=f['upper']:errors.append(dict(stage='deterministic_bound',action_index=len(actions)))
  actions.append(dict(features=f))
 rich_fee=rich_meter.work;model_fee=6+3*len(candidates)
 assert cheap_fee+rich_fee+bound_fee+model_fee<=512
 stats['work']+=cheap_fee+rich_fee+bound_fee
 for ai,(key,a) in enumerate(zip(candidates,actions)):
  rr=provider.lookup(scope,key[0],key[1]);assert len(rr)==1 and rr[0].key in removed
  nw,ext,wall=reveal(provider,w,scope,key);assert nw is not None
  # External independent fixture census: exact one inserted Fact, all original
  # records identical, current schema/entities and law fit scopes preserved.
  t=perf_counter_ns()
  same=(len(nw.records)==len(w.records)+1 and nw.records[rr[0].key]==rr[0] and all(nw.records.get(k)==v for k,v in w.records.items()) and w.schema==nw.schema and w.entities==nw.entities and all(nw.scope_versions[s]==v for l in laws for s,v in l.fit_versions))
  stats['external_census_rows']+=len(w.records)+1;stats['external_census_wall_ns']+=perf_counter_ns()-t
  if not same:errors.append(dict(stage='non_single_insert',action_index=ai))
  after=[];post=0;unaffected=affected=new_slots=0;sk=key[:2]
  for i,s in enumerate(qs):
   r,p,c=read(b,nw,laws,scope,Query(s,'h'));_,fee=question_menu(nw,scope,r);assert c+fee<=CAP
   sig,vs,ok=check_receipt(nw,scope,s,laws,r,stats)
   if not ok:errors.append(dict(stage='post_receipt',action_index=ai,query_index=i))
   if sk not in sigs[i]:
    unaffected+=1
    if sig!=sigs[i] or vs!=vals[i]:errors.append(dict(stage='unaffected_divergence',action_index=ai,query_index=i,before_slots=len(sigs[i]),after_slots=len(sig)))
   else:
    affected+=1;new_slots+=len(set(sig)-set(sigs[i]))
   after.append(vs);post+=c+fee
  q=sum(bool(v) for v in after);gain=q-base_q;f=a['features']
  if not f['guaranteed']<=gain<=f['upper']<=f['reach']:errors.append(dict(stage='gain_bound',action_index=ai,gain=gain,reach=f['reach'],upper=f['upper'],floor=f['guaranteed']))
  assert ext+post+cheap_fee+rich_fee+bound_fee+model_fee<=GRANT
  a.update(gain=gain,quality=q,external=ext,post_work=post,unaffected=unaffected,affected=affected,new_slots_affected=new_slots)
  after_vectors.append(after);stats['queries']+=3;stats['revisions']+=1;stats['work']+=ext+post;stats['revision_wall_ns']+=wall
 truth={f.subject:f.obj for f in split.hidden if f.scope==scope}
 assert sum(v==(truth[s],) for s,v in zip(qs,vals))==base_q
 for a,vec in zip(actions,after_vectors):assert sum(v==(truth[s],) for s,v in zip(qs,vec))==a['quality']
 assert w.version==before
 return dict(seed=seed,family=fam,eligible=True,base_quality=base_q,base_work=base,cheap_fee=cheap_fee,rich_fee=rich_fee,bound_fee=bound_fee,model_fee=model_fee,actions=actions,removed=len(removed),bound_errors=errors)
def choose(r,name):
 if name=='upper_safe':
  if not r['actions']:return None
  return min(range(len(r['actions'])),key=lambda i:(r['actions'][i]['features']['upper']==0,-r['actions'][i]['features']['guaranteed'],-r['actions'][i]['features']['reach'],-r['actions'][i]['features']['terminal'],-r['actions'][i]['features']['guard_paths'],i))
 return old_choose(r,name)
def fee(name,r):
 if name=='oracle_free':return 0
 if name in ('guarantee','terminal'):return r['cheap_fee']+r['rich_fee']+1
 if name=='upper_safe':return r['cheap_fee']+r['rich_fee']+r['bound_fee']+1
 if name in ('oracle_paid','learn'):return r['cheap_fee']+r['rich_fee']+r['bound_fee']+r['model_fee']
 return r['cheap_fee']+1
def run_action(r,i,name):
 f=fee(name,r);a=r['actions'][i] if i is not None else None
 work=r['base_work']+f+(a['external']+a['post_work'] if a else 0);assert work<=r['base_work']+GRANT
 return dict(quality=r['base_quality']+(a['gain'] if a else 0),gain=a['gain'] if a else 0,work=work,cap=r['base_work']+GRANT,action=i)
def bucket(f):return old_bucket(f)+(f['upper'],)
def fit_table(rows):
 groups=defaultdict(lambda:defaultdict(list))
 for r in rows:
  if not r['eligible']:continue
  for a in r['actions']:groups[bucket(a['features'])][r['seed']].append(a['gain'])
 eligible={k:v for k,v in groups.items() if len(v)>=8}
 tests=sum(2*k[-1] for k in eligible);level=F(1,20*max(1,tests));tab={}
 for k,owners in eligible.items():
  R=k[-1];floor=k[2];n=len(owners);lo=F(0);hi=F(0);tails=[]
  for j in range(1,R+1):
   all_yes=sum(all(x>=j for x in v) for v in owners.values());any_yes=sum(any(x>=j for x in v) for v in owners.values())
   a=lower_cp(n,all_yes,level);b=upper_cp(n,any_yes,level);lo+=a;hi+=b
   tails.append(dict(j=j,n=n,all_success=all_yes,any_success=any_yes,lower=ff(a),upper=ff(b)))
  lo=max(F(floor),lo);hi=min(F(R),hi);assert lo<=hi
  tab[k]=dict(n=n,lower=ff(lo),upper=ff(hi),floor=floor,reach_upper=R,tails=tails,per_tail_level=str(level))
 return tab,tests
def policy(r,champ,tab):
 base=choose(r,champ)
 if base is None:return base,False
 bb=tab.get(bucket(r['actions'][base]['features']))
 if not bb:return base,False
 opts=[]
 for i,a in enumerate(r['actions']):
  t=tab.get(bucket(a['features']))
  if t and t['lower']>bb['upper']:opts.append((-(t['lower']-bb['upper']),i))
 return (min(opts)[1],True) if opts else (base,False)
def scores(rows,name,champ=None,tab=None):
 out=[]
 for r in rows:
  if not r['eligible']:continue
  i,sw=policy(r,champ,tab) if name=='learn' else (choose(r,name),False)
  z=run_action(r,i,name);z['switched']=sw;out.append((r['seed'],r['family'],z))
 return out
def metric(z):return dict(n=len(z),quality=sum(x[2]['quality'] for x in z),gain=sum(x[2]['gain'] for x in z),work=sum(x[2]['work'] for x in z),switches=sum(x[2]['switched'] for x in z))
def diff(a,b):
 g=defaultdict(lambda:[0,0]);gain=old=new=loss=0
 for x,y in zip(a,b):
  assert x[:2]==y[:2];g[x[1]][0]+=x[2]['quality'];g[x[1]][1]+=y[2]['quality'];gain+=y[2]['quality']-x[2]['quality'];loss+=int(y[2]['quality']<x[2]['quality'])
  if x[2]['quality']==y[2]['quality']:old+=x[2]['work'];new+=y[2]['work']
 return dict(gain=gain,loss_owners=loss,matched_old=old,matched_new=new,matched_work_increase=(new-old)/old if old else 0,group_loss={f:v for f,v in g.items() if v[1]<v[0]})
def risk(base,ch,oracle):
 ds=[y[2]['quality']-x[2]['quality'] for x,y in zip(base,ch)];n=len(ds)
 sw=[i for i,y in enumerate(ch) if y[2]['switched']];loss=sum(ds[i]<0 for i in sw)
 opp=[i for i,(x,o) in enumerate(zip(base,oracle)) if o[2]['quality']>x[2]['quality']]
 miss=sum(ch[i][2]['quality']<oracle[i][2]['quality'] for i in opp)
 # Separate group-event bounds from signed endpoint-tail mean; allocated
 # alpha .025 per CAL/GATE, divide over 2 group events + 6 signed tails.
 per=F(1,40*8);lo=sum((lower_cp(n,sum(d>=j for d in ds),per)-upper_cp(n,sum(d<=-j for d in ds),per) for j in (1,2,3)),F(0))
 return dict(groups=n,switched_owners=len(sw),switched_loss_owners=loss,loss_upper=ff(upper_cp(len(sw),loss,per)),oracle_opportunity_owners=len(opp),missed_opportunity_owners=miss,miss_upper=ff(upper_cp(len(opp),miss,per)),paired_mean_gain_lower=ff(lo),per_tail_level=str(per))
def rank(z):m=metric(z);return -m['quality'],m['work']
def gate(rows,champ,tab):
 z=scores(rows,'learn',champ,tab);ds={m:diff(scores(rows,m),z) for m in STATIC};r=risk(scores(rows,champ),z,scores(rows,'oracle_paid'))
 ok=all(d['gain']>=3 and not d['group_loss'] and d['matched_work_increase']<=.05 for d in ds.values()) and r['switched_loss_owners']==0 and r['loss_upper']<=.20
 return ok,dict(metrics=metric(z),comparisons=ds,risk=r)
def build(core,worlds,bench,b,part):
 rs=[];stats=Counter()
 for i in range(64):
  seed=SPLITS[part]+i*13;fam=random.Random(seed+259311).choice(FAMILIES)
  rs.append(evaluate(core,worlds,bench,b,seed,fam,part=='held',stats))
 return rs,dict(stats)
def run(ref):
 core,_,bench,worlds,pins=load_reference(ref);b=bind_hkb_read(core.read)
 fit,fs=build(core,worlds,bench,b,'fit');cal,cs=build(core,worlds,bench,b,'cal')
 champ=min(STATIC,key=lambda m:(rank(scores(fit,m)),m))
 bound_ok=not any(r.get('bound_errors') for rs in (fit,cal) for r in rs)
 headroom=bound_ok and all(diff(scores(rs,m),scores(rs,o))['gain']>=3 for rs in (fit,cal) for m in (champ,'guarantee','upper_safe') for o in ('oracle_free','oracle_paid'))
 tab,tests=fit_table(fit) if headroom else ({},0)
 cal_pass,cal_diag=gate(cal,champ,tab) if tab else (False,None)
 g,gs=build(core,worlds,bench,b,'gate')
 bound_ok=bound_ok and not any(r.get('bound_errors') for r in g)
 gate_pass,gate_diag=gate(g,champ,tab) if cal_pass and bound_ok else (False,None)
 held,hs=build(core,worlds,bench,b,'held')
 bound_ok=bound_ok and not any(r.get('bound_errors') for r in held)
 parts=dict(fit=fit,cal=cal,gate=g,held=held);summary={}
 for p,rs in parts.items():
  arms={m:scores(rs,m) for m in (*STATIC,'oracle_free','oracle_paid')}
  if tab and p in ('fit','cal'):arms['learn']=scores(rs,'learn',champ,tab)
  if cal_pass and p=='gate':arms['learn']=scores(rs,'learn',champ,tab)
  if gate_pass and bound_ok and p=='held':arms['learn']=scores(rs,'learn',champ,tab)
  summary[p]=dict(eligible=sum(r['eligible'] for r in rs),family_counts=dict(Counter(r['family'] for r in rs)),metrics={m:metric(a) for m,a in arms.items()},delta_champ={m:diff(arms[champ],a) for m,a in arms.items()})
 return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('U16_TIGHT_REACH_VOI_PROTOCOL.md').read_bytes()).hexdigest(),author_pin=PIN,source_files=pins,champion=champ,bound_ok=bound_ok,headroom_gate=headroom,learned_table=[(k,v) for k,v in sorted(tab.items())],cp_tests=tests,cal_pass=cal_pass,cal_diagnostic=cal_diag,gate_pass=gate_pass,gate_diagnostic=gate_diag,research_work=dict(fit=fs,cal=cs,gate=gs,held=hs),summary=summary,parts=parts)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 d=run(a.reference);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='parts'},indent=2))
