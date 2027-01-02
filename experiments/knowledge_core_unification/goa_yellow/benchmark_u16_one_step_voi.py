"""Fresh one-step author evidence VOI, exact paid observational features and abstention."""
import argparse,json,math,random
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
try:
    from .benchmark_u16_voi import load_reference,bind_hkb_read,read,question_menu,reveal,CAP,PROVIDER_FEE,PIN,Query
except ImportError:
    from benchmark_u16_voi import load_reference,bind_hkb_read,read,question_menu,reveal,CAP,PROVIDER_FEE,PIN,Query
try:
    from .benchmark_u16_multi_removal_voi import fixture,FAMILIES
except ImportError:
    from benchmark_u16_multi_removal_voi import fixture,FAMILIES
SPLITS={'fit':695101,'cal':696101,'gate':697101,'held':698101}
STATIC=('reach','completion','cheapest','pair','uniform','guarantee','terminal')
GRANT=3*CAP+PROVIDER_FEE+1+512
class Meter:
 def __init__(self):self.work=0
 def pay(self,n=1):self.work+=n
def actual_slot(w,scope,s,p,m):
 # Current actual HKB rows only; explicitly typed and scoped. No hidden provider.
 m.pay(4);role=w.schema[p];assert w.entities[s]==role.domain
 rs=w.lookup(scope,s,p);assert type(rs) is tuple
 for f in rs:
  m.pay(5);assert f.scope==scope and f.subject==s and f.role==p and w.entities[f.obj]==role.target and w.records.get(f.key)==f
 vals={f.obj for f in rs}
 if role.functional and len(vals)>1:return None
 return tuple(sorted(vals))
def guard_path_current(w,scope,sub,law,m):
 front=(sub,)
 for p in law.path:
  m.pay(len(front));n=[]
  for s in front:
   vals=actual_slot(w,scope,s,p,m)
   if not vals:return False
   n.extend(vals)
  front=tuple(sorted(set(n)));m.pay(len(n)+len(front))
 return bool(front)
def rich_features(w,scope,qs,lawset,menus,values,candidate,m):
 sub,p,typ=candidate;guaranteed=terminal=possible=guards=0
 for i,q in enumerate(qs):
  m.pay()
  if candidate not in menus[i] or values[i]:continue
  if p=='mode' and sub==q:
   # Provider contract explicitly restricts the mode range to author's FLAGS;
   # evaluate all declarations under missing guard without asserting guard truth.
   by={l.guard[1]:l for l in lawset if l.guard and l.guard[0]=='mode'};m.pay(len(lawset)+2)
   assert set(by)=={'day','night'}
   n=sum(guard_path_current(w,scope,q,by[g],m) for g in ('day','night'))
   possible+=n;guards+=2;guaranteed+=int(n==2)
  elif p in ('a','b'):
   # Only actual observed current guard, no future revealed midpoint guessed.
   gv=actual_slot(w,scope,q,'mode',m)
   if not gv or len(gv)!=1:continue
   for l in lawset:
    m.pay()
    if not l.guard or l.guard[1]!=gv[0]:continue
    cur=q
    for j,role in enumerate(l.path):
     m.pay()
     if (cur,role)==(sub,p):
      # If candidate is final slot, external typed one-row acquisition
      # closes this current observed prefix. First-slot target unknown.
      if j==len(l.path)-1:terminal+=1;guaranteed+=1
      break
     v=actual_slot(w,scope,cur,role,m)
     if not v or len(v)!=1:break
     cur=v[0]
 m.pay(5)
 return dict(guaranteed=guaranteed,terminal=terminal,guard_paths=possible,guard_total=guards)

def eval_world(core,worlds,bench,b,seed,family,held,stats):
 x=fixture(worlds,bench,seed,family,held)
 if x is None:return dict(seed=seed,family=family,eligible=False)
 split,provider,w,laws,scope,qs,removed=x;before=w.version;menus=[];vals=[];costs=[]
 for s in qs:
  r,p,c=read(b,w,laws,scope,Query(s,'h'));qm,fee=question_menu(w,scope,r);assert c+fee<=CAP
  assert all(t=='conditional' for _,t in r.values)
  menus.append(tuple(k for k in qm if k[1] in ('a','b','mode')))
  vals.append(tuple(v for v,_ in r.values));costs.append(c+fee)
 base=sum(costs);base_q=sum(bool(v) for v in vals);stats['queries']+=3;stats['work']+=base
 candidates=sorted(set(k for qm in menus for k in qm))
 cheap_fee=1+sum(len(qm) for qm in menus)+sum(3+len(qs)+len(candidates) for _ in candidates)
 rich_meter=Meter();actions=[];after_vectors=[]
 # All features computed before any external reveal. Provider never consulted.
 for key in candidates:
  qids=[i for i,qm in enumerate(menus) if key in qm and not vals[i]]
  allids=[i for i,qm in enumerate(menus) if key in qm]
  miss=min((len(menus[i]) for i in qids),default=100)
  opposite='b' if key[1]=='a' else 'a' if key[1]=='b' else ''
  f=dict(role=key[1],reach=len(qids),completion=1/miss if miss<100 else 0.0,cheapest=min((costs[i] for i in allids),default=CAP),pair=int(bool(opposite) and any(k[1]==opposite and k!=key for k in candidates)),guard=int(key[1]=='mode'))
  f.update(rich_features(w,scope,qs,laws,menus,vals,key,rich_meter));actions.append(dict(features=f))
 rich_fee=rich_meter.work;model_fee=4+2*len(candidates)
 assert cheap_fee+rich_fee+model_fee<=512
 stats['work']+=cheap_fee+rich_fee
 for key,a in zip(candidates,actions):
  rr=provider.lookup(scope,key[0],key[1]);assert len(rr)==1 and rr[0].key in removed
  nw,ext,wall=reveal(provider,w,scope,key);assert nw is not None
  after=[];post=0
  for s in qs:
   r,p,c=read(b,nw,laws,scope,Query(s,'h'));_,fee=question_menu(nw,scope,r);assert c+fee<=CAP
   assert all(t=='conditional' for _,t in r.values)
   after.append(tuple(v for v,_ in r.values));post+=c+fee
  q=sum(bool(v) for v in after);gain=q-base_q
  assert gain>=a['features']['guaranteed']>=0 # independently observed actual outcome
  assert ext+post+cheap_fee+rich_fee+model_fee<=GRANT
  a.update(gain=gain,quality=q,external=ext,post_work=post)
  after_vectors.append(after);stats['queries']+=3;stats['revisions']+=1;stats['work']+=ext+post;stats['revision_wall_ns']+=wall
 # Hidden labels for evaluation only after all counterfactual predictions.
 truth={f.subject:f.obj for f in split.hidden if f.scope==scope}
 assert sum(v==(truth[s],) for s,v in zip(qs,vals))==base_q
 for a,vec in zip(actions,after_vectors):assert sum(v==(truth[s],) for s,v in zip(qs,vec))==a['quality']
 assert w.version==before
 return dict(seed=seed,family=family,eligible=True,base_quality=base_q,base_work=base,cheap_fee=cheap_fee,rich_fee=rich_fee,model_fee=model_fee,actions=actions,removed=len(removed))

def choose(r,name):
 a=r['actions']
 if not a:return None
 if name=='uniform':return random.Random(r['seed']+761).randrange(len(a))
 if name.startswith('oracle'):return min(range(len(a)),key=lambda i:(-a[i]['gain'],a[i]['post_work']+a[i]['external'],i))
 def key(i):
  f=a[i]['features']
  if name=='reach':return -f['reach'],-f['completion'],i
  if name=='completion':return -f['completion'],f['guard'],-f['reach'],i
  if name=='cheapest':return f['cheapest'],i
  if name=='pair':return -f['pair'],-f['reach'],f['guard'],i
  if name=='guarantee':return -f['guaranteed'],-f['reach'],-f['completion'],i
  if name=='terminal':return -f['terminal'],-f['guard_paths'],-f['reach'],-f['completion'],i
  raise ValueError(name)
 return min(range(len(a)),key=key)
def fee(name,r):
 if name=='oracle_free':return 0
 if name in ('guarantee','terminal'):return r['cheap_fee']+r['rich_fee']+1
 if name in ('oracle_paid','learn'):return r['cheap_fee']+r['rich_fee']+r['model_fee']
 return r['cheap_fee']+1
def run_action(r,i,name):
 f=fee(name,r);a=r['actions'][i] if i is not None else None
 work=r['base_work']+f+(a['external']+a['post_work'] if a else 0)
 assert work<=r['base_work']+GRANT
 return dict(quality=r['base_quality']+(a['gain'] if a else 0),gain=a['gain'] if a else 0,work=work,cap=r['base_work']+GRANT,action=i)
def bucket(f):
 # Exact visible categories only. No subject/source/family/owner identity.
 return (f['guard'],f['reach'],f['guaranteed'],f['terminal'],f['guard_paths'],f['guard_total'],f['pair'],round(f['completion'],3))
def fit_table(rows):
 groups=defaultdict(lambda:defaultdict(list))
 for r in rows:
  if not r['eligible']:continue
  for a in r['actions']:groups[bucket(a['features'])][r['seed']].append(a['gain'])
 table={}
 for k,owners in groups.items():
  values=[sum(v)/len(v) for v in owners.values()];n=len(values)
  if n<6:continue
  # Owner means contain fractions. Explicit accurate summation avoids the
  # Python 3.11/3.12 change in built-in float sum; preserve frozen FIT bytes.
  mean=math.fsum(values)/n;rad=3*math.sqrt(math.log(20)/(2*n))
  table[k]=dict(mean=mean,n=n,lower=max(0,mean-rad),upper=min(3,mean+rad))
 return table
def policy(r,champ,table,threshold):
 base=choose(r,champ)
 if base is None:return None,False
 bb=table.get(bucket(r['actions'][base]['features']))
 if not bb:return base,False
 options=[]
 for i,a in enumerate(r['actions']):
  t=table.get(bucket(a['features']))
  if t and t['lower']-bb['upper']>threshold:options.append((-(t['lower']-bb['upper']),-t['mean'],i))
 return (min(options)[2],True) if options else (base,False)
def scores(rows,name,champ=None,table=None,threshold=0):
 out=[]
 for r in rows:
  if not r['eligible']:continue
  i,sw=policy(r,champ,table,threshold) if name=='learn' else (choose(r,name),False)
  z=run_action(r,i,name);z['switched']=sw;out.append((r['seed'],r['family'],z))
 return out
def metric(z):return dict(n=len(z),quality=sum(x[2]['quality'] for x in z),gain=sum(x[2]['gain'] for x in z),work=sum(x[2]['work'] for x in z),switches=sum(x[2]['switched'] for x in z))
def diff(a,b):
 g=defaultdict(lambda:[0,0]);gain=old=new=0
 for x,y in zip(a,b):
  assert x[:2]==y[:2];g[x[1]][0]+=x[2]['quality'];g[x[1]][1]+=y[2]['quality'];gain+=y[2]['quality']-x[2]['quality']
  if x[2]['quality']==y[2]['quality']:old+=x[2]['work'];new+=y[2]['work']
 return dict(gain=gain,matched_old=old,matched_new=new,matched_work_increase=(new-old)/old if old else 0,group_loss={f:v for f,v in g.items() if v[1]<v[0]})
def rank(z):m=metric(z);return -m['quality'],m['work']
def passes(base,ch):
 d=diff(base,ch);return d['gain']>=3 and not d['group_loss'] and d['matched_work_increase']<=.05
def build(core,worlds,bench,b,part):
 rs=[];stats=Counter()
 for j,fam in enumerate(FAMILIES):
  for i in range(8):
   seed=SPLITS[part]+100*j+i*7
   rs.append(eval_world(core,worlds,bench,b,seed,fam,part=='held',stats))
 return rs,dict(stats)
def run(ref):
 core,_,bench,worlds,pins=load_reference(ref);b=bind_hkb_read(core.read)
 fit,fs=build(core,worlds,bench,b,'fit');cal,cs=build(core,worlds,bench,b,'cal')
 champ=min(STATIC,key=lambda m:(rank(scores(fit,m)),m))
 headroom=all(diff(scores(rs,m),scores(rs,o))['gain']>=3 for rs in (fit,cal) for m in (champ,'guarantee') for o in ('oracle_free','oracle_paid'))
 table=fit_table(fit) if headroom else {};tries=[]
 if headroom:
  for t in (0,.1,.25):
   z=scores(cal,'learn',champ,table,t)
   if all(passes(scores(cal,m),z) for m in STATIC):tries.append((rank(z),t))
 threshold=min(tries)[1] if tries else None
 gate,gs=build(core,worlds,bench,b,'gate');gate_pass=threshold is not None and all(passes(scores(gate,m),scores(gate,'learn',champ,table,threshold)) for m in STATIC)
 held,hs=build(core,worlds,bench,b,'held')
 parts=dict(fit=fit,cal=cal,gate=gate,held=held);summary={}
 for p,rs in parts.items():
  arms={m:scores(rs,m) for m in (*STATIC,'oracle_free','oracle_paid')}
  if table and p in ('fit','cal','gate') and threshold is not None:arms['learn']=scores(rs,'learn',champ,table,threshold)
  if gate_pass and p=='held':arms['learn']=scores(rs,'learn',champ,table,threshold)
  summary[p]=dict(eligible=sum(r['eligible'] for r in rs),metrics={m:metric(a) for m,a in arms.items()},delta_champ={m:diff(arms[champ],a) for m,a in arms.items()})
 return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('U16_ONE_STEP_VOI_PROTOCOL.md').read_bytes()).hexdigest(),author_pin=PIN,source_files=pins,champion=champ,headroom_gate=headroom,learned_table=[(k,v) for k,v in sorted(table.items())],cal_threshold=threshold,gate_pass=gate_pass,research_work=dict(fit=fs,cal=cs,gate=gs,held=hs),summary=summary,parts=parts)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 d=run(a.reference);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='parts'},indent=2))
