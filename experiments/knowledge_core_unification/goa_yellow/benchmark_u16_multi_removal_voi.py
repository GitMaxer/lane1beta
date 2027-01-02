"""Fresh synthetic multi-removal of actual author-produced evidence; no head labels offered."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from itertools import combinations,product
from collections import Counter,defaultdict
try:
    from .benchmark_u16_voi import load_reference,bind_hkb_read,read,question_menu,reveal,CAP,PROVIDER_FEE,OWNER,PIN,Query
except ImportError:
    from benchmark_u16_voi import load_reference,bind_hkb_read,read,question_menu,reveal,CAP,PROVIDER_FEE,OWNER,PIN,Query
SPLITS={'fit':681001,'cal':682001,'gate':683001,'held':684001}
FAMILIES=('reciprocal','decoy','guarded_shared','mixed')
STATIC=('reach','completion','cheapest','pair','uniform')
GRANT=3*CAP+PROVIDER_FEE+1+128

def fixture(worlds,bench,seed,family,held):
 size=10000 if held else 5000;split=worlds.generate(size,seed);provider=split.visible;laws=tuple(x.law for x in bench.learn(split,seed));by={l.guard[1]:l for l in laws};rng=random.Random(seed+71)
 scopes=list(split.vocab)[2:];rng.shuffle(scopes)
 for scope in scopes:
  names=list(split.vocab[scope]);rng.shuffle(names)
  def path(s):
   g=provider.lookup(scope,s,'mode')[0];law=by[g.obj]
   r1=provider.lookup(scope,s,law.path[0])[0]
   r2=provider.lookup(scope,r1.obj,law.path[1])[0]
   return g,(r1,r2)
  inv={s:path(s) for s in names}
  if family=='mixed':
   qs=names[:3];removed=[]
   for s in qs:
    g,body=inv[s]
    if rng.random()<(.75 if held else .4):removed.append(g)
    removed.extend(rng.sample(body,rng.choice((1,2))))
   break
  found=None
  for x,y in combinations(names,2):
   gx,bx=inv[x];gy,by0=inv[y]
   if gx.obj==gy.obj:continue
   sx={f.key for f in bx};sy={f.key for f in by0}
   shared=sx&sy
   if family=='reciprocal' and len(shared)!=2:continue
   if family=='decoy' and shared:continue
   if family=='guarded_shared' and len(shared)!=1:continue
   third=next((z for z in names if z not in (x,y) and not ({f.key for f in inv[z][1]}&(sx|sy))),None)
   if third is None:continue
   found=(x,y,third);break
  if found is None:continue
  x,y,z=qs=list(found);gx,bx=inv[x];gy,by0=inv[y];gz,bz=inv[z]
  if family=='reciprocal':removed=list(bx)
  elif family=='decoy':removed=[bx[0],by0[0]]
  else:
   common={f.key for f in bx}&{f.key for f in by0}
   removed=[f for f in bx if f.key in common]+[gx if seed%2 else gy]
  removed.append(gz if seed%2==0 else bz[0]);break
 else:return None
 dedup={f.key:f for f in removed};w=provider.revise(retract=tuple(dedup))
 assert all(w.scope_versions[s]==v for l in laws for s,v in l.fit_versions)
 assert all(f.role in ('a','b','mode') and f.scope==scope for f in dedup.values())
 return split,provider,w,laws,scope,tuple(qs),frozenset(dedup)

def state(b,w,laws,scope,qs,remaining,provider,removed,history,seed,stats):
 values=[];menus=[];query_cost=[];quality=0;work=0
 for sub in qs:
  q=Query(sub,'h');r,p,cost=read(b,w,laws,scope,q);qm,fee=question_menu(w,scope,r)
  assert cost+fee<=CAP;work+=cost+fee;query_cost.append(cost+fee)
  assert all(s=='conditional' for _,s in r.values) # h never available
  vs=tuple(v for v,_ in r.values);assert len(vs)<=1
  quality+=len(vs);values.append(vs)
  menus.append(tuple(k for k in qm if k[1] in ('a','b','mode')))
 candidates=sorted(set(k for qm in menus for k in qm))
 # All candidate rows must be explicit withheld actual external visible rows.
 for sub,p,t in candidates:
  rr=provider.lookup(scope,sub,p);assert len(rr)==1 and rr[0].key in removed
 action_features=[]
 for key in candidates:
  targets=[i for i,qm in enumerate(menus) if key in qm and not values[i]]
  # Current verified missing slot frontier only. No provider lookup in policy.
  all_targets=[i for i,qm in enumerate(menus) if key in qm]
  miss=min((len(menus[i]) for i in targets),default=100)
  opposite='b' if key[1]=='a' else 'a' if key[1]=='b' else ''
  pair=int(bool(opposite) and any(k[1]==opposite and k!=key for k in candidates))
  action_features.append(dict(role=key[1],reach=len(targets),completion=1/miss if miss<100 else 0.0,cheapest=min((query_cost[i] for i in all_targets),default=CAP),pair=pair,guard=int(key[1]=='mode'),new_role=int(key[1] not in history)))
 # Meter exact explicit feature-accounting events plus dispatch base.
 fee=1+sum(len(qm) for qm in menus)+sum(3+len(qs)+len(candidates) for _ in candidates)
 assert fee<=124
 stats['queries']+=len(qs);stats['work']+=work
 node=dict(quality=quality,values=values,query_work=work,feature_fee=fee,features=action_features,actions=[],history=history)
 if not remaining:return node
 for i,key in enumerate(candidates):
  nw,ext,wall=reveal(provider,w,scope,key);assert nw is not None
  assert nw.scope_versions[scope]!=w.scope_versions[scope]
  stats['revisions']+=1;stats['revision_wall_ns']+=wall;stats['work']+=ext+fee
  nxt=state(b,nw,laws,scope,qs,remaining-1,provider,removed,history+(key[1],),seed,stats)
  charged=fee+ext+nxt['query_work'];assert charged<=GRANT
  node['actions'].append(dict(i=i,external=ext,stage_work=charged,child=nxt))
 return node

def evaluate_hidden(node,qs,truth):
 node['hidden_correct']=sum(v==(truth[q],) for q,v in zip(qs,node.pop('values')))
 assert node['hidden_correct']==node['quality']
 for a in node['actions']:evaluate_hidden(a['child'],qs,truth)

def select(node,name,seed,step,weights=None,bounds=None):
 f=node['features']
 if not f:return None
 if name=='learn':
  if bounds is not None and any(not bounds[k][0]<=x[k]<=bounds[k][1] for x in f for k in bounds):return select(node,'completion',seed,step)
  a,b,c,d=weights
  return min(range(len(f)),key=lambda i:(-(a*f[i]['reach']+b*f[i]['completion']+c*f[i]['pair']+d*f[i]['guard']),i))
 if name=='reach':return min(range(len(f)),key=lambda i:(-f[i]['reach'],-f[i]['completion'],i))
 if name=='completion':return min(range(len(f)),key=lambda i:(-f[i]['completion'],f[i]['guard'],-f[i]['reach'],i))
 if name=='cheapest':return min(range(len(f)),key=lambda i:(f[i]['cheapest'],i))
 if name=='pair':return min(range(len(f)),key=lambda i:(-f[i]['pair'],-f[i]['new_role'],-f[i]['reach'],f[i]['guard'],i))
 if name=='uniform':return random.Random(seed+step*761).randrange(len(f))
 if name=='greedy':return min(range(len(f)),key=lambda i:(-node['actions'][i]['child']['quality'],node['actions'][i]['stage_work'],i))
 raise ValueError(name)
def play(node,name,k,seed,weights=None,bounds=None):
 def run(n,left,step):
  if not left or not n['actions']:return n['quality'],0,()
  if name=='oracle':
   options=[]
   for a in n['actions']:
    q,w,s=run(a['child'],left-1,step+1);options.append((q,a['stage_work']+w,(a['i'],)+s))
   return min(options,key=lambda t:(-t[0],t[1],t[2]))
  i=select(n,name,seed,step,weights,bounds);a=n['actions'][i]
  q,w,s=run(a['child'],left-1,step+1)
  fee=4 if name=='learn' else 0;assert a['stage_work']+fee<=GRANT
  return q,a['stage_work']+fee+w,(i,)+s
 q,w,s=run(node,k,0);assert w<=k*GRANT
 return dict(quality=q,gain=q-node['quality'],work=node['query_work']+w,steps=len(s),path=s,cap=node['query_work']+k*GRANT)

def build(core,worlds,bench,b,part):
 out=[];stats=Counter()
 for j,fam in enumerate(FAMILIES):
  for i in range(4):
   seed=SPLITS[part]+100*j+i*17
   x=fixture(worlds,bench,seed,fam,part=='held')
   if x is None:out.append(dict(seed=seed,family=fam,eligible=False));continue
   split,provider,w,laws,scope,qs,removed=x;before=w.version;tree=state(b,w,laws,scope,qs,2,provider,removed,(),seed,stats)
   # All counterfactual predictions now finished; only evaluation consumes hidden heads.
   truth={f.subject:f.obj for f in split.hidden if f.scope==scope};evaluate_hidden(tree,qs,truth);assert w.version==before
   out.append(dict(seed=seed,family=fam,eligible=True,tree=tree,removed=len(removed)))
 return out,dict(stats)
def scores(rows,name,k,weights=None,bounds=None):
 return [(r['seed'],r['family'],play(r['tree'],name,k,r['seed'],weights,bounds)) for r in rows if r['eligible']]
def metric(rs):return dict(n=len(rs),quality=sum(x[2]['quality'] for x in rs),gain=sum(x[2]['gain'] for x in rs),work=sum(x[2]['work'] for x in rs),steps=sum(x[2]['steps'] for x in rs))
def diff(a,b):
 g=defaultdict(lambda:[0,0]);gain=0;cost=0
 for x,y in zip(a,b):
  assert x[:2]==y[:2];g[x[1]][0]+=x[2]['quality'];g[x[1]][1]+=y[2]['quality'];gain+=y[2]['quality']-x[2]['quality']
  if x[2]['quality']==y[2]['quality']:cost+=x[2]['work']-y[2]['work']
 return dict(gain=gain,matched_cost_saving=cost,group_loss={f:v for f,v in g.items() if v[1]<v[0]})
def rank(rs):m=metric(rs);return -m['quality'],m['work']
def best_static(fit,k):return min(STATIC,key=lambda n:(rank(scores(fit,n,k)),n))
def bound_features(rows):
 features=[]
 def scan(t):
  features.extend(t['features'])
  for a in t['actions']:scan(a['child'])
 for r in rows:
  if r['eligible']:scan(r['tree'])
 return {k:[min(v[k] for v in features),max(v[k] for v in features)] for k in ('reach','completion','pair','guard','new_role','cheapest')}
def admitted(base,challenger):
 d=diff(base,challenger);return d['gain']>=3 and not d['group_loss']
def train(fit,cal,champ):
 bounds=bound_features(fit);weights=list(product((0,1,2),(0,1,2),(-1,0,1,2),(-1,0,1,2)))
 w=min(weights,key=lambda x:(rank(scores(fit,'learn',2,x,bounds)),x))
 cand=scores(cal,'learn',2,w,bounds)
 return (dict(weights=w,bounds=bounds) if all(admitted(scores(cal,m,2),cand) for m in STATIC) else None),len(weights)
def run(ref):
 core,_,bench,worlds,pins=load_reference(ref);b=bind_hkb_read(core.read)
 fit,fs=build(core,worlds,bench,b,'fit');cal,cs=build(core,worlds,bench,b,'cal')
 champ={k:best_static(fit,k) for k in (1,2)}
 trial=all(diff(scores(rs,champ[2],2),scores(rs,'oracle',2))['gain']>=3 for rs in (fit,cal))
 model,n=train(fit,cal,champ[2]) if trial else (None,0)
 gate,gs=build(core,worlds,bench,b,'gate');gate_pass=bool(model and all(admitted(scores(gate,m,2),scores(gate,'learn',2,model['weights'],model['bounds'])) for m in STATIC))
 held,hs=build(core,worlds,bench,b,'held')
 parts=dict(fit=fit,cal=cal,gate=gate,held=held);summary={}
 for p,rs in parts.items():
  summary[p]={}
  for k in (1,2):
   arms={m:scores(rs,m,k) for m in (*STATIC,'greedy','oracle')}
   if model and (p!='held' or gate_pass) and k==2:arms['learn']=scores(rs,'learn',2,model['weights'],model['bounds'])
   summary[p][str(k)]=dict(metrics={m:metric(a) for m,a in arms.items()},delta_champion={m:diff(arms[champ[k]],a) for m,a in arms.items()},eligible=sum(r['eligible'] for r in rs))
 return dict(source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('U16_MULTI_REMOVAL_VOI_PROTOCOL.md').read_bytes()).hexdigest(),author_pin=PIN,source_files=pins,champion=champ,try_model=trial,trained_candidates=n,model=model,gate_pass=gate_pass,research_work=dict(fit=fs,cal=cs,gate=gs,held=hs),summary=summary,parts=parts)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 d=run(a.reference);Path(a.output).write_text(json.dumps(d,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in d.items() if k!='parts'},indent=2))
