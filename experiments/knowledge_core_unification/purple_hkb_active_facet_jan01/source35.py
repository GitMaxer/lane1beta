"""Fresh actual source: unobserved values never registered in original source history."""
from dataclasses import dataclass
import numpy as np
from source32 import *
from sourcepair34 import triple_path
from cover35 import ALL,N,IDS,Masks,from_pair,clean_actions
from pairs32 import read_pair
from factor import sha
WORLDS={80811:(256,4,'persistent',0,'all'),80813:(512,5,'flat',1,'restricted'),80817:(512,6,'raw',2,'unavailable')}
def maskfield(f,mask):return Field(tuple(r for r in f.rows if mask&(1<<IDS[r[0]])))
def mask_drop(rng,n):return ALL^sum(1<<int(k) for k in rng.choice(N,n,replace=False))
def actionset(m):return tuple((side,j) for side,mask in enumerate((m.before,m.after)) for j in range(N) if not mask&(1<<j))
@dataclass(frozen=True)
class Offer:
 event:str
 keys:tuple
 owner:str
 state:tuple
 fingerprint:str
 observed:Masks
 available:tuple
class Observer:
 """Fixture-only separate external provider. Plans see Offer, not hidden field values."""
 def __init__(self,body,events,full,availability):self.body=body;self.events=dict(events);self.__full=dict(full);self.__availability=dict(availability);self.issued={}
 def offer(self,event):
  require(event in self.events,'unknown actual observation offer');keys=self.events[event];pair,status=read_pair(self.body,keys);require(status=='observed','unqualified actual pair cannot acquire');m=from_pair(pair);a=tuple(x for x in self.__availability[event] if x in actionset(m));out=Offer(event,keys,self.body._namespace(),self.body._state(),pair.ref.fingerprint,m,clean_actions(m,a));self.issued[id(out)]=out;return out
 def request(self,offer,actions,budget):
  require(type(offer)is Offer and self.issued.get(id(offer)) is offer and offer.owner==self.body._namespace() and offer.state==self.body._state() and self.events[offer.event]==offer.keys,'foreign or stale actual availability offer');require(type(actions)is tuple and 0<len(actions)<=budget and all(x in offer.available for x in actions) and len(set(actions))==len(actions),'unavailable or overbudget observation request')
  pair,status=read_pair(self.body,offer.keys);require(status=='observed' and pair.ref.fingerprint==offer.fingerprint and from_pair(pair)==offer.observed,'current actual measurement differs from offer');m=offer.observed.add(actions);lat=self.__full[offer.event];w=dict(body=self.body,tag=offer.keys[0][0]);prior=live(w,offer.event);require(len(prior)==2 and len({r.group for _,r in prior})==2,'actual two source witness revisions required');ops=[];pins=[]
  for pin,row in prior:
   new=[]
   for side,(raw,levels,src,mask) in enumerate(zip((row.before,row.after),(row.before_levels,row.after_levels),lat,(m.before,m.after),strict=True)):
    level=dict(levels);rows={i:(i,level[i],p) for i,p in raw};incoming={r[0]:r for r in src.rows}
    for s,j in actions:
     if s==side:require(FACETS[j] not in rows,'duplicate measured facet');rows[FACETS[j]]=incoming[FACETS[j]]
    f=Field(tuple(sorted(rows.values())));require(sum(1<<IDS[r[0]] for r in f.rows)==mask,'external measured facets mismatch');new.append(f)
   ops.append(Write(packet(row.event,row.group,row.left,row.predicate,row.right,*new,(row.scope,row.context,row.time),revision=row.revision+1),row.revision));pins.append((row.source,row.revision))
  self.issued.pop(id(offer));return tuple(ops),dict(event=offer.event,prior_fingerprint=offer.fingerprint,prior_state=offer.state,observed_actions=actions,new_masks=(m.before,m.after),prior_receipts=pins,witnesses=2,source_authority=False)
# source Observation is actual packet parser, not a planner label
from experiments.knowledge_core_unification.hkb.contract import Observation

def build(seed):
 width,depth,mode,target,availmode=WORLDS[seed];rng=np.random.default_rng(seed);tag=f'facet35-held-{seed}';cc=tuple(f'{tag}-context-{i}' for i in range(4));roles=PRED[:2];xs=tuple(f'{tag}-x-{i}' for i in range(depth+1));ys=tuple(f'{tag}-y-{i}' for i in range(depth+1));objects=xs+ys;schema={p:ROLES[p] for p in roles}|{DESC[f]:DROLES for f in FACTORS}|{p:BROLE for p in BRIDGE}|{INPUT:IROLES};n=9;inputs=[f'{tag}-input-{i:03d}-{r}' for i in range(n) for r in ('before','after')];owner=KnowledgeBody(tag,list(cc)+list(roles)+list(objects)+list(BRIDGE)+list(inputs)+[DESCTARGET],schema,deep_limit=4096);axes=(cc,roles,objects);markers={f:{v:random_field(rng) for v in axis} for f,axis in zip(FACTORS,axes)}
 for c in cc[2:]:markers['context'][c]=markers['context'][cc[1]]
 for x,y in zip(xs,ys):markers['object'][y]=markers['object'][x]
 base={o:random_field(rng) for o in objects}
 for x,y in zip(xs,ys):base[y]=base[x]
 for f,axis in zip(FACTORS,axes):
  for v in axis:rec(owner,tag,'descriptor-'+v,v,DESC[f],DESCTARGET,EMPTY,markers[f][v],(tag,'registry',0))
 for c in cc:
  for seq in (xs,ys):
   for j in range(depth):rec(owner,tag,'edge-'+c+'-'+seq[j],seq[j],roles[0],seq[j+1],EMPTY,base[seq[j]],(tag,c,0))
 s1=depth//2;events={};full={};availability={};bridge_pairs={}
 def register(e,k,left,p,right,before,after,place,m,g=(0,1),policy='all'):
  events[e]=k;full[e]=(before,after);acts=actionset(m)
  if policy=='restricted':acts=tuple(x for i,x in enumerate(acts) if i%3!=0)
  if policy=='unavailable':acts=tuple(x for i,x in enumerate(acts) if i%3==0)[:1]
  availability[e]=acts;rec(owner,tag,e,left,p,right,maskfield(before,m.before),maskfield(after,m.after),place,groups=g)
 for t in range(3):
  before=random_field(rng);after=perturb(law(t,before),rng,.02);m=Masks(mask_drop(rng,3),mask_drop(rng,3)) if t==target else Masks(ALL,ALL);e=f'bridge-exemplar-{t}';k=pairkeys(tag,xs[s1],1,BRIDGE[t],BROLE,cc[0],cc[t+1]);bridge_pairs[t]=k;register(e,k,cc[0],BRIDGE[t],cc[t+1],before,after,(tag,xs[s1],1),m,policy=availmode)
 u=(target+1)%3;v=(target+2)%3;other=tuple(sorted((u,v)));tp=tuple(sorted((target,u)));cases=((tp,target,'partial',3,'all','pair'),(tp,u,'partial',3,'restricted','pair'),(tp,target,'partial',3,'all','triple'),(other,u,'partial',3,'all','pair'),(other,v,'partial',4,'unavailable','pair'),(other,None,'mixed',3,'all','triple'),(other,None,'unknown',3,'all','pair'),(other,target,'coherent_wrong',3,'all','triple'),(other,None,'weak',2,'all','pair'));panel=[]
 for i,(pair,t,variant,drop,policy,roster) in enumerate(cases):
  before=random_field(rng);actual=t if t is not None else pair[0];after=law(actual,before)
  if variant=='mixed':after=mixed(law(pair[0],before),law(pair[1],before))
  elif variant=='unknown':after=law(3,before)
  elif variant=='coherent_wrong':after=law(u,before)
  after=perturb(after,rng,.03);m=Masks(mask_drop(rng,drop),mask_drop(rng,drop));left,right=inputs[i*2:i*2+2];e=f'paired-facet-input-{i:03d}';k=pairkeys(tag,'query-registry',0,INPUT,IROLES,left,right);register(e,k,left,INPUT,right,before,after,(tag,'query-registry',0),m,g=(0,) if variant=='weak' else (0,1),policy=policy);panel.append(dict(i=i,pair=pair,roster=roster,variant=variant,expected=t,adversarial=variant=='coherent_wrong',event=e,measurement=k))
 body=body_for(owner,schema,width,seed,mode);w=dict(seed=seed,width=width,depth=depth,mode=mode,target=target,availability_mode=availmode,tag=tag,axes=axes,markers=markers,base_fields=base,xs=xs,ys=ys,s1=s1,body=body,panel=tuple(panel),bridge_pairs=bridge_pairs)
 return w,Observer(body,events,full,availability)
