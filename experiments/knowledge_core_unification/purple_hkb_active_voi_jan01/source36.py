"""Fresh independent controlled hard-occlusion source fixture; no latent receipt before acquisition."""
from source35 import Observer,maskfield,mask_drop,actionset,Masks,ALL,N,IDS
from source32 import *
from sourcepair34 import triple_path
from model32 import encode_field
import itertools,numpy as np
WORLDS36={80911:(256,4,'persistent','all'),80913:(512,5,'flat','restricted'),80917:(512,6,'raw','all')}
def distinct(rng,n):
 f=uniform();ids=set(rng.choice(N,n,replace=False));rows=[]
 for j,(i,l,z) in enumerate(f.rows):
  if j in ids:l=int(rng.choice((4,59)));z=tuple(map(float,rng.dirichlet(np.ones(3)*.25)))
  rows.append((i,l,z))
 return Field(tuple(rows))
def occlusion(before,types):
 # External simulator only: lowest max actual-law separations across all rivals;
 # no chosen source/target answer label and no learned access operator.
 pred=[encode_field(law(t,before)) for t in types];sep=tuple(max(float(np.mean((a[j]-b[j])**2)) for a,b in itertools.combinations(pred,2)) for j in range(N));seen=tuple(sorted(sorted(range(N),key=lambda j:(sep[j],j))[:5]));return sum(1<<j for j in seen)
def build36(seed):
 width,depth,mode,avmode=WORLDS36[seed];rng=np.random.default_rng(seed);tag=f'voi36-held-{seed}';cc=tuple(f'{tag}-context-{i}' for i in range(4));roles=PRED[:2];xs=tuple(f'{tag}-x-{i}' for i in range(depth+1));ys=tuple(f'{tag}-y-{i}' for i in range(depth+1));objects=xs+ys;schema={p:ROLES[p] for p in roles}|{DESC[f]:DROLES for f in FACTORS}|{p:BROLE for p in BRIDGE}|{INPUT:IROLES};n=13;inputs=[f'{tag}-input-{i:03d}-{r}' for i in range(n) for r in ('before','after')];owner=KnowledgeBody(tag,list(cc)+list(roles)+list(objects)+list(BRIDGE)+list(inputs)+[DESCTARGET],schema,deep_limit=4096);axes=(cc,roles,objects);markers={f:{v:random_field(rng) for v in axis} for f,axis in zip(FACTORS,axes)}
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
  if policy=='none':acts=()
  availability[e]=acts;rec(owner,tag,e,left,p,right,maskfield(before,m.before),maskfield(after,m.after),place,groups=g)
 for t in range(3):
  before=random_field(rng);after=perturb(law(t,before),rng,.02);e=f'bridge-exemplar-{t}';k=pairkeys(tag,xs[s1],1,BRIDGE[t],BROLE,cc[0],cc[t+1]);bridge_pairs[t]=k;register(e,k,cc[0],BRIDGE[t],cc[t+1],before,after,(tag,xs[s1],1),Masks(ALL,ALL))
 # variant, target, actual pair, roster, distinct count, input drop, noise, after-mask, availability
 cases=(("occluded",0,(0,1),'pair',2,0,.02,'occluded',avmode),("occluded",2,(1,2),'pair',3,0,.03,'occluded',avmode),("occluded_partial",0,(0,2),'pair',3,3,.02,'occluded',avmode),("occluded",1,(0,1),'triple',2,0,.03,'occluded',avmode),("occluded_partial",2,(0,2),'triple',3,3,.04,'occluded',avmode),("occluded_noisy",1,(1,2),'triple',3,0,.12,'occluded',avmode),("random_mask",0,(0,1),'pair',3,1,.04,'random','all'),("unavailable",2,(0,2),'pair',3,0,.02,'occluded','none'),("mixed",None,(0,1),'pair',3,0,.02,'occluded','all'),("unknown",None,(1,2),'triple',3,0,.02,'occluded','all'),("uniform",None,(0,2),'triple',0,0,0.,'occluded','all'),("coherent_wrong",0,(0,1),'pair',3,0,.02,'occluded','all'),("weak",None,(0,2),'pair',3,0,.02,'occluded','all'))
 panel=[]
 for i,(variant,t,pair,roster,nprops,drop,noise,mask,policy) in enumerate(cases):
  types=tuple(range(3)) if roster=='triple' else pair;before=distinct(rng,nprops);actual=t if t is not None else pair[0];after=law(actual,before)
  if variant=='mixed':after=mixed(law(pair[0],before),law(pair[1],before))
  elif variant=='unknown':after=law(3,before)
  elif variant=='coherent_wrong':after=law(pair[1],before)
  after=perturb(after,rng,noise);m=Masks(mask_drop(rng,drop),occlusion(before,types) if mask=='occluded' else mask_drop(rng,3));left,right=inputs[i*2:i*2+2];e=f'paired-voi-input-{i:03d}';k=pairkeys(tag,'query-registry',0,INPUT,IROLES,left,right);register(e,k,left,INPUT,right,before,after,(tag,'query-registry',0),m,g=(0,) if variant=='weak' else (0,1),policy=policy);panel.append(dict(i=i,pair=pair,roster=roster,variant=variant,expected=t,adversarial=variant=='coherent_wrong',event=e,measurement=k))
 body=body_for(owner,schema,width,seed,mode);w=dict(seed=seed,width=width,depth=depth,mode=mode,target=0,availability_mode=avmode,tag=tag,axes=axes,markers=markers,base_fields=base,xs=xs,ys=ys,s1=s1,body=body,panel=tuple(panel),bridge_pairs=bridge_pairs)
 return w,Observer(body,events,full,availability)
