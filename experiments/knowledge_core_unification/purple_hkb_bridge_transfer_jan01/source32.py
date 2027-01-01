"""Actual paired HKB source worlds. Generator labels never enter model fit/query API."""
import numpy as np
from source29 import KnowledgeBody,Memory,BodyInterface,CodecPolicy,CompactGate,PersistentCompactGate,PersistentAtlas,SoleSurface
from fixture27 import FACTORS,DESC,DROLES,PRED,ROLES,DESCTARGET,random_field,rec,packet,EMPTY
from world import FACETS
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
from source31 import BRIDGE,BROLE,bridge_key
from public29 import FactorCue
from deep30 import PathCue
from search27 import product
FIT=(80401,80403,80409);CAL=(80411,80413);HELD={80421:(256,4,'persistent'),80423:(512,5,'flat'),80429:(512,6,'raw')}
INPUT='transfer-measurement32';IROLES=('measurement-before32','measurement-after32')
def law_params(kind):
 rng=np.random.default_rng(804000+100*kind);p=rng.permutation(len(FACETS));q=np.roll(p,1);rot=tuple(tuple(map(int,rng.permutation(3))) for _ in FACETS);rot2=tuple(tuple(map(int,rng.permutation(3))) for _ in FACETS);return tuple(map(int,p)),tuple(map(int,q)),rot,rot2
def law(kind,before):
 require(len(before.rows)==len(FACETS),'fixture law needs complete latent source measurement');p,q,rot,rot2=law_params(kind);out=[];mix=.65 if kind==2 else .5 if kind==3 else 1.
 for j,i in enumerate(FACETS):
  x=before.rows[p[j]];y=before.rows[q[j]];l=int(round(mix*x[1]+(1-mix)*y[1]));a=np.array(x[2])[list(rot[j])];b=np.array(y[2])[list(rot2[j])];z=mix*a+(1-mix)*b;z=z/z.sum();out.append((i,l,tuple(map(float,z))))
 return Field(tuple(out))
def perturb(f,rng,alpha):
 if alpha==0:return f
 j=max(1,int(round(24*alpha)));return Field(tuple((i,int(np.clip(l+rng.integers(-j,j+1),0,63)),tuple(map(float,(1-alpha)*np.asarray(z)+alpha*rng.dirichlet(np.ones(3))))) for i,l,z in f.rows))
def partial(f,rng,n):
 if not n:return f
 keep=set(rng.choice(len(f.rows),len(f.rows)-n,replace=False));return Field(tuple(x for j,x in enumerate(f.rows) if j in keep))
def mixed(a,b):
 return Field(tuple((i,int(round((l+r)/2)),tuple(map(float,(np.asarray(z)+q)/2))) for (i,l,z),(j,r,q) in zip(a.rows,b.rows,strict=True) if i==j))
def uniform():return Field(tuple((i,31,(1/3,1/3,1/3)) for i in FACETS))
def pairkeys(scope,ctx,time,p,roles,left,right):return (scope,ctx,time,p,roles[0],left,roles[1]),(scope,ctx,time,p,roles[1],right,roles[0])
def body_for(owner,schema,width,seed,mode):
 if mode=='raw':return BodyInterface(Memory.acquire(owner,tuple(schema),width=width,seed=seed),owner)
 policy=CodecPolicy(tuple(sorted(schema)),seed,representation='flat' if mode=='flat' else 'compact',locality='direct' if mode=='flat' else 'context',layout_budget=1<<25,column_cache_budget=1<<20,decision_cache_budget=1<<19)
 if mode=='persistent':PersistentAtlas.attach(owner);gate=PersistentCompactGate(owner,policy,50_000_000)
 else:require(mode=='flat','unknown carrier mode');gate=CompactGate(owner,policy,50_000_000)
 return SoleSurface(gate)
def build_pair_world(seed,split,deficient=False):
 rng=np.random.default_rng(seed);tag=f'transfer-{split}-{seed}';n=24 if split=='fit' else 12;schema={p:BROLE for p in BRIDGE};ids=[f'{tag}-sample-{i:03d}-{role}' for i in range(3*n) for role in ('origin','target','place')];owner=KnowledgeBody(tag,ids+list(BRIDGE),schema,deep_limit=4096);spec=[];i=0
 for t in range(3):
  for j in range(n):
   before=uniform() if deficient else random_field(rng);after=law(t,before)
   alpha=.02 if split=='fit' else (.02,.10,.08)[j%3];after=perturb(after,rng,alpha)
   if split=='cal' and j%3==2:before=partial(before,rng,2);after=partial(after,rng,2)
   left,right,place=ids[i*3:i*3+3];eid=f'paired-measurement-{i:03d}';rec(owner,tag,eid,left,BRIDGE[t],right,before,after,(tag,place,1));spec.append((t,pairkeys(tag,place,1,BRIDGE[t],BROLE,left,right)));i+=1
 return dict(seed=seed,split=split,tag=tag,body=body_for(owner,schema,256,seed,'flat'),spec=tuple(spec))
def build_held(seed):
 width,depth,mode=HELD[seed];rng=np.random.default_rng(seed);tag=f'transfer-held-{seed}';cc=tuple(f'{tag}-context-{i}' for i in range(4));roles=PRED[:2];xs=tuple(f'{tag}-x-{i}' for i in range(depth+1));ys=tuple(f'{tag}-y-{i}' for i in range(depth+1));objects=xs+ys;schema={p:ROLES[p] for p in roles}|{DESC[f]:DROLES for f in FACTORS}|{p:BROLE for p in BRIDGE}|{INPUT:IROLES};n=33;inputs=[f'{tag}-input-{i:03d}-{r}' for i in range(n) for r in ('before','after')];owner=KnowledgeBody(tag,list(cc)+list(roles)+list(objects)+list(BRIDGE)+list(inputs)+[DESCTARGET],schema,deep_limit=4096);axes=(cc,roles,objects);markers={f:{v:random_field(rng) for v in axis} for f,axis in zip(FACTORS,axes)}
 for c in cc[2:]:markers['context'][c]=markers['context'][cc[1]]
 for x,y in zip(xs,ys):markers['object'][y]=markers['object'][x]
 base={o:random_field(rng) for o in objects}
 for x,y in zip(xs,ys):base[y]=base[x]
 for f,axis in zip(FACTORS,axes):
  for v in axis:rec(owner,tag,'descriptor-'+v,v,DESC[f],DESCTARGET,EMPTY,markers[f][v],(tag,'registry',0))
 for c in cc:
  for seq in (xs,ys):
   for j in range(depth):rec(owner,tag,'edge-'+c+'-'+seq[j],seq[j],roles[0],seq[j+1],EMPTY,base[seq[j]],(tag,c,0))
 s1=depth//2;bridge_pairs={};bridge_fields={}
 for t in range(3):
  before=random_field(rng);after=perturb(law(t,before),rng,.02)
  if seed==80423 or seed==80429 and t>0:before=partial(before,rng,3);after=partial(after,rng,3)
  eid=f'bridge-exemplar-{t}';rec(owner,tag,eid,cc[0],BRIDGE[t],cc[t+1],before,after,(tag,xs[s1],1));bridge_pairs[t]=pairkeys(tag,xs[s1],1,BRIDGE[t],BROLE,cc[0],cc[t+1]);bridge_fields[t]=(before,after)
 panel=[];i=0
 for a,b in ((0,1),(0,2),(1,2)):
  cases=[(t,k,False) for t in (a,b) for k in ('clean','noisy','partial')]+[(a,k,False) for k in ('severe','mixed','unknown','indistinguishable')]+[(a,'coherent_wrong',True)]
  for t,k,adversarial in cases:
   before=uniform() if k=='indistinguishable' else random_field(rng);expect=t if k in ('clean','noisy','partial','coherent_wrong') else None
   after=law(b if k=='coherent_wrong' else 3 if k=='unknown' else t,before)
   if k=='mixed':after=mixed(law(a,before),law(b,before))
   alpha=.02 if k=='clean' else .12 if k=='noisy' else .08 if k=='partial' else 0
   after=perturb(after,rng,alpha)
   if k=='partial':before=partial(before,rng,2);after=partial(after,rng,2)
   if k=='severe':before=partial(before,rng,4);after=partial(after,rng,4)
   left,right=inputs[i*2:i*2+2];eid=f'paired-input-{i:03d}';rec(owner,tag,eid,left,INPUT,right,before,after,(tag,'query-registry',0))
   panel.append(dict(i=i,pair=(a,b),variant=k,expected=expect,adversarial=adversarial,measurement=pairkeys(tag,'query-registry',0,INPUT,IROLES,left,right),measurement_event=eid,fields=(before,after)));i+=1
 require(i==n,'held measurement count')
 return dict(seed=seed,width=width,depth=depth,mode=mode,tag=tag,axes=axes,markers=markers,base_fields=base,xs=xs,ys=ys,s1=s1,body=body_for(owner,schema,width,seed,mode),panel=tuple(panel),bridge_pairs=bridge_pairs,bridge_fields=bridge_fields)
def path_cue(w,pair):
 cc,roles,objects=w['axes'];r=roles[0];xs=w['xs'];qs=[]
 for j in range(w['depth']):
  if j<w['s1']:k=(cc[0],r,xs[j]);y=product(w,k)
  else:
   k=(cc[pair[0]+1],r,xs[j]);other=(cc[pair[1]+1],r,xs[j]);y=(product(w,k)+product(w,other))*.5
  markers=tuple(w['markers'][f][v] for f,v in zip(FACTORS,k));qs.append(FactorCue(w['width'],tuple(map(float,y)),markers,w['base_fields'][xs[j]]))
 return PathCue(tuple(qs))
def live(w,event):return [(pin,row) for pin,row in w['body'].owner._active.values() if row.scope==w['tag'] and row.event==event]
def revoke_event(w,event):return tuple(Revoke(_receipt(pin)) for pin,row in live(w,event))
def mutations(w):
 c0,c1,c2,c3=w['axes'][0];x=w['xs'][w['s1']];before,after=w['bridge_fields'][0];tag=w['tag']
 yield 'revoke_bridge0',revoke_event(w,'bridge-exemplar-0')
 ops=tuple(Write(packet('restored-bridge0',f'{tag}-restored-witness-{g}',c0,BRIDGE[0],c1,before,after,(tag,x,1)),None) for g in (0,1));yield 'reacquire_bridge0',ops
 yield 'weak_competitor0',(Write(packet('weak-competing-bridge0','weak-independent-witness',c0,BRIDGE[0],c2,before,after,(tag,x,1)),None),)
 yield 'revoke_weak',revoke_event(w,'weak-competing-bridge0')
 row=w['panel'][0];event=row['measurement_event'];pin,old=live(w,event)[0];yield 'revoke_measurement', (Revoke(_receipt(pin)),)
 remain=revoke_event(w,event);before,after=row['fields'];fwd,rev=row['measurement'];restore=tuple(Write(packet('restored-measurement0',f'{tag}-restore-query-{g}',fwd[5],INPUT,rev[5],before,after,(tag,'query-registry',0)),None) for g in (0,1));yield 'restore_measurement',remain+restore
 rep=KnowledgeBody.loads(w['body'].owner.dumps());ops=tuple(Write(packet('temporary-transfer-aba',f'aba-witness-{g}',c0,BRIDGE[0],c1,w['bridge_fields'][0][0],w['bridge_fields'][0][1],(tag+'-outside',x,1)),None) for g in (0,1));pins=tuple(rep.write(x.packet,expected_prior=None).receipt for x in ops);del rep
 yield 'same_cas_aba',ops+tuple(Revoke(x) for x in pins)
