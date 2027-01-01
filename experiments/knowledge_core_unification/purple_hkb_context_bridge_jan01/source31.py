import numpy as np
from source29 import KnowledgeBody,Memory,BodyInterface,CodecPolicy,CompactGate,PersistentCompactGate,PersistentAtlas,SoleSurface
from fixture27 import FACTORS,DESC,DROLES,PRED,ROLES,DESCTARGET,random_field,rec,packet,EMPTY,marker_cue
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Write,Revoke
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.contract import require
from public29 import FactorCue
from search27 import product,sparse
BRIDGE=('context-bridge-primary31','context-bridge-secondary31','context-bridge-tertiary31')
BROLE=('context-origin31','context-destination31')
SIZES={80301:(256,4),80303:(512,6),80309:(512,8)}
MODES=('raw','flat','persistent')
KINDS=('clean','switch01','switch12','two_switches012','reverse10','shortcut02','wrong_object','alias_wrong_object','context_mix','continuity_mix','role_mix','missing_role','noisy_switch','partial_switch','unknown','distant')
def build(seed,mode):
 width,depth=SIZES[seed];rng=np.random.default_rng(seed);tag='bridge-path-'+str(seed);cc=tuple(tag+'-context-'+str(i) for i in range(3));rr=PRED[:3];xs=tuple(tag+'-x-'+str(i) for i in range(depth+1));ys=tuple(tag+'-y-'+str(i) for i in range(depth+1));objects=xs+ys;schema={p:ROLES[p] for p in rr}|{DESC[f]:DROLES for f in FACTORS}|{p:BROLE for p in BRIDGE};owner=KnowledgeBody(tag,list(cc)+list(rr)+list(objects)+list(BRIDGE)+[DESCTARGET],schema,deep_limit=4096);axes=(cc,rr,objects);markers={f:{v:random_field(rng) for v in axis} for f,axis in zip(FACTORS,axes)};markers['context'][cc[1]]=markers['context'][cc[0]];markers['role'][rr[1]]=markers['role'][rr[0]];markers['role'][rr[2]]=markers['role'][rr[0]]
 for x,y in zip(xs,ys):markers['object'][y]=markers['object'][x]
 fields={};base={x:random_field(rng) for x in objects}
 for x,y in zip(xs,ys):base[y]=base[x]
 for f,axis in zip(FACTORS,axes):
  for v in axis:rec(owner,tag,'descriptor-'+v,v,DESC[f],DESCTARGET,EMPTY,markers[f][v],(tag,'registry',0))
 for c in cc:
  for seq in (xs,ys):
   for j in range(depth):
    o=seq[j];target=seq[j+1];v=base[o]
    for p in rr[:2]:
     k=(c,p,o);rec(owner,tag,'edge-'+'-'.join(k),o,p,target,EMPTY,v,(tag,c,0));fields[k]=v
 s1=max(1,depth//3);s2=max(s1+1,2*depth//3);require(s2<depth,'invalid actual bridge positions')
 bf={k:random_field(rng) for k in ('01','12','reverse','duplicate','weak','conflict','aba','alias')}
 rec(owner,tag,'bridge-primary01',cc[0],BRIDGE[0],cc[1],EMPTY,bf['01'],(tag,xs[s1],1))
 rec(owner,tag,'bridge-primary12',cc[1],BRIDGE[0],cc[2],EMPTY,bf['12'],(tag,xs[s2],1))
 require(mode in MODES,'unknown source mode')
 if mode=='raw':body=BodyInterface(Memory.acquire(owner,tuple(schema),width=width,seed=seed),owner)
 else:
  policy=CodecPolicy(tuple(sorted(schema)),seed,representation='flat' if mode=='flat' else 'compact',locality='direct' if mode=='flat' else 'context',layout_budget=1<<25,column_cache_budget=1<<20,decision_cache_budget=1<<19)
  if mode=='persistent':PersistentAtlas.attach(owner);gate=PersistentCompactGate(owner,policy,50_000_000)
  else:gate=CompactGate(owner,policy,50_000_000)
  body=SoleSurface(gate)
 return dict(seed=seed,width=width,depth=depth,tag=tag,axes=axes,markers=markers,fields=fields,base_fields=base,xs=xs,ys=ys,body=body,s1=s1,s2=s2,bf=bf)
def bridge_key(tag,node,channel,origin):return (tag,node,1,channel,BROLE[0],origin,BROLE[1])
def writes(w,event,origin,channel,dest,node,field,groups=(0,1)):
 return tuple(Write(packet(event,f'{w["tag"]}-bridge-witness-{g}-{event}',origin,channel,dest,EMPTY,field,(w['tag'],node,1)),None) for g in groups)
def byevent(w,event):return [(pin,row) for pin,row in w['body'].owner._active.values() if row.scope==w['tag'] and row.event==event]
def revoke(w,event):return tuple(Revoke(_receipt(pin)) for pin,row in byevent(w,event))
def rev(w,event,new):
 return tuple(Write(packet(event,row.group,row.left,row.predicate,new,EMPTY,w['bf']['01'],(row.scope,row.context,row.time),revision=row.revision+1),row.revision) for pin,row in byevent(w,event))
def mutations(w):
 c0,c1,c2=w['axes'][0];x=w['xs'][w['s1']];bf=w['bf']
 yield 'duplicate_witness',writes(w,'bridge-primary01',c0,BRIDGE[0],c1,x,bf['01'],(2,))
 yield 'revoke_extra_witness',tuple(Revoke(_receipt(pin)) for pin,row in byevent(w,'bridge-primary01') if row.group==f'{w["tag"]}-bridge-witness-2-bridge-primary01')
 yield 'acquire_alias_bridge',writes(w,'bridge-alias01',c0,BRIDGE[1],c1,w['ys'][w['s1']],bf['alias'])
 yield 'revoke_alias_bridge',revoke(w,'bridge-alias01')
 yield 'acquire_reverse',writes(w,'bridge-reverse10',c1,BRIDGE[1],c0,x,bf['reverse'])
 yield 'revoke_reverse',revoke(w,'bridge-reverse10')
 yield 'duplicate01',writes(w,'bridge-duplicate01',c0,BRIDGE[1],c1,x,bf['duplicate'])
 yield 'weak01',writes(w,'bridge-weak01',c0,BRIDGE[2],c1,x,bf['weak'],(0,))
 yield 'revoke_weak',revoke(w,'bridge-weak01')
 yield 'revoke_duplicate',revoke(w,'bridge-duplicate01')
 yield 'conflict01',writes(w,'bridge-conflict02',c0,BRIDGE[0],c2,x,bf['conflict'])
 yield 'revoke_conflict',revoke(w,'bridge-conflict02')
 yield 'revoke_primary',revoke(w,'bridge-primary01')
 yield 'reacquire_primary',writes(w,'bridge-restored01',c0,BRIDGE[0],c1,x,bf['01'])
 yield 'revision_to02',rev(w,'bridge-restored01',c2)
 yield 'restore01',rev(w,'bridge-restored01',c1)
 rep=KnowledgeBody.loads(w['body'].owner.dumps());ops=writes(w,'bridge-temporary-aba',c0,BRIDGE[2],c2,x,bf['aba']);pins=tuple(rep.write(x.packet,expected_prior=None).receipt for x in ops);del rep
 yield 'same_cas_bridge_aba',ops+tuple(Revoke(x) for x in pins)
def panel(w):
 rng=np.random.default_rng(w['seed']+884000);c0,c1,c2=w['axes'][0];r0,r1,r2=w['axes'][1];xs,ys=w['xs'],w['ys'];s1=w['s1'];s2=w['s2'];bad=s1+1;require(bad<w['depth'],'wrong object fixture');out={}
 for kind in KINDS:
  qs=[]
  for j in range(w['depth']):
   k=(c0,r0,ys[j] if kind in ('distant','alias_wrong_object') else xs[j]);other=None
   if kind=='distant':k=(c2,r0,ys[j])
   if kind in ('switch01','noisy_switch','partial_switch','alias_wrong_object') and j>=s1:k=(c1,r0,k[2])
   if kind=='switch12':k=(c1 if j<s2 else c2,r0,xs[j])
   if kind=='two_switches012':k=(c0 if j<s1 else c1 if j<s2 else c2,r0,xs[j])
   if kind=='reverse10':k=(c1 if j<s1 else c0,r0,xs[j])
   if kind=='shortcut02' and j>=s1:k=(c2,r0,xs[j])
   if kind=='wrong_object' and j>=bad:k=(c1,r0,xs[j])
   if kind=='context_mix':other=(c1,r0,xs[j])
   if kind=='continuity_mix' and j>0:other=(c0,r0,ys[j])
   if kind=='role_mix':other=(c0,r1,xs[j])
   if kind=='missing_role' and j==s1:other=(c0,r2,xs[j])
   y=product(w,k);markers=tuple(w['markers'][f][v] for f,v in zip(FACTORS,k));content=w['base_fields'][k[2]]
   if other is not None:
    y=(y+product(w,other))*.5;require(all(a==w['markers'][f][v] for a,f,v in zip(markers,FACTORS,other)),'expected fixture descriptor aliases')
   if kind=='partial_switch' and j==s1:y=sparse(y,rng,.25,.10);markers=tuple(marker_cue(v,rng,f,.12,2) for f,v in zip(FACTORS,markers))
   if kind=='noisy_switch':y=sparse(y,rng,.65,.15);markers=tuple(marker_cue(v,rng,f,.15,1) for f,v in zip(FACTORS,markers))
   if kind=='unknown' and j==s1:y=sparse(rng.choice((-1,1),w['width']).astype(float),rng,.5);markers=tuple(random_field(rng) for _ in FACTORS)
   qs.append(FactorCue(w['width'],tuple(map(float,y)),markers,content))
  out[kind]=tuple(qs)
 return out
