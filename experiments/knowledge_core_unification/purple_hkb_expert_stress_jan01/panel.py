import numpy as np
from world import FACETS,random_field,mix,rec,descriptor_key,input_key,field_source,DROLES,IROLES,EMPTY
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import BodyInterface,Revoke
from factor import sha
SPLITS={'train':(66101,66103,66109),'cal':(66201,66207,66211),'held':(66301,66303,66309,66313)}
FACTORS=('context','role');SUP=('marker','descriptor');ROLES=('L','R')
def makecue(desc,rng,factor,domain,strength,drop):
 active=set(FACETS[:4] if factor=='context' else FACETS[4:]);active=set((FACETS[2],FACETS[3],FACETS[4],FACETS[5])) if factor=='context' and domain=='drift' else active
 reliability={i:float(i in active) for i in FACETS}
 if factor=='context' and domain in ('mid','mix25','mix75'):
  alpha={'mid':.5,'mix25':.25,'mix75':.75}[domain];reliability={i:(1-alpha)*float(i in FACETS[:4])+alpha*float(i in FACETS[2:6]) for i in FACETS}
 if domain=='third':
  reliability={i:float(i in (FACETS[0],FACETS[5],FACETS[6],FACETS[7]) if factor=='context' else i in (FACETS[0],FACETS[2],FACETS[4],FACETS[6])) for i in FACETS}
 missing=set(rng.choice(FACETS,drop,replace=False));rows=[]
 for facet,l,p in desc.rows:
  if facet in missing:continue
  rel=reliability[facet];nl=int(rng.integers(4,60));nw=rng.dirichlet(np.ones(3)*.65);sig=int(np.clip(l+rng.integers(-max(1,int(strength*20)),max(1,int(strength*20))+1),0,63));sw=(1-strength)*np.array(p)+strength*rng.dirichlet(np.ones(3));l=int(round((1-rel)*nl+rel*sig));w=tuple(map(float,(1-rel)*nw+rel*sw))
  rows.append((facet,l,w))
 return Field(tuple(rows))
def full_source(owner,key):
 q=_probe(key);f=factual(owner,q);e=owner.read(q.wire(),exhaustive=True)
 assert all(getattr(e,k)==getattr(f.evidence,k) for k in ('status','identity','anchor','events','groups','pins','intervals','facets'));return f

def create(seed,split):
 rng=np.random.default_rng(seed);tag=f'{split}-{seed}';reg=(tag,'registry',0);roles={f'{f}-descriptor':DROLES for f in FACTORS}|{f'{f}-input':IROLES for f in FACTORS}|{f'{f}-supervision':SUP for f in FACTORS};ids={f:[f'{tag}-{f}-{i}' for i in range(4)] for f in FACTORS};roles['content']=tuple(ids['role'][:2]);roles['content2']=tuple(ids['role'][2:]);names=[f'{tag}-input-{i}' for i in range(900)];contents=[f'{tag}-content-{i}' for i in range(32)];b=KnowledgeBody(tag,names+contents+sum(ids.values(),[])+['descriptor-value'],roles,deep_limit=4096);banks={};templates={};rows=[];j=0
 for fac in FACTORS:
  tm={i:random_field(rng) for i in ids[fac]};templates[fac]=tm;banks[fac]={}
  if fac=='context':
   a,b_id=ids[fac][:2];shared=dict((i,(l,p)) for i,l,p in tm[a].rows if i in FACETS[2:4]);tm[b_id]=Field(tuple((i,*(shared[i] if i in shared else (l,p))) for i,l,p in tm[b_id].rows))
  for ident,v in tm.items():rec(b,tag,'desc-'+ident,ident,f'{fac}-descriptor','descriptor-value',EMPTY,v,reg);banks[fac][ident]=field_source(b,descriptor_key(reg,fac,ident))
  def add(label,domain,kind,v):
   nonlocal j
   name=names[j];j+=1;rec(b,tag,'input-'+name,name,f'{fac}-input','descriptor-value',EMPTY,v,reg);k=input_key(reg,fac,name);f,p=field_source(b,k);sup=None;sp=()
   if label is not None and split!='held':
    rec(b,tag,'supervision-'+name,name,f'{fac}-supervision',label,EMPTY,v,reg);sup=(*reg,f'{fac}-supervision',SUP[0],name,SUP[1]);s=full_source(b,sup);assert s.evidence.status=='observed' and s.evidence.identity==label;sp=s.evidence.pins
   rows.append(dict(seed=seed,factor=fac,domain=domain,kind=kind,label=label,field=f,pins=p,key=k,supervision=sup,supervision_pins=sp))
  for dom in (('old','drift','mid') if split!='held' else ('old','drift','mix25','mix75','third')):
   for ident,v in tm.items():
    for flavor,strength,drop in (('clean',.06,0),('noisy',.23,0),('partial',.13,2)):
     for _ in range(2):add(ident,dom,flavor,makecue(v,rng,fac,dom,strength,drop))
   for i in range(8):
    add(None,dom,'unknown',makecue(random_field(rng),rng,fac,dom,.05,0));add(None,dom,'mixed',makecue(mix(tm[ids[fac][i%4]],tm[ids[fac][(i+1)%4]]),rng,fac,dom,.04,0))
   if fac=='context':
    for i in range(8):
     a,b_id=ids[fac][i%2],ids[fac][1-i%2];av=makecue(tm[a],rng,fac,'old',.04,0);bv=makecue(tm[b_id],rng,fac,'drift',.04,0);z={j:(l,p) for j,l,p in bv.rows};v=Field(tuple((j,*(z[j] if j in FACETS[4:6] else (l,p))) for j,l,p in av.rows));add(None,dom,'cross_expert_splice',v)
 content={}
 for c,ctx in enumerate(ids['context']):
  for p,pred in enumerate(('content','content2')):
   l,r=contents[(c*2+p)*2:(c*2+p)*2+2];left=random_field(rng);right=random_field(rng);rec(b,tag,'content-'+str(c)+'-'+str(p),l,pred,r,left,right,(tag,ctx,7));pair=roles[pred];content[ctx,pair[0]]=(*((tag,ctx,7)),pred,pair[0],l,pair[1]);content[ctx,pair[1]]=(*((tag,ctx,7)),pred,pair[1],r,pair[0])
 width=256 if seed%10 in (1,9) else 512;m=Memory.acquire(b,('content','content2'),width=width,seed=seed);interface=BodyInterface(m,b)
 return dict(seed=seed,interface=interface,rows=rows,banks=banks,registry=reg,content=content,width=width)

def verifyrow(w,r,training=False):
 b=w['interface'].owner;f=full_source(b,r['key']);assert f.evidence.status=='observed' and f.paired.rows==r['field'].rows and f.evidence.pins==r['pins']
 if training and r['label'] is not None:
  s=full_source(b,r['supervision']);assert s.evidence.status=='observed' and s.evidence.identity==r['label'] and s.evidence.pins==r['supervision_pins'] and s.paired.rows==f.paired.rows and len(s.evidence.pins)>=2
 return True

def dataset(worlds,domains,training=False):
 out=[]
 for w in worlds:
  w['interface']._source_ready();st=w['interface']._state();rows=[r for r in w['rows'] if r['domain'] in domains];assert all(verifyrow(w,r,training=training) for r in rows)
  for factor,bank in w['banks'].items():
   for ident,(val,pins) in bank.items():
    f=full_source(w['interface'].owner,descriptor_key(w['registry'],factor,ident));assert f.evidence.status=='observed' and f.paired.rows==val.rows and f.evidence.pins==pins
  assert st==w['interface']._state();out.append((rows,w['banks']))
 return out
