"""Deterministic source-disjoint detached world generator.

Only Observation (literal source evidence) and base_query enter the candidate.
Gold is kept separate, and never sent to atlas.observe or atlas.encode.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from typing import Any
import numpy as np

SEEDS=(5323,5347,5351)
CONFIRM_SEED=5381
FAMILIES=('local','sparse_mix','global_mix')
KNOWN=32
UNKNOWN=8
ROLES=4
CONTEXTS=4
A_DIM=6
B_DIM=8
CLASSES=4
WORLD_VERSION='R1-source-factor-2026-12-30'


def require(value:bool,message:str):
    if not value:
        raise ValueError(message)


def sha_bytes(x:bytes)->str:
    return hashlib.sha256(x).hexdigest()


def norm64(x):
    a=np.asarray(x,dtype=np.float64)
    require(a.shape==(64,) and np.all(np.isfinite(a)) and np.linalg.norm(a)>0,'nonzero 64D physical query')
    return (a/np.linalg.norm(a)).astype(np.float32)


@dataclass(frozen=True)
class Gold:
    source_id:str
    split:str
    identity:int
    role:int
    context:int
    world:str
    kind:str
    combo:tuple[int,int]
    path:tuple[int,...]
    pair_id:str|None
    direction:int|None
    a_true:tuple[float,...]
    a_measured:tuple[float,...]
    b_true:tuple[int,...]
    b_state:tuple[int,...]  # 1 positive, 0 explicit negative, -1 unknown
    relation_label:int
    opposing_label:int
    random_label:int
    twin_partner:int|None


@dataclass(frozen=True)
class Sample:
    observation:Any
    base_query:np.ndarray
    gold:Gold


class Doc:
    """Append-only UTF8 witness writer; all offsets are exact byte spans."""
    def __init__(self,Span):
        self.parts=bytearray();self.Span=Span
    def text(self,s:str):
        self.parts.extend(s.encode('utf-8','strict'))
    def token(self,s:str):
        start=len(self.parts);self.text(s);return self.Span(start,len(self.parts))
    def finish(self):return bytes(self.parts)


class World:
    def __init__(self,seed:int,family:str,api):
        require(family in FAMILIES,'known world family')
        self.seed=seed;self.family=family;self.api=api
        tag=FAMILIES.index(family)
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,tag,20261230]))
        rng=self.rng
        n=KNOWN+UNKNOWN
        self.identity_names=[f'ent_{sha_bytes(f"{seed}|{family}|{i}|anchor".encode())[:15]}' for i in range(n)]
        self.texture=rng.normal(size=(n,16));self.texture/=np.linalg.norm(self.texture,axis=1,keepdims=True)
        self.a_base=rng.uniform(-.72,.72,size=(n,A_DIM));self.b_base=rng.normal(size=(n,B_DIM))
        # Four intentionally near-identical twin pairs, distinct literal identities.
        self.twins={}
        for i in range(0,8,2):
            j=i+1;self.texture[j]=self.texture[i]+.024*rng.normal(size=16);self.texture[j]/=np.linalg.norm(self.texture[j]);self.a_base[j]=self.a_base[i];self.b_base[j]=self.b_base[i];self.twins[i]=j;self.twins[j]=i
        # Unknown IDs with same semantics as enrolled twins are decoys, but no exact anchor observed.
        for i in range(KNOWN,KNOWN+4):
            j=i-KNOWN;self.a_base[i]=self.a_base[j];self.b_base[i]=self.b_base[j];self.texture[i]=self.texture[j]+.04*rng.normal(size=16);self.texture[i]/=np.linalg.norm(self.texture[i])
        self.role_a=np.zeros((4,A_DIM));self.ctx_a=np.zeros((4,A_DIM));self.role_b=np.zeros((4,B_DIM));self.ctx_b=np.zeros((4,B_DIM));self.cross=np.zeros((4,4,A_DIM))
        if family=='sparse_mix':
            self.role_a[:,:2]=rng.normal(0,.15,size=(4,2));self.ctx_a[:,2:4]=rng.normal(0,.15,size=(4,2));self.role_b[:,:3]=rng.normal(0,.55,size=(4,3));self.ctx_b[:,3:6]=rng.normal(0,.55,size=(4,3));self.cross[:,:,-2:]=rng.normal(0,.12,size=(4,4,2))
        elif family=='global_mix':
            self.role_a=rng.normal(0,.14,size=(4,A_DIM));self.ctx_a=rng.normal(0,.14,size=(4,A_DIM));self.role_b=rng.normal(0,.45,size=(4,B_DIM));self.ctx_b=rng.normal(0,.45,size=(4,B_DIM));self.cross=rng.normal(0,.14,size=(4,4,A_DIM))
        # Actual physical input map. No target/readout label participates.
        self.mix=np.zeros((64,64))
        blocks=(16,8,16,4,4,8,8)
        start=0
        for width in blocks:
            q,_=np.linalg.qr(rng.normal(size=(width,width)));self.mix[start:start+width,start:start+width]=q;start+=width
        if family=='sparse_mix':
            # Six fixed cross-block Givens pairs; map stays orthogonal.
            for i,j,ang in [(1,42,.53),(3,45,.61),(18,43,.48),(20,46,.57),(25,40,.63),(29,41,.52)]:
                ci,si=np.cos(ang),np.sin(ang);u=self.mix[:,i].copy();v=self.mix[:,j].copy();self.mix[:,i]=ci*u+si*v;self.mix[:,j]=-si*u+ci*v
        elif family=='global_mix':self.mix,_=np.linalg.qr(rng.normal(size=(64,64)))
        require(np.max(np.abs(self.mix.T@self.mix-np.eye(64)))<1e-10,'orthogonal physical world mixer')
        # Independent gold relation law. No candidate sees these W.
        self.wa=rng.normal(0,.8,size=(A_DIM,CLASSES));self.wb=rng.normal(0,.45,size=(B_DIM,CLASSES));self.wr=rng.normal(0,.5,size=(4,CLASSES));self.wc=rng.normal(0,.5,size=(4,CLASSES));self.wrc=rng.normal(0,.35 if family=='sparse_mix' else .65 if family=='global_mix' else 0,size=(4,4,CLASSES))
        self.source_serial=0

    def true_values(self,i,r,c):
        a=np.clip(self.a_base[i]+self.role_a[r]+self.ctx_a[c]+self.cross[r,c],-.94,.94)
        b=(self.b_base[i]+self.role_b[r]+self.ctx_b[c]>=0).astype(np.int32)
        return a,b

    def _opaque_source(self):
        self.source_serial+=1
        return 'src_'+sha_bytes(self.rng.bytes(24)+self.source_serial.to_bytes(8,'little'))[:28]

    def _observation(self,source_id,i,r,c,path,a_obs,b_state,wrapper):
        api=self.api;d=Doc(api.Span)
        wrappers=(('Переданное наблюдение: ','; измерение ','; назначение ','; среда ','; ход '),('Fact source: ',' | A ',' | role ',' | scene ',' | sequence '),('Наблюдаем: ','; параметры ','; функция ','; контекст ','; затем '),('Evidence: ',' :: measurements ',' :: role ',' :: context ',' :: path '))
        pre,prop,roleword,ctxword,pathword=wrappers[wrapper%len(wrappers)]
        d.text(pre);identity=d.token(self.identity_names[i]);d.text(prop)
        aa=[];bb=[]
        for k,value in enumerate(a_obs):
            d.text(f'a{k}=');tok=f'{float(value):+.5f}';span=d.token(tok);d.text(' ');aa.append(api.AField(f'a{k}',span,-1.0,1.0,'1'))
        d.text('categories ')
        for k,value in enumerate(b_state):
            if value<0:continue
            label=f'b{k:02d}';span=d.token(label if value else '!'+label);d.text(' ');bb.append(api.BField('category',label,bool(value),span))
        d.text(roleword);role=d.token(f'role{r}');d.text(ctxword);ctx=d.token(f'ctx{c}');d.text(pathword)
        seq=[]
        for k,item in enumerate(path):
            if k:d.text(' > ')
            seq.append(d.token(f'evt{item:02d}'))
        d.text(' ; witness ');d.text(source_id)
        raw=d.finish()
        require(len(raw)<8192,'source limit')
        return api.Observation(source_id=source_id,revision=1,raw=raw,identity=identity,a=tuple(aa),b=tuple(bb),role=role,context=(ctx,),path=tuple(seq))

    def _base(self,i,r,c,path,a_obs,b_state,noise):
        rng=self.rng
        ident=2.2*self.texture[i]
        a=np.zeros(8);a[:6]=a_obs;a[6]=float(np.mean(a_obs));a[7]=float(np.std(a_obs))
        b=np.concatenate([np.where(b_state<0,0,np.where(b_state>0,.6,-.6)),.35*(b_state>=0)])
        role=np.eye(4)[r]*1.05;context=np.eye(4)[c]*.9
        bag=np.bincount(path,minlength=8).astype(float);bag/=max(1,len(path));bag*=.9
        nuisance=rng.normal(0,noise,size=8)
        latent=np.concatenate([ident,a,b,role,context,bag,nuisance])
        require(latent.shape==(64,),'fixed 64D latent')
        return norm64(latent@self.mix+rng.normal(0,noise,size=64))

    def sample(self,i,r,c,split:str,kind:str,wrapper:int,path=None,pair_id=None,direction=None,reuse=None):
        rng=self.rng;source_id=self._opaque_source();a_true,b_true=self.true_values(i,r,c)
        if path is None:
            # Same event sequence across paraphrases of the same identity/role/scene; independent of target.
            path=(int((i+r)%8),int((i*3+c+2)%8),int((r*2+c+5)%8))
        path=tuple(int(x) for x in path)
        if reuse is None:
            noise=.035 if split in ('fit','cal','fit_trajectory') else .065
            a_obs=np.round(np.clip(a_true+rng.normal(0,noise,size=A_DIM),-.999,.999),5)
            b_state=b_true.copy();b_state[rng.random(B_DIM)<.15]=-1
            # Signed evidence can be contradictory to hidden world truth with small source noise.
            flip=(rng.random(B_DIM)<.03)&(b_state>=0);b_state[flip]=1-b_state[flip]
            base=self._base(i,r,c,path,a_obs,b_state,noise)
        else:
            # Exact isolate probes deliberately hold true and measured properties,
            # physical query, and every non-manipulated factor fixed.
            a_true=np.asarray(reuse.gold.a_true);b_true=np.asarray(reuse.gold.b_true,dtype=np.int32)
            a_obs=np.asarray(reuse.gold.a_measured);b_state=np.asarray(reuse.gold.b_state,dtype=np.int32);base=reuse.base_query.copy()
        obs=self._observation(source_id,i,r,c,path,a_obs,b_state,wrapper)
        relation=int(np.argmax(a_true@self.wa+(2*b_true-1)@self.wb+self.wr[r]+self.wc[c]+self.wrc[r,c]))
        opposite=int((r%2)^(c%2)^int(a_true[0]>.0))
        random_label=int(rng.integers(CLASSES))
        g=Gold(source_id,split,i,r,c,self.family,kind,(r,c),path,pair_id,direction,tuple(map(float,a_true)),tuple(map(float,a_obs)),tuple(map(int,b_true)),tuple(map(int,b_state)),relation,opposite,random_label,self.twins.get(i))
        return Sample(obs,np.array(base,dtype=np.float32,copy=True),g)

    def build(self):
        rows=[]
        for i in range(KNOWN):
            for r in range(ROLES):
                for c in range(CONTEXTS):
                    withheld=(r+c+i)%4==0
                    if withheld:
                        for view in range(2):rows.append(self.sample(i,r,c,'held_combo','regular',view+2))
                    else:
                        for view in range(2):rows.append(self.sample(i,r,c,'fit','regular',view))
                        rows.append(self.sample(i,r,c,'cal','regular',2));rows.append(self.sample(i,r,c,'held_seen','regular',3))
        for i in range(KNOWN,KNOWN+UNKNOWN):
            for r in range(ROLES):
                for c in range(CONTEXTS):rows.append(self.sample(i,r,c,'held_unknown','regular',3))
        # Order-only probe: same semantic fields, exact same measured values/base query within each pair.
        # FIT path endpoint pairs exclude circular-distance-3 pairs; HELD uses those and new role/scene combos.
        pairs=[(u,v) for u in range(8) for v in range(u+1,8)]
        fit_pairs=[(u,v)for u,v in pairs if min(v-u,8-(v-u))!=3]
        held_pairs=[(u,v)for u,v in pairs if min(v-u,8-(v-u))==3]
        for split,allowed in [('fit_trajectory',fit_pairs),('held_trajectory',held_pairs)]:
            for i in range(KNOWN):
                for pair_index in range(2):
                    u,v=allowed[(i*3+pair_index*5)%len(allowed)];r=(i+pair_index)%4;c=(-i-r+1)%4 if split=='fit_trajectory' else (-i-r)%4
                    pid=f'{split}/{i}/{pair_index}'
                    x=self.sample(i,r,c,split,'trajectory',0,(u,v),pid,0);y=self.sample(i,r,c,split,'trajectory',0,(v,u),pid,1,reuse=x)
                    rows.extend((x,y))
        # Strict single-factor pairs, independent source observations. Base query
        # is deliberately identical within pair, isolating externally witnessed
        # role/context/path evidence from physical input variation.
        for i in range(KNOWN):
            r=2*(i%2);c=(i//2)%4;path=(i%8,(i+2)%8,(i+5)%8)
            for kind,split,r2,c2,view2 in [('role_pair','held_role_pair',r^1,c,0),('context_pair','held_context_pair',r,c^1,0),('paraphrase_pair','held_paraphrase_pair',r,c,3)]:
                pid=f'{split}/{i}';x=self.sample(i,r,c,split,kind,0,path,pid,0);y=self.sample(i,r2,c2,split,kind,view2,path,pid,1,reuse=x);rows.extend((x,y))
        self.verify(rows)
        return rows

    def verify(self,rows):
        ids=[r.gold.source_id for r in rows];require(len(ids)==len(set(ids)),'source-level split and unique evidence')
        raw_sha=[sha_bytes(r.observation.raw)for r in rows];require(len(raw_sha)==len(set(raw_sha)),'no duplicate raw source across splits')
        groups={s:{r.gold.identity for r in rows if r.gold.split==s} for s in set(r.gold.split for r in rows)}
        require(not(groups['fit']&groups['held_unknown']),'unknown identity never enrolled')
        fit={(r.gold.identity,r.gold.role,r.gold.context)for r in rows if r.gold.split in ('fit','cal')};held={(r.gold.identity,r.gold.role,r.gold.context)for r in rows if r.gold.split=='held_combo'}
        require(not(fit&held),'no held combo in FIT/CAL')
        p={}
        for x in rows:
            require(x.base_query.shape==(64,) and abs(np.linalg.norm(x.base_query)-1)<1e-6,'physical query shape/norm')
            require(not hasattr(x.observation,'target') and not hasattr(x.observation,'relation_label'),'no gold fields in observation')
            if x.gold.pair_id:
                if x.gold.pair_id in p:
                    y=p[x.gold.pair_id];require(np.array_equal(x.base_query,y.base_query) and x.gold.a_measured==y.gold.a_measured and x.gold.b_state==y.gold.b_state and x.gold.identity==y.gold.identity,'exact isolated pair controls')
                    require(x.gold.path==y.gold.path[::-1] if x.gold.kind=='trajectory' else x.gold.path==y.gold.path,'ordered pair path contract')
                    if x.gold.kind in ('role_pair','context_pair'):require(x.gold.opposing_label!=y.gold.opposing_label,'opposing pair label change')
                    if x.gold.kind=='paraphrase_pair':require(x.gold.relation_label==y.gold.relation_label,'same target across wrappers')
                else:p[x.gold.pair_id]=x
        require(len(p)==224,'balanced trajectory and isolate pairs')


def build(seed,family,api):return World(seed,family,api).build()


def dataset_receipt(rows):
    h=hashlib.sha256();counts={}
    for r in rows:
        counts[r.gold.split]=counts.get(r.gold.split,0)+1
        h.update(r.observation.raw);h.update(r.base_query.tobytes());h.update(json.dumps(r.gold.__dict__,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    return {'version':WORLD_VERSION,'sha256':h.hexdigest(),'counts':counts,'rows':len(rows)}
