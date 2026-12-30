#!/usr/bin/env python3
"""R4 independent source-observed dyad/ordered path binding geometry.

Synthetic measured-source operators fit only literal identity/role/order and
actual sensor slices. No answer label in binding, no native language/ticks.
"""
from __future__ import annotations
import argparse,dataclasses,gzip,hashlib,json,math,resource,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from benchmark import require,sha,asha,fsha,ridge_fit,ridge_apply,class_metrics,to_json,gzip_lines

SEEDS=(5527,5531,5557)
FAMILIES=('stable_local','context_local','random_view')
KNOWN=24;UNKNOWN=6;CONTEXTS=3;ACTIONS=3;EVENTS=8;DIM=64
ROLE_DIM=20;PATH_DIM=16;RIDGE_MEASURE=.05;MAX_CAL_ERROR=.8;LOCAL_MIN_GAIN=.05;ANGLE=.35
VARIANTS=('stock','static_bag','fixed_binding','signed_vsa','learned_global','learned_local','matched_sham','aligned_permutation')
TASKS={'actor_id':24,'receiver_id':24,'actor_color':4,'receiver_color':4,'relation_additive':4,'relation_modular':4,'path_first':8,'path_last':8,'path_direction':2,'random_label':4}
PANELS=('fit','cal','held_seen','held_pair','held_order','held_joint','held_unknown')


def hcode(seed,domain,literal,dim):
    p=hashlib.sha256(json.dumps([seed,domain,literal],sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).digest();b=hashlib.shake_256(p).digest(4*dim);x=np.frombuffer(b,dtype='<u4').astype(np.float64)/(2**32-1)*2-1;return unit(x)


def unit(x):
    x=np.asarray(x,dtype=np.float64);n=float(np.linalg.norm(x));return x/n if n>1e-12 else np.zeros_like(x)


def orth(rng,n):q,_=np.linalg.qr(rng.normal(size=(n,n)));return q


@dataclasses.dataclass(frozen=True)
class Span:
    start:int;end:int
    def text(self,raw):
        require(type(self.start)is int and type(self.end)is int and 0<=self.start<self.end<=len(raw),'valid source byte span')
        return raw[self.start:self.end].decode('utf-8','strict')

@dataclasses.dataclass(frozen=True)
class Occurrence:
    identity:Span;role:Span

@dataclasses.dataclass(frozen=True)
class Source:
    source_id:str;revision:int;raw:bytes;participants:tuple[Occurrence,...];context:Span;action:Span;path:tuple[Span,...]
    def witness(self):
        require(self.revision==1 and len(self.participants)==2 and len(self.path)==2,'bounded dyad source')
        roles={p.role.text(self.raw):p.identity.text(self.raw)for p in self.participants};require(set(roles)=={'giver','receiver'}and roles['giver']!=roles['receiver'],'distinct literal role witnesses')
        require(self.path[0].end<=self.path[1].start,'actual chronological spans')
        ctx=self.context.text(self.raw);act=self.action.text(self.raw);events=tuple(x.text(self.raw)for x in self.path)
        require(ctx in tuple(f'ctx{x}'for x in range(CONTEXTS))and act in tuple(f'act{x}'for x in range(ACTIONS))and all(e in tuple(f'evt{x}'for x in range(EVENTS))for e in events)and events[0]!=events[1],'declared witnessed literal vocabulary')
        return roles['giver'],roles['receiver'],ctx,act,events
    def receipt_sha(self):
        self.witness();v=dataclasses.asdict(self);v['raw']=self.raw.decode('utf-8','strict');return sha(to_json(v).encode())

@dataclasses.dataclass(frozen=True)
class Sample:
    source:Source;base:np.ndarray;gold:dict

class Doc:
    def __init__(self):self.b=bytearray()
    def append(self,s):self.b.extend(s.encode('utf-8','strict'))
    def token(self,s):a=len(self.b);self.append(s);return Span(a,len(self.b))

class World:
    def __init__(self,seed,family):
        self.seed=seed;self.family=family;require(family in FAMILIES,'family')
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,FAMILIES.index(family),6409]));rng=self.rng
        self.names=['ent_'+sha(f'R4/{seed}/{family}/{i}'.encode())[:15]for i in range(KNOWN+UNKNOWN)];self.h=np.stack([hcode(seed,'identity',s,20)for s in self.names]);self.e=np.stack([hcode(seed,'event',f'evt{k}',16)for k in range(EVENTS)]);self.ct=np.stack([hcode(seed,'context',f'ctx{k}',8)for k in range(CONTEXTS)]);self.ac=np.stack([hcode(seed,'action',f'act{k}',8)for k in range(ACTIONS)])
        if family=='stable_local':
            rm=orth(rng,20);p0=orth(rng,16);p1=orth(rng,16);self.role_maps=[rm]*CONTEXTS;self.path_maps=[(p0,p1)]*CONTEXTS
        elif family=='context_local':self.role_maps=[orth(rng,20)for _ in range(CONTEXTS)];self.path_maps=[(orth(rng,16),orth(rng,16))for _ in range(CONTEXTS)]
        else:self.role_maps=None;self.path_maps=None
        # Independent teacher hidden entity properties, never seen in binding maps.
        tr=np.random.default_rng(np.random.SeedSequence([seed,FAMILIES.index(family),734821]));self.color=tr.integers(4,size=KNOWN+UNKNOWN);self.a=tr.normal(size=(KNOWN+UNKNOWN,3));self.b=tr.choice([-1.,1.],size=(KNOWN+UNKNOWN,4));self.wa=tr.normal(size=(3,4));self.wb=tr.normal(size=(4,4));self.wc=tr.normal(0,.5,size=(CONTEXTS,4));self.wp=tr.normal(0,.5,size=(ACTIONS,4));self.wd=tr.normal(0,.3,size=(2,4));self.teacher_rng=tr;self.serial=0
    def source(self,i,j,c,a,path,view):
        self.serial+=1;sid='src_'+sha(self.rng.bytes(24)+self.serial.to_bytes(8,'little'))[:28];d=Doc();wrappers=(('Наблюдение: ','; участник ','; сцена ','; действие ','; путь '),('Evidence: ',' ; next person ','; context ','; act ','; sequence '),('Свидетельство: ','; второй ','; контекст ','; предикат ','; порядок '),('Fact: ',' and ',' in scene ',' action ',' during '));pre,sep,cw,aw,pw=wrappers[view%4]
        d.append(pre);r0=d.token('giver');d.append(' ');id0=d.token(self.names[i]);d.append(sep);r1=d.token('receiver');d.append(' ');id1=d.token(self.names[j]);d.append(cw);ctx=d.token(f'ctx{c}');d.append(aw);act=d.token(f'act{a}');d.append(pw);e0=d.token(f'evt{path[0]}');d.append(' > ');e1=d.token(f'evt{path[1]}');d.append(' ; receipt ');d.append(sid)
        src=Source(sid,1,bytes(d.b),(Occurrence(id0,r0),Occurrence(id1,r1)),ctx,act,(e0,e1));require(src.witness()==(self.names[i],self.names[j],f'ctx{c}',f'act{a}',(f'evt{path[0]}',f'evt{path[1]}')),'exact witness')
        return src
    def physical(self,i,j,c,a,path,view):
        rng=self.rng;sy=unit(self.h[i]+self.h[j]);diff=unit(self.h[i]-self.h[j]);ctx=unit(self.ct[c]+self.ac[a]);u,v=path
        if self.family=='random_view':role=unit(rng.normal(size=20));p=unit(rng.normal(size=16))
        else:role=unit(diff@self.role_maps[c]);p=unit(self.e[u]@self.path_maps[c][0]+self.e[v]@self.path_maps[c][1])
        noise=.025 if view<2 else .045
        q=np.concatenate([sy,role,ctx,p]);return unit(q+rng.normal(0,noise,size=64)).astype(np.float32)
    def sample(self,u,v,c,a,path,split,orient,order,view,group):
        i,j=(u,v)if orient==0 else(v,u);p=path if order==0 else path[::-1];src=self.source(i,j,c,a,p,view);q=self.physical(i,j,c,a,p,view)
        direction=int(p[0]>p[1]);add=int(np.argmax(self.a[i]@self.wa+self.b[j]@self.wb+self.wc[c]+self.wp[a]+self.wd[direction]));mod=(int(self.color[i])+2*int(self.color[j])+a+c+direction)%4
        gold=dict(source_id=src.source_id,split=split,pair_group=group,participant_bag=(u,v),path_bag=tuple(sorted(path)),context=c,action=a,orientation=orient,order=order,view=view,actor_id=i,receiver_id=j,actor_color=int(self.color[i]),receiver_color=int(self.color[j]),relation_additive=add,relation_modular=mod,path_first=p[0],path_last=p[1],path_direction=direction,random_label=int(self.teacher_rng.integers(4)),all_known=i<KNOWN and j<KNOWN,role_pair=f'{split}/{group}/{c}/{a}/{path}/{order}/{view}',path_pair=f'{split}/{group}/{c}/{a}/{path}/{orient}/{view}',paraphrase_pair=f'{split}/{group}/{c}/{a}/{path}/{orient}/{order}')
        return Sample(src,q,gold)
    def build(self):
        pairs=[(i,j)for i in range(KNOWN)for j in range(i+1,KNOWN)];groups={'fit':[],'cal':[],'held':[]}
        for i,j in pairs:
            h=int.from_bytes(hashlib.sha256(f'{self.seed}|dyad|{i}|{j}'.encode()).digest()[:8],'little')%5;groups['fit'if h<3 else'cal'if h==3 else'held'].append((i,j))
        pp=[(u,v)for u in range(EVENTS)for v in range(u+1,EVENTS)];fp=[p for p in pp if min(p[1]-p[0],8-(p[1]-p[0]))in (1,2)];cp=[p for p in pp if min(p[1]-p[0],8-(p[1]-p[0]))==4];hp=[p for p in pp if min(p[1]-p[0],8-(p[1]-p[0]))==3]
        rows=[]
        def panel(split,dyads,paths,views):
            for i,j in dyads:
                c=(i+j+self.seed)%CONTEXTS;a=(3*i+j+self.seed)%ACTIONS;p=paths[(17*i+11*j+self.seed)%len(paths)];group=f'{i}:{j}'
                for orient in (0,1):
                    for order in (0,1):
                        for view in views:rows.append(self.sample(i,j,c,a,p,split,orient,order,view,group))
        panel('fit',groups['fit'],fp,(0,));panel('cal',groups['cal'],cp,(1,));panel('held_seen',groups['fit'],fp,(2,3));panel('held_pair',groups['held'],fp,(2,3));panel('held_order',groups['fit'],hp,(2,3));panel('held_joint',groups['held'],hp,(2,3));panel('held_unknown',[(i,KNOWN+i%UNKNOWN)for i in range(KNOWN)],hp,(2,3))
        self.verify(rows);return rows
    def verify(self,rows):
        ids=[r.source.source_id for r in rows];require(len(ids)==len(set(ids)),'unique source receipts');require(len({r.source.receipt_sha()for r in rows})==len(rows),'unique canonical source receipts')
        fit=[r.gold for r in rows if r.gold['split']=='fit'];cal=[r.gold for r in rows if r.gold['split']=='cal'];joint=[r.gold for r in rows if r.gold['split']=='held_joint']
        require({v['actor_id'] for v in fit}==set(range(KNOWN))and {v['receiver_id']for v in fit}==set(range(KNOWN)),'all known identities both roles in FIT')
        require(not({v['pair_group']for v in fit+cal}&{v['pair_group']for v in joint}),'novel unordered pair group no fit/cal');require(not({v['path_bag']for v in fit+cal}&{v['path_bag']for v in joint}),'novel unordered path bag no fit/cal');require(not({v['pair_group']for v in fit}&{v['pair_group']for v in cal}),'FIT/CAL pair group disjoint');require(not({v['path_bag']for v in fit}&{v['path_bag']for v in cal}),'FIT/CAL path group disjoint')
        for r in rows:require(r.base.shape==(64,)and abs(float(np.linalg.norm(r.base))-1)<1e-6,'finite unit64 measured source');require(r.source.witness()[0]==self.names[r.gold['actor_id']]and r.source.witness()[1]==self.names[r.gold['receiver_id']],'gold scorer and observed occurrence contract')

class Binding:
    """Role/path operators fitted to measured physical channels only."""
    def __init__(self,seed):
        self.seed=seed;g=np.random.default_rng(np.random.SeedSequence([seed,21019]));self.rp=[g.permutation(20)for _ in range(2)];self.rs=[g.choice([-1.,1.],size=20)for _ in range(2)];self.pp=[g.permutation(16)for _ in range(2)];self.ps=[g.choice([-1.,1.],size=16)for _ in range(2)];self.perm=np.concatenate([np.arange(20),20+g.permutation(44)]);self.sign=np.concatenate([np.ones(20),g.choice([-1.,1.],size=44)]);self.model={};self.qual=[];self.enrolled=set();self.fit_source_ids=();self.cal_source_ids=();self.map_bytes={}
    def factors(self,source):
        i,j,c,a,p=source.witness();h0=hcode(self.seed,'identity',i,20);h1=hcode(self.seed,'identity',j,20);q0=hcode(self.seed,'event',p[0],16);q1=hcode(self.seed,'event',p[1],16);ctx=unit(hcode(self.seed,'context',c,8)+hcode(self.seed,'action',a,8));return i,j,c,a,p,h0,h1,q0,q1,ctx
    def semantic_key(self,source):i,j,c,a,p=source.witness();return (i,j,c,a,p)
    @staticmethod
    def _ridge(X,Y):return np.linalg.solve(X.T@X+RIDGE_MEASURE*np.eye(X.shape[1]),X.T@Y)
    @staticmethod
    def _error(X,Y,W):
        if not len(X):return float('inf')
        den=float(np.sum(Y*Y));return float(np.sum((X@W-Y)**2)/max(den,1e-12))
    def measure_rows(self,sources):
        # No Gold passed here. Caller provides list[(source, measured64)] from allowed partition.
        by_key={};path=[];sym=[]
        for source,q in sources:
            i,j,c,a,p,h0,h1,e0,e1,ctx=self.factors(source);key=(i,j,c,a,p)
            # FIT/CAL each has one wrapper/view per dyad/path direction.
            require(key not in by_key,'duplicate semantic measurement in admitted split');by_key[key]=(source,q,h0,h1,c)
            group=tuple(sorted((i,j)));path.append((c,group,np.concatenate([e0,e1])/math.sqrt(2),np.asarray(q[48:],float),source.source_id))
        for key,(source,q,h0,h1,c)in sorted(by_key.items()):
            i,j,ctx,a,p=key
            if i>=j:continue
            rev=(j,i,ctx,a,p);require(rev in by_key,'complete measured role-swap pair');s1,q1,*_=by_key[rev]
            sym.append((c,(i,j),unit(h0-h1),(np.asarray(q[20:40],float)-np.asarray(q1[20:40],float))/2,(source.source_id,s1.source_id)))
        return {'role':sym,'path':path}
    def fit(self,fit,cal):
        require(not({s.source_id for s,q in fit}&{s.source_id for s,q in cal}),'source split disjoint');self.fit_source_ids=tuple(sorted(s.source_id for s,q in fit));self.cal_source_ids=tuple(sorted(s.source_id for s,q in cal));self.enrolled={x for s,q in fit for x in s.witness()[:2]};require(len(self.enrolled)==KNOWN,'exact enrolled anchors')
        f=self.measure_rows(fit);k=self.measure_rows(cal)
        for kind in ('role','path'):
            def mat(raw,c=None):
                z=[v for v in raw if c is None or v[0]==c];return np.stack([v[2]for v in z]),np.stack([v[3]for v in z]),len(set(v[1]for v in z)),[v[4]for v in z]
            X,Y,nf,fs=mat(f[kind]);U,V,nc,cs=mat(k[kind]);W=self._ridge(X,Y);err=self._error(U,V,W);ok=nf>=8 and nc>=4 and err<=MAX_CAL_ERROR
            key=f'{kind}/global';self.qual.append(dict(key=key,fit_groups=nf,cal_groups=nc,fit_rows=len(X),cal_rows=len(U),cal_error=err,qualified=ok,fit_sources=fs,cal_sources=cs,coefficients=int(W.size)))
            if ok:self.model[key]=W
            for c in range(CONTEXTS):
                ctx=f'ctx{c}';X,Y,nf,fs=mat(f[kind],ctx);U,V,nc,cs=mat(k[kind],ctx);M=self._ridge(X,Y);err=self._error(U,V,M);glob=self._error(U,V,W)if ok else 1.;okc=nf>=8 and nc>=4 and err<=MAX_CAL_ERROR and glob-err>=LOCAL_MIN_GAIN
                key=f'{kind}/{ctx}';self.qual.append(dict(key=key,fit_groups=nf,cal_groups=nc,fit_rows=len(X),cal_rows=len(U),cal_error=err,shared_cal_error=glob,qualified=okc,fit_sources=fs,cal_sources=cs,coefficients=int(M.size)))
                if okc:self.model[key]=M
        for k,m in self.model.items():self.map_bytes[k]=dict(shape=list(m.shape),sha256=fsha(m),b64=__import__('base64').b64encode(np.asarray(m,dtype='<f8').tobytes()).decode())
        return self.snapshot()
    def snapshot(self):
        return dict(fit_source_ids=self.fit_source_ids,cal_source_ids=self.cal_source_ids,enrolled=sorted(self.enrolled),qualified_maps=self.map_bytes,qualification=self.qual,actual_active_coefficients=sum(x.size for x in self.model.values()),global_coefficients=sum(x.size for k,x in self.model.items()if k.endswith('/global')),local_extra_coefficients=sum(x.size for k,x in self.model.items()if not k.endswith('/global')),held_fit=False)
    def _map(self,kind,ctx,local):
        if local and f'{kind}/{ctx}'in self.model:return self.model[f'{kind}/{ctx}'],ctx
        if f'{kind}/global'in self.model:return self.model[f'{kind}/global'],'global'
        return None,'fixed'
    def _fixed(self,source):
        i,j,c,a,p,h0,h1,e0,e1,ctx=self.factors(source);return chart(unit(h0+h1),unit(h0-h1),ctx,unit(e0+.55*e1))
    def encode(self,source,base,variant,space):
        require(variant in VARIANTS and space in ('typed64','physical64'),'known variant/space');i,j,c,a,p,h0,h1,e0,e1,ctx=self.factors(source);anchor=unit(h0+h1);known=i in self.enrolled and j in self.enrolled;route={'role':'fixed','path':'fixed'}
        if variant=='stock':v=np.asarray(base,dtype=np.float64).copy();route={'role':'stock','path':'stock'}
        elif variant=='static_bag':v=chart(anchor,np.zeros(20),ctx,unit(e0+e1));route={'role':'bag','path':'bag'}
        elif variant=='fixed_binding':v=self._fixed(source)
        elif variant=='signed_vsa':v=chart(anchor,unit(h0[self.rp[0]]*self.rs[0]+h1[self.rp[1]]*self.rs[1]),ctx,unit(e0[self.pp[0]]*self.ps[0]+e1[self.pp[1]]*self.ps[1]));route={'role':'signed_vsa','path':'signed_vsa'}
        else:
            local=variant!='learned_global';R,rr=self._map('role',c,local);P,pr=self._map('path',c,local);diff=unit(h0-h1);order=np.concatenate([e0,e1])/math.sqrt(2);role=diff if R is None else unit(diff@R);path=unit(e0+.55*e1)if P is None else unit(order@P)
            if not np.any(role):role=diff;rr='fixed_zero_fallback'
            if not np.any(path):path=unit(e0+.55*e1);pr='fixed_zero_fallback'
            v=chart(anchor,role,ctx,path);route={'role':rr,'path':pr}
            if variant=='matched_sham':
                fixed=self._fixed(source);v=semantic_sham(fixed,v,self.seed,self.semantic_key(source));route={'role':'matched_sham_'+rr,'path':'matched_sham_'+pr}
            if variant=='aligned_permutation':v=v[self.perm]*self.sign;route={'role':'permuted_'+rr,'path':'permuted_'+pr}
        v=np.asarray(v,dtype=np.float64);require(v.shape==(64,)and abs(float(np.linalg.norm(v))-1)<2e-6,'64D chart norm')
        typed=v.astype(np.float32)
        if space=='physical64'and variant!='stock':out=transport(base,v)
        else:out=typed.copy()
        require(abs(float(np.linalg.norm(out)) -1)<2e-6,'actual recorded output norm')
        return out,typed,known,route


def chart(anchor,role,ctx,path):return unit(np.concatenate([anchor,role,ctx,path]))


def semantic_sham(fixed,candidate,seed,key):
    require(np.max(np.abs(fixed[:20]-candidate[:20]))<1e-12,'identical stable anchor before matched sham')
    a=fixed[20:];b=candidate[20:];u=unit(a);par=float(u@b);theta=float(np.linalg.norm(b-par*u));g=np.random.default_rng(int.from_bytes(hashlib.sha256(to_json([seed,'semantic-sham',key]).encode()).digest()[:16],'little'));z=g.normal(size=44);z-=float(z@u)*u
    if theta<1e-12:result=b.copy()
    else:result=par*u+theta*unit(z)
    out=np.concatenate([candidate[:20],result]);require(abs(np.linalg.norm(out)-np.linalg.norm(candidate))<=1e-10 and abs(float(fixed@out)-float(fixed@candidate))<=1e-10,'actual fixed-relative matched norm/angle')
    return out


def transport(base,typed):
    q=unit(np.asarray(base,dtype=np.float64));t=typed.copy();t[:20]=0;tan=t-float(q@t)*q
    if np.linalg.norm(tan)<=1e-12:return q.astype(np.float32)
    return (math.cos(ANGLE)*q+math.sin(ANGLE)*unit(tan)).astype(np.float32)


def measurement_status(fit_rows,cal_rows,model):
    return model.snapshot()
