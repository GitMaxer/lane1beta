"""V8 online source-qualified sparse property lifecycle (detached, sidecar-only).
Stable literal ref anchors, append-only category slots, immutable chart versions.
No teacher labels, native owner, inference-output reads, or automatic transport.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict,replace
from collections import defaultdict,Counter
from itertools import product
import base64,copy,math,re,json
import numpy as np
from typed_geometry import Span,code,sha,canon,require
from crossed_v7 import Participant,Frame
DIRECTIONS=('A_to_B','B_to_A')
AXES=('kind','texture')
_CTX=rb'(?P<context>[A-Z][a-z]{1,15}) file: '
def _entity(p):
    p=p.encode()
    return rb'(?P<%s_name>[A-Z][a-z]{1,15}) ref (?P<%s_ref>R[0-9]{3}) mass (?P<%s_mass>[0-9]{1,2}) tags (?P<%s_kind>[a-z]{2,16}) (?P<%s_texture>[a-z]{2,16})'%((p,)*5)
S,R=_entity('s'),_entity('r')
Q=rb'(?P<question>Report the (?P<ask>sender|recipient) (?P<property>mass|kind|texture)\.)'
_PATTERNS=(re.compile(_CTX+S+rb' (?P<s_role>sent) a parcel (?P<r_role>to) '+R+rb'\. '+Q),
           re.compile(_CTX+R+rb' (?P<r_role>received) a parcel (?P<s_role>from) '+S+rb'\. '+Q))
def parse(raw):
    if type(raw)is not bytes:raise TypeError('exact source bytes')
    if not 0<len(raw)<=4096:return None
    for template,pat in enumerate(_PATTERNS):
        m=pat.fullmatch(raw)
        if m is None:continue
        def pfx(p,role):return Participant(*(Span(*m.span(p+'_'+k))for k in ('name','ref','mass','kind','texture','role')),role)
        ps=(pfx('s','sender'),pfx('r','recipient'))
        if ps[0].identity.text(raw)==ps[1].identity.text(raw)or any(not 0<=int(p.measurement.text(raw))<=20 for p in ps):return None
        return Frame(raw,ps,Span(*m.span('context')),Span(*m.span('question')),Span(*m.span('ask')),Span(*m.span('property')),template)
    return None

@dataclass(frozen=True)
class Source:
    source_id:str
    revision:int
    raw:bytes
    split:str # fit/cal/observed
    window:int
    @property
    def digest(self):return sha(self.raw)
    @property
    def prompt(self):return self.raw.decode()
    @property
    def template(self):
        f=parse(self.raw);return -1 if f is None else f.template

@dataclass(frozen=True)
class Obs:
    ref:str
    group:tuple[str,str]
    context:str
    mass:float
    labels:tuple[tuple[str,str],...]
    split:str
    source_id:str
    revision:int
    source_sha:str
    window:int
    spans:tuple[tuple[int,int],...]
    @property
    def key(self):return(self.ref,self.context,self.mass,self.labels)
    @property
    def digest(self):return sha(canon(asdict(self)))
def observations(src):
    f=parse(src.raw);require(f is not None,'exact literal source')
    group=tuple(p.identity.text(src.raw)for p in f.canonical)
    return tuple(Obs(p.identity.text(src.raw),group,f.situation.text(src.raw),float(p.measurement.text(src.raw)),
                     (('kind',p.kind.text(src.raw)),('texture',p.texture.text(src.raw))),src.split,src.source_id,src.revision,src.digest,src.window,
                     tuple((s.start,s.end)for s in (p.identity,p.measurement,p.kind,p.texture,f.situation)))for p in f.participants)

def make_source(pair,context,states,orientation=0,query=0,template=0,split='fit',window=0,*,source_id=None,revision=0):
    refs=tuple(sorted(pair));require(len(refs)==2 and len(set(refs))==2 and all(type(r)is int and 0<=r<=999 for r in refs),'distinct literal refs')
    require(orientation in (0,1)and query in (0,1)and template in (0,1),'literal role/query/template')
    def part(i):
        mass,kind,texture=states[i]
        # Fixed display names deliberately reused across distinct ref; reference, not display, is anchor.
        return f'{"Ari"if i==0 else"Bo"} ref R{refs[i]:03d} mass {mass} tags {kind} {texture}'
    sender,receiver=part(orientation),part(1-orientation)
    body=f'{sender} sent a parcel to {receiver}.'if template==0 else f'{receiver} received a parcel from {sender}.'
    raw=f'{context} file: {body} Report the {"sender"if query==0 else"recipient"} kind.'.encode()
    require(parse(raw)is not None,'generated source grammar')
    return Source(source_id or 'v8-'+sha(raw)[:32],revision,raw,split,window)

def law_sources(window,laws,*,offset=0,labels=('metal','wood'),masses=(2,4,6,8),textures=('smooth','rough'),random_seed=3907):
    """Fresh disjoint source refs/window; source-only measured property laws.
    law value direct/reverse/null. Null XOR affine association absent.
    """
    out=[]
    for si,split in enumerate(('fit','cal')):
        for g in range(2):
            pair=(offset+8*window+si*4+g*2,offset+8*window+si*4+g*2+1)
            for ctx,law in sorted(laws.items()):
                require(law in ('direct','reverse','null','random'),'controlled law')
                rng=np.random.default_rng(np.random.SeedSequence([random_seed,window,pair[0],int.from_bytes(bytes.fromhex(sha(ctx.encode()))[:4],'little')]))
                random_kind=rng.permutation(np.array([0]*4+[1]*4,dtype=int))
                for i,(a,sub,t) in enumerate(product((0,1),repeat=3)):
                    k=a if law=='direct'else 1-a if law=='reverse'else a^sub if law=='null'else int(random_kind[i])
                    st=(masses[2*a+sub],labels[k],textures[t])
                    for ori in (0,1):out.append(make_source(pair,ctx,(st,st),ori,ori,window%2,split,window))
    return tuple(out)

@dataclass(frozen=True)
class Config:
    enabled:bool=False
    seed:int=0
    ridge:float=.02
    min_cal_gain:float=.08
    max_cal_error:float=.8
    gain:float=.25
    min_groups:int=2
    max_slots:int=8
    max_active_coefficients:int=42
    max_total_coefficients:int=84
    max_snapshot_bytes:int=8*1024*1024
    max_sources:int=8192
    def __post_init__(self):
        require(type(self.enabled)is bool and type(self.seed)is int and 0<=self.seed<2**31,'explicit opt-in')
        require(0<self.ridge<=1 and .08<=self.min_cal_gain<1 and 0<self.max_cal_error<=.8 and 0<=self.gain<=.25,'fixed qualification bounds')
        require(type(self.min_groups)is int and self.min_groups>=2,'independent groups')
        require(type(self.max_slots)is int and 2<=self.max_slots<=128 and type(self.max_active_coefficients)is int and
                0<=self.max_active_coefficients<=self.max_total_coefficients<=65536,'bounded immutable allocation')
        require(type(self.max_snapshot_bytes)is int and 1024<=self.max_snapshot_bytes<=64*1024*1024 and type(self.max_sources)is int and 8<=self.max_sources<=65536,'bounded logical memory')
    @property
    def digest(self):return sha(canon(asdict(self)))

@dataclass(frozen=True)
class Matrix:
    weight_bytes:bytes
    bias_bytes:bytes
    shape:tuple[int,int]
    @property
    def W(self):return np.frombuffer(self.weight_bytes,dtype='<f8').reshape(self.shape)
    @property
    def b(self):return np.frombuffer(self.bias_bytes,dtype='<f8')
    @property
    def coefficients(self):return self.W.size+self.b.size
    @property
    def bytes(self):return len(self.weight_bytes)+len(self.bias_bytes)
    @property
    def digest(self):return sha(canon([self.shape,sha(self.weight_bytes),sha(self.bias_bytes)]))
    def predict(self,x):return x@self.W+self.b
    def export(self):return dict(shape=self.shape,weight_b64=base64.b64encode(self.weight_bytes).decode(),bias_b64=base64.b64encode(self.bias_bytes).decode(),sha=self.digest)

@dataclass(frozen=True)
class Chart:
    key:tuple # context, axis, direction, labels
    version:int
    slot_ids:tuple[int,...]
    matrix:Matrix
    windows:tuple[int,...]
    support:tuple[tuple[str,int,str],...]
    mass_range:tuple[float,float]
    @property
    def digest(self):return sha(canon({'key':self.key,'version':self.version,'slots':self.slot_ids,'matrix':self.matrix.digest,'windows':self.windows,'support':self.support,'mass_range':self.mass_range}))
    def export(self):return dict(key=self.key,version=self.version,slot_ids=self.slot_ids,matrix=self.matrix.export(),windows=self.windows,support=self.support,mass_range=self.mass_range,sha=self.digest)

@dataclass(frozen=True)
class Receipt:
    vector_bytes:bytes
    payload_bytes:bytes
    digest:str
    @property
    def vector(self):return np.frombuffer(self.vector_bytes,dtype='<f4')
    @property
    def payload(self):return json.loads(self.payload_bytes)

class LifecycleV8:
    def __init__(self,config=Config()):
        require(type(config)is Config,'exact lifecycle config');self.config=config
        self.live={} # sid -> (source, independent_vote)
        self.history={} # (sid,revision) -> immutable Source, retained revoked/revised bytes
        self.raw_owner={} # raw hash -> stable source ID, repeated evidence refused
        self.revoked=set()
        self.ref_split={};self.ref_first={};self.anchors={};self.live_ref_counts=Counter();self._model_sha=None
        self.slots={} # (axis,label) -> immutable append-only integer index
        self.slot_votes=defaultdict(set)
        self.slot_support={}
        self.active={};self.archive=[];self.pending={};self.bad=defaultdict(int)
        self.events=[];self.reports=[];self.window=-1;self.peak_fit_coefficients=0
    def _anchor(self,ref):
        return np.asarray(code(self.config.seed,'identity',[ref],20),dtype='<f4').tobytes()
    def _adjust_live_refs(self,src,delta):
        if src.split in ('fit','cal'):
            for o in observations(src):
                self.live_ref_counts[o.ref]+=delta
                if self.live_ref_counts[o.ref]<=0:self.live_ref_counts.pop(o.ref,None)
    def _record(self,src,vote):
        if src.source_id in self.live:self._adjust_live_refs(self.live[src.source_id][0],-1)
        self._adjust_live_refs(src,1)
        self.live[src.source_id]=(src,vote);self.history[(src.source_id,src.revision)]=src;self.raw_owner[src.digest]=src.source_id
        for o in observations(src):
            if o.ref not in self.anchors:self.anchors[o.ref]=self._anchor(o.ref)
    def _rows(self,windows):
        rows=[]
        for src,vote in self.live.values():
            if vote and src.window in windows:rows.extend(observations(src))
        unique={}
        for o in sorted(rows,key=lambda x:(x.source_id,x.ref)):unique.setdefault(o.key,o)
        return tuple(unique.values())
    def _slot_update(self,rows,window):
        candidates=sorted({l for r in rows for l in r.labels})
        for l in candidates:
            if l in self.slots:continue
            groups={s:{r.group for r in rows if r.split==s and l in r.labels}for s in ('fit','cal')}
            if all(len(v)>=self.config.min_groups for v in groups.values()):self.slot_votes[l].add(window)
            valid=set()
            for w in self.slot_votes[l]:
                old=self._rows((w,));g={s:{r.group for r in old if r.split==s and l in r.labels}for s in ('fit','cal')}
                if all(len(x)>=self.config.min_groups for x in g.values()):valid.add(w)
            self.slot_votes[l]=valid
            if len(valid)>=2:
                if len(self.slots)>=self.config.max_slots:
                    self.events.append(dict(window=window,event='slot_capacity_refused',label=l));continue
                self.slots[l]=len(self.slots);self.slot_support[l]=tuple(sorted(self.slot_votes[l]))
                self.events.append(dict(window=window,event='slot_admitted',label=l,index=self.slots[l],support=self.slot_support[l]))
    @staticmethod
    def _label(o,axis):return dict(o.labels)[axis]
    def _vectors(self,rows,axis,labels,direction,dense=False):
        a=np.array([[r.mass/10-1.]for r in rows],dtype=float)
        if dense:
            cats=labels
            b=np.array([[float((ax,l)in r.labels)for ax,l in cats]for r in rows],dtype=float)
        else:b=np.array([[float(self._label(r,axis)==l)for l in labels]for r in rows],dtype=float)
        x,y=(a,b)if direction=='A_to_B'else(b,a)
        count=Counter(r.group for r in rows);w=np.array([1/count[r.group]for r in rows]);w=w/w.sum()
        return x,y,w
    def _fit(self,rows,axis,labels,direction,*,dense=False,shuffle_key=None):
        x,y,w=self._vectors(rows,axis,labels,direction,dense)
        if shuffle_key is not None:
            rng=np.random.default_rng(np.random.SeedSequence([self.config.seed,int.from_bytes(bytes.fromhex(sha(canon(shuffle_key)))[:4],'little')]))
            y=y[rng.permutation(len(y))]
        xm=w@x;ym=w@y;dx=x-xm;dy=y-ym
        W=np.linalg.solve(dx.T@(w[:,None]*dx)+self.config.ridge*np.eye(x.shape[1]),dx.T@(w[:,None]*dy))
        b=ym-xm@W
        return Matrix(np.asarray(W,dtype='<f8').tobytes(),np.asarray(b,dtype='<f8').tobytes(),W.shape)
    def _variance(self,rows,axis,labels,d):
        _,y,w=self._vectors(rows,axis,labels,d);mu=w@y;return mu,float(w@np.sum((y-mu)**2,axis=1))
    def _err(self,m,rows,axis,labels,d,var,mean=None,dense_labels=None):
        if not rows or var<=1e-10:return None
        x,y,w=self._vectors(rows,axis,labels,d)
        if dense_labels is not None:
            dx,_,_=self._vectors(rows,axis,dense_labels,d,True);p=m.predict(dx)
            if d=='A_to_B':p=p[:,[dense_labels.index((axis,l))for l in labels]]
        else:p=np.broadcast_to(mean,y.shape)if m is None else m.predict(x)
        return float(w@np.sum((y-p)**2,axis=1)/var)
    def _matched(self,fit,n):
        by=defaultdict(list)
        for r in fit:by[(r.group,r.context)].append(r)
        base,extra=divmod(n,len(by));out=[]
        for i,k in enumerate(sorted(by)):
            items=sorted(by[k],key=lambda r:r.digest);take=base+int(i<extra)
            if take>len(items):return None
            out.extend(items[:take])
        return out
    def _bank_fit(self,fit,axis,labels,d):
        n=len({r.context for r in fit});by=defaultdict(list)
        for r in fit:by[(r.group,r.context)].append(r)
        parts=[[]for _ in range(n)]
        for k,items in sorted(by.items()):
            for i,r in enumerate(sorted(items,key=lambda o:o.digest)):parts[i%n].append(r)
        if not all(parts):return None
        return tuple(self._fit(p,axis,labels,d)for p in parts)
    def _bank_error(self,bank,rows,axis,labels,d,var):
        x,y,w=self._vectors(rows,axis,labels,d)
        p=np.stack([bank[bytes.fromhex(sha(r.ref.encode()))[0]%len(bank)].predict(z)for r,z in zip(rows,x)])
        return float(w@np.sum((y-p)**2,axis=1)/var)
    def _candidate(self,rows,key,windows):
        route,axis,d,labels=key
        lf=[r for r in rows if r.split=='fit'and r.context==route and self._label(r,axis)in labels]
        lc=[r for r in rows if r.split=='cal'and r.context==route and self._label(r,axis)in labels]
        shared=[r for r in rows if r.split=='fit'and self._label(r,axis)in labels]
        # Evaluate only complete same-schema route: unknown CAL labels are not silently dropped.
        if len(lc)!=len([r for r in rows if r.split=='cal'and r.context==route])or len(lf)!=len([r for r in rows if r.split=='fit'and r.context==route]):
            return None,dict(qualified=False,reason='schema_mismatch')
        groups={s:len({r.group for r in (lf if s=='fit'else lc)})for s in ('fit','cal')}
        if len(labels)<2 or any(n<self.config.min_groups for n in groups.values())or len({r.context for r in shared})<2:
            return None,dict(qualified=False,reason='insufficient_groups_or_cross_context_comparator',groups=groups)
        matched=self._matched(shared,len(lf))
        if matched is None:return None,dict(qualified=False,reason='no_equal_observation_shared')
        mean,var=self._variance(lf,axis,labels,d)
        if var<=1e-10:return None,dict(qualified=False,reason='constant_target')
        models={'local':self._fit(lf,axis,labels,d),'shared':self._fit(shared,axis,labels,d),
                'matched_shared':self._fit(matched,axis,labels,d),'shuffled':self._fit(lf,axis,labels,d,shuffle_key=(key,windows))}
        dense_labels=tuple(sorted({l for r in lf for l in r.labels}))
        dense=self._fit(lf,axis,dense_labels,d,dense=True)
        bank=self._bank_fit(shared,axis,labels,d)
        if bank is None:return None,dict(qualified=False,reason='no_capacity_matched_blind_bank')
        peak=sum(m.coefficients for m in models.values())+dense.coefficients+sum(m.coefficients for m in bank)
        self.peak_fit_coefficients=max(self.peak_fit_coefficients,peak)
        require(len({m.coefficients for m in models.values()})==1,'same actual coefficient count')
        errs={k:{'fit':self._err(m,lf,axis,labels,d,var),'cal':self._err(m,lc,axis,labels,d,var)}for k,m in models.items()}
        errs['fixed_mean']={'fit':self._err(None,lf,axis,labels,d,var,mean),'cal':self._err(None,lc,axis,labels,d,var,mean)}
        errs['dense']={'fit':self._err(dense,lf,axis,labels,d,var,dense_labels=dense_labels),'cal':self._err(dense,lc,axis,labels,d,var,dense_labels=dense_labels)}
        errs['equal_context_bank']={'fit':self._bank_error(bank,lf,axis,labels,d,var),'cal':self._bank_error(bank,lc,axis,labels,d,var)}
        local=errs['local'];gains={k:None if errs[k]['cal']<=1e-12 else 1-local['cal']/errs[k]['cal']for k in ('shared','matched_shared','shuffled','fixed_mean','equal_context_bank')}
        ok=local['cal']<=self.config.max_cal_error and all(v is not None and v>=self.config.min_cal_gain and local['fit']<errs[k]['fit']for k,v in gains.items())
        # Support entire CAL+FIT local evidence; pooled source windows deduplicated.
        support=tuple(sorted({(r.source_id,r.revision,r.source_sha)for r in (*lf,*lc,*shared)}))
        r=dict(qualified=bool(ok),reason='qualified'if ok else'no_independent_property_gain',groups=groups,fit_rows=len(lf),cal_rows=len(lc),matched_fit_rows=len(matched),
               errors=errs,cal_gains=gains,coefficients=models['local'].coefficients,dense_coefficients=dense.coefficients,blind_bank_total_coefficients=sum(m.coefficients for m in bank),hypothetical_local_total_coefficients=len(bank)*models['local'].coefficients,variance=var,
               mass_range=(min(r.mass for r in lf),max(r.mass for r in lf)),support=support)
        return models['local'],r
    def _old_error(self,old,rows,key):
        ctx,axis,d,labels=key;fit=[r for r in rows if r.context==ctx and r.split=='fit'and self._label(r,axis)in labels]
        cal=[r for r in rows if r.context==ctx and r.split=='cal'and self._label(r,axis)in labels]
        if not fit or not cal:return None
        _,var=self._variance(fit,axis,labels,d)
        return self._err(old.matrix,cal,axis,labels,d,var)
    def _allocated(self):
        return sum(c.matrix.coefficients for c in self.active.values())+sum(c.matrix.coefficients for c,_ in self.archive)
    def _active_coeff(self):return sum(c.matrix.coefficients for c in self.active.values())
    def _archive(self,key,reason):
        old=self.active.pop(key);self.archive.append((old,reason));self.events.append(dict(window=self.window,event=reason,key=key,old_sha=old.digest))
        return old
    def _admit(self,key,m,r,windows):
        labels=key[3];axis=key[1]
        if not all((axis,l)in self.slots for l in labels):
            self.events.append(dict(window=self.window,event='unadmitted_slot_refused',key=key));return False
        old=self.active.get(key)
        newactive=self._active_coeff()-(old.matrix.coefficients if old else 0)+m.coefficients
        if newactive>self.config.max_active_coefficients or self._allocated()+m.coefficients>self.config.max_total_coefficients:
            self.events.append(dict(window=self.window,event='parameter_capacity_refused',key=key,requested=m.coefficients));return False
        # Versions monotonic for key even after retirement/revocation.
        versions=[c.version for c,_ in self.archive if c.key==key]+([old.version]if old else[])
        v=1+max(versions,default=0)
        if old:self._archive(key,'qualified_revision_replaced')
        chart=Chart(key,v,tuple(self.slots[(axis,l)]for l in labels),m,tuple(windows),tuple(r['support']),tuple(r['mass_range']))
        self.active[key]=chart;self.events.append(dict(window=self.window,event='admitted'if v==1 else'qualified_revision',key=key,sha=chart.digest,version=v))
        return True
    def _process(self,rows,routes,directions):
        # Candidates only current witnessed schemas/routes; old differently indexed slots unaffected.
        keys=[]
        for ctx in routes:
            for axis in AXES:
                labels=tuple(sorted({self._label(r,axis)for r in rows if r.context==ctx and r.split=='fit'}))
                if labels:
                    keys.extend((ctx,axis,d,labels)for d in directions)
        current=[]
        for key in keys:
            m,r=self._candidate(rows,key,(self.window,));old=self.active.get(key);oe=None if old is None else self._old_error(old,rows,key)
            record=dict(window=self.window,key=key,stage='window',old_error=oe,**r);current.append(record)
            fresh=bool(r.get('qualified'))
            if old is not None:
                # A current map can change only if actual independent CAL improves over old.
                improved=oe is not None and oe>1e-12 and r.get('qualified') and 1-r['errors']['local']['cal']/oe>=self.config.min_cal_gain
                if not improved:
                    fresh=False
                    if oe is not None and oe>self.config.max_cal_error:
                        self.bad[key]+=1
                        if self.bad[key]>=2:self._archive(key,'retired_two_failed_windows')
                    else:self.bad[key]=0
                    self.pending.pop(key,None)
                    continue
                self.bad[key]=self.bad[key]+1 if oe is not None and oe>self.config.max_cal_error else 0
            if not fresh:
                self.pending.pop(key,None);continue
            pending=self.pending.setdefault(key,[])
            pending.append(self.window);pending[:]=pending[-2:]
            if len(pending)<2:continue
            pooled=self._rows(tuple(pending));pm,pr=self._candidate(pooled,key,tuple(pending))
            old=self.active.get(key);poe=None if old is None else self._old_error(old,pooled,key)
            current.append(dict(window=self.window,key=key,stage='pooled',old_error=poe,**pr))
            ok=pr.get('qualified')and (old is None or poe is not None and poe>1e-12 and 1-pr['errors']['local']['cal']/poe>=self.config.min_cal_gain)
            admitted=self._admit(key,pm,pr,tuple(pending))if ok else False
            if not admitted and old is not None and self.bad[key]>=2 and key in self.active:self._archive(key,'retired_failed_replacement')
            if admitted:self.bad[key]=0
            self.pending.pop(key,None)
        self.reports.extend(current)
    def append_window(self,sources,window,*,routes=None,directions=DIRECTIONS):
        """Atomic append. Known refs may be observed again, never counted as new independent families."""
        require(type(window)is int and window>self.window and set(directions)<=set(DIRECTIONS)and directions,'strict source window/directions')
        sources=tuple(sources);require(sources and len(self.history)+len(sources)<=self.config.max_sources,'source history budget')
        m=copy.deepcopy(self);m.window=window;current=set()
        for src in sources:
            require(type(src)is Source and src.window==window and src.split in ('fit','cal','observed')and src.revision==0,'fresh source')
            require(src.source_id not in m.live and all(k[0]!=src.source_id for k in m.history)and src.digest not in m.raw_owner,'duplicate source evidence')
            os=observations(src);group=os[0].group
            vote=src.split in ('fit','cal')
            for o in os:
                if src.split in ('fit','cal'):
                    require(o.ref not in m.ref_split or m.ref_split[o.ref]==src.split,'FIT/CAL identity leakage')
                    first=m.ref_first.get(o.ref)
                    if first is not None and first!=(window,group):vote=False
            if src.split in ('fit','cal'):
                for o in os:
                    m.ref_split.setdefault(o.ref,src.split)
                    if vote:m.ref_first.setdefault(o.ref,(window,group))
            m._record(src,vote)
            current.update(o.context for o in os)
        rows=m._rows((window,));m._slot_update(rows,window)
        chosen=tuple(sorted(current if routes is None else set(routes)))
        require(set(chosen)<=current,'selected route not observed in window')
        m._process(rows,chosen,tuple(directions))
        m._budget_check();self.__dict__.update(m.__dict__)
        return self.summary()
    def _invalidate(self,sid,rev,reason):
        for k,c in list(self.active.items()):
            if any(s==sid and v==rev for s,v,h in c.support):self._archive(k,reason)
        # Conservatively discard pending where this source window could contribute.
        src=self.history[(sid,rev)]
        for k,ws in list(self.pending.items()):
            if src.window in ws:self.pending.pop(k,None)
    def correct(self,source_id,expected_revision,new_raw):
        """Exact correction, no independent vote. Quarantine charts using superseded evidence."""
        require(source_id in self.live and self.live[source_id][0].revision==expected_revision,'exact live revision')
        m=copy.deepcopy(self);old=m.live[source_id][0];new=replace(old,revision=old.revision+1,raw=new_raw)
        require(new_raw!=old.raw and parse(new_raw)is not None and tuple(o.group for o in observations(old))==tuple(o.group for o in observations(new)),'correction cannot change identity group')
        require(new.digest not in m.raw_owner or m.raw_owner[new.digest]==source_id,'raw owned by different source')
        require(len(m.history)<m.config.max_sources,'history cap')
        m._invalidate(source_id,expected_revision,'source_revision_quarantined');m._record(new,False)
        m.events.append(dict(window=m.window,event='source_corrected',source=source_id,old_revision=expected_revision,new_revision=new.revision))
        m._budget_check();self.__dict__.update(m.__dict__);return self.summary()
    def revoke(self,source_id,expected_revision):
        require(source_id in self.live and self.live[source_id][0].revision==expected_revision,'exact live revision')
        m=copy.deepcopy(self);m._invalidate(source_id,expected_revision,'source_revoked_quarantined');m._adjust_live_refs(m.live[source_id][0],-1);del m.live[source_id];m.revoked.add((source_id,expected_revision))
        m.events.append(dict(window=m.window,event='source_revoked',source=source_id,revision=expected_revision))
        m._budget_check();self.__dict__.update(m.__dict__);return self.summary()
    def restore(self,source_id,expected_revision):
        require(source_id not in self.live and (source_id,expected_revision)in self.revoked,'exact revoked revision')
        m=copy.deepcopy(self);old=m.history[(source_id,expected_revision)]
        require(len(m.history)<m.config.max_sources and (source_id,expected_revision+1)not in m.history,'history/revision bound')
        m._record(replace(old,revision=expected_revision+1),False)
        m.events.append(dict(window=m.window,event='source_restored_without_authority',source=source_id,revision=expected_revision+1))
        m._budget_check();self.__dict__.update(m.__dict__);return self.summary()
    def evaluate_detached(self,sources,*,keys=None):
        """Actual source-witness property predictions, no native reads/writes. All controls recomputed
        from exact acknowledged historical FIT windows; held cannot change authority.
        """
        raw_obs=[o for src in sources for o in observations(src)]
        live_refs=set(self.live_ref_counts);unique={o.key:o for o in raw_obs}
        out={}
        for key in (tuple(self.active)if keys is None else tuple(keys)):
            chart=self.active.get(key)
            if chart is None:continue
            ctx,axis,d,labels=key;rows=self._rows(chart.windows)
            lf=[r for r in rows if r.context==ctx and r.split=='fit'and self._label(r,axis)in labels]
            shared=[r for r in rows if r.split=='fit'and self._label(r,axis)in labels]
            held=[r for r in unique.values()if r.context==ctx and self._label(r,axis)in labels and r.ref in live_refs and chart.mass_range[0]<=r.mass<=chart.mass_range[1]]
            if not held or not lf:continue
            mean,var=self._variance(lf,axis,labels,d)
            re=self._fit(lf,axis,labels,d);require(re.digest==chart.matrix.digest,'active chart exact recomputation mismatch')
            matched=self._matched(shared,len(lf));require(matched is not None,'matched control')
            models={'local':chart.matrix,'shared':self._fit(shared,axis,labels,d),'matched_shared':self._fit(matched,axis,labels,d),
                    'shuffled':self._fit(lf,axis,labels,d,shuffle_key=(key,chart.windows))}
            dense_labels=tuple(sorted({l for r in lf for l in r.labels}));dense=self._fit(lf,axis,dense_labels,d,dense=True)
            bank=self._bank_fit(shared,axis,labels,d)
            errs={k:self._err(m,held,axis,labels,d,var)for k,m in models.items()}
            errs['fixed_mean']=self._err(None,held,axis,labels,d,var,mean)
            errs['dense']=self._err(dense,held,axis,labels,d,var,dense_labels=dense_labels)
            errs['equal_context_bank']=self._bank_error(bank,held,axis,labels,d,var)
            out[str(key)]=dict(chart_sha=chart.digest,unique_held=len(held),held_receipts=[r.digest for r in held],errors=errs,
                               sparse_coefficients=chart.matrix.coefficients,dense_coefficients=dense.coefficients,blind_bank_total_coefficients=sum(x.coefficients for x in bank))
        return out
    def _snapshot_payload(self):
        return dict(config=asdict(self.config),window=self.window,slots=[{'axis':k[0],'label':k[1],'index':v,'support':self.slot_support[k]}for k,v in sorted(self.slots.items(),key=lambda z:z[1])],
             slot_votes=[(k,sorted(v))for k,v in sorted(self.slot_votes.items())],
             anchors={k:base64.b64encode(b).decode()for k,b in sorted(self.anchors.items())},
             live=[(sid,src.revision,vote)for sid,(src,vote)in sorted(self.live.items())],history=[dict(source=s.source_id,revision=s.revision,raw=s.prompt,raw_sha=s.digest,split=s.split,window=s.window)for _,s in sorted(self.history.items())],
             revoked=sorted(self.revoked),ref_split=sorted(self.ref_split.items()),ref_first=sorted(self.ref_first.items()),live_ref_counts=sorted(self.live_ref_counts.items()),
             active=[c.export()for k,c in sorted(self.active.items())],archive=[dict(chart=c.export(),reason=r)for c,r in self.archive],
             pending=[(k,v)for k,v in sorted(self.pending.items())],bad=sorted(self.bad.items()),events=self.events,reports=self.reports,
             peak_fit_coefficients=self.peak_fit_coefficients,execution_permitted=False)
    def _budget_check(self):
        require(self._active_coeff()<=self.config.max_active_coefficients and self._allocated()<=self.config.max_total_coefficients,'parameter allocation cap')
        payload=canon(self._snapshot_payload());require(len(payload)<=self.config.max_snapshot_bytes,'logical persistent snapshot budget');self._model_sha=sha(payload)
    def snapshot(self):
        p=self._snapshot_payload();return dict(p,sha256=sha(canon(p)))
    def verify_snapshot(self,snapshot):
        return type(snapshot)is dict and snapshot==self.snapshot()
    def summary(self):
        payload=self._snapshot_payload()
        return dict(window=self.window,model_sha=self._model_sha or sha(canon(payload)),active={str(k):c.digest for k,c in sorted(self.active.items())},
            slot_count=len(self.slots),anchor_count=len(self.anchors),active_coefficients=self._active_coeff(),allocated_coefficients=self._allocated(),
            active_matrix_bytes=8*self._active_coeff(),allocated_matrix_bytes=8*self._allocated(),anchor_bytes=sum(len(b)for b in self.anchors.values()),
            source_raw_history_bytes=sum(len(s.raw)for s in self.history.values()),serialized_logical_payload_bytes=len(canon(payload)),
            peak_temporary_fit_coefficients=self.peak_fit_coefficients,live_sources=len(self.live),source_versions=len(self.history),archive_count=len(self.archive),
            native_updates=0,sidecar_only=True,events=copy.deepcopy(self.events))
    def _select(self,o,axis,d):
        label=self._label(o,axis)
        options=[c for k,c in self.active.items()if k[:3]==(o.context,axis,d)and label in k[3]and c.mass_range[0]<=o.mass<=c.mass_range[1]]
        # Preserve older, narrower schema for pre-existing labels; new slot maps never overwrite old ones.
        return min(options,key=lambda c:(len(c.slot_ids),c.slot_ids,c.version))if options else None
    def sidecar(self,raw,base_query):
        require(type(raw)is bytes,'source bytes');q=np.asarray(base_query)
        require(q.shape==(64,)and q.dtype==np.dtype('float32')and np.isfinite(q).all(),'exact native float32[64]')
        base=q.tobytes();f=parse(raw);records=[];status='disabled'
        if f is None:status='invalid_grammar'
        else:
            src=Source('runtime-'+sha(raw)[:32],0,raw,'observed',-1)
            obs=observations(src)
            known=all(o.ref in self.anchors and o.ref in self.ref_first and o.ref in self.live_ref_counts for o in obs)
            status='source_property_sidecar'if self.config.enabled else'disabled'
            if self.config.enabled and not known:status='unknown_ref_source'
            for o in obs:
                rec=dict(ref=o.ref,anchor_sha=sha(self.anchors[o.ref])if o.ref in self.anchors else None,mass_observed=o.mass,labels_observed=o.labels,spans=o.spans,maps=[])
                for axis,d in product(AXES,DIRECTIONS):
                    c=self._select(o,axis,d)if self.config.enabled and known else None
                    if c is None:
                        rec['maps'].append(dict(axis=axis,direction=d,status='abstain_unqualified_or_unknown'));continue
                    a=np.array([o.mass/10-1.]);b=np.array([float(self._label(o,axis)==l)for l in c.key[3]])
                    x,y=(a,b)if d=='A_to_B'else(b,a);p=c.matrix.predict(x);r=p-y
                    r=r*min(1.,self.config.gain*float(np.linalg.norm(y))/max(float(np.linalg.norm(r)),1e-12))
                    rec['maps'].append(dict(axis=axis,direction=d,status='qualified_sidecar_prediction',chart_sha=c.digest,slots=c.slot_ids,prediction=p.tolist(),residual=r.tolist()))
                records.append(rec)
        payload=canon(dict(raw_sha=sha(raw),base_sha=sha(base),status=status,participants=records,window=self.window,model_sha=self._model_sha,config_sha=self.config.digest,sidecar_only=True))
        return Receipt(base,payload,sha(payload))
