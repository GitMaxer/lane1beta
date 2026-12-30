#!/usr/bin/env python3
"""Detached unified knowledge ledger/index reference: not native, not identity inference."""
import argparse,hashlib,json,time,resource,sys
import numpy as np
INVALID=-4;CONFLICT=-3;UNKNOWN=-2;ABSENT=-1;CARDS=(8,32,12,16,6,9);F=len(CARDS);D=32;RAW=64;B=8192
PARENT=0;PART=1;ROLE=2;K=3;MAX_PATH=3
def emit(x):print(json.dumps(x,sort_keys=True),flush=True)
def now():return time.perf_counter_ns()
def ms(t):return (now()-t)/1e6
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def guard():
    mem=int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))
    assert mem>=1536*1024 and rss()<600*1024,(mem,rss())
def norm(x):return (x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)).astype(np.float32)
def opaque(n,salt,start=0):
    # Unique deterministic external handles; not vector-derived or cryptographic identity.
    return np.arange(start,start+n,dtype=np.uint64)*np.uint64(0x9E3779B97F4A7C15)+np.uint64(salt)
def labels(rng,n):
    x=np.empty((n,F),np.int16)
    for j,c in enumerate(CARDS):x[:,j]=rng.integers(c,size=n,dtype=np.int16)
    x[:,0]=x[:,1]//4
    conflict=rng.random(n)<.18;x[conflict,0]=rng.integers(CARDS[0],size=conflict.sum(),dtype=np.int16)
    for j in range(F):
        z=rng.random(n);x[z<.05,j]=ABSENT;x[(z>=.05)&(z<.10),j]=UNKNOWN
    return x
class Sensor:
    def __init__(self,rng):
        self.bases=[norm(rng.standard_normal((c+1,RAW),dtype=np.float32)) for c in CARDS]
        self.nuisance=rng.standard_normal((8,RAW),dtype=np.float32)*.12
    def raw(self,x,latent,rng):
        out=latent@self.nuisance
        for j,c in enumerate(CARDS):
            m=x[:,j]>=ABSENT;out[m]+=self.bases[j][x[m,j]+1]
        return (out+rng.standard_normal(out.shape,dtype=np.float32)*.19).astype(np.float32)
    def categorical(self,x,rng):
        z=np.repeat(x[:,:,None],2,axis=2)
        for j,c in enumerate(CARDS):
            for view in range(2):
                a=z[:,j,view];m=(a>=ABSENT)&(rng.random(len(a))<.035)
                a[m]=rng.integers(-1,c,size=m.sum(),dtype=np.int16)
                a[rng.random(len(a))<.06]=UNKNOWN
        return z
def state(values,authority,groups,handles):
    # Only explicit pair-bound evidence. Same observed label is not universal truth.
    bad=(authority!=handles[:,None,None]).any(2)|(groups[:,:,0]==groups[:,:,1])
    v,w=values[:,:,0],values[:,:,1]
    result=np.where((v==UNKNOWN)|(w==UNKNOWN),UNKNOWN,np.where(v==w,v,CONFLICT)).astype(np.int16)
    result[bad]=INVALID
    return result
class Chart:
    def __init__(self,sensor,rng):
        x=labels(rng,12000);lat=rng.standard_normal((len(x),8),dtype=np.float32)
        a=sensor.raw(x,lat,rng);b=sensor.raw(x,lat,rng)
        self.mean=((a.mean(0)+b.mean(0))/2).astype(np.float32)
        ac=(a-self.mean).astype(np.float64);bc=(b-self.mean).astype(np.float64)
        cross=(ac.T@bc+bc.T@ac)/(2*len(a));_,e=np.linalg.eigh(cross)
        self.proj=e[:,-D:].astype(np.float32)
        self.digest=(sha(self.mean),sha(self.proj))
    def __call__(self,a):return norm((a-self.mean)@self.proj)
    def bytes(self):return self.mean.nbytes+self.proj.nbytes
class Source:
    def __init__(self,n,rng,sen,chart):
        self.n=n;self.cap=n+256;self.sen=sen;self.chart=chart
        self.handles=opaque(self.cap,int(rng.integers(1,2**62)));self.order=np.argsort(self.handles).astype(np.int32)
        self.sorted_handles=self.handles[self.order];self.active=np.zeros(self.cap,bool);self.active[:n]=True
        self.rev=np.zeros(self.cap,np.int32);self.rev[:n]=1
        self.field_rev=np.zeros((self.cap,F),np.int32);self.field_rev[:n]=1
        self.truth=np.full((self.cap,F),UNKNOWN,np.int16);self.truth[:n]=labels(rng,n)
        self.latent=np.zeros((self.cap,8),np.float32);self.latent[:n]=rng.standard_normal((n,8),dtype=np.float32)
        self.values=np.full((self.cap,F,2),UNKNOWN,np.int16)
        self.auth=np.zeros((self.cap,F,2),np.uint64)
        self.groups=np.zeros((self.cap,F,2),np.uint64)
        self.observed=np.full((self.cap,F),UNKNOWN,np.int16)
        self.raw=np.zeros((self.cap,RAW),np.float32);self.geometry=np.zeros((self.cap,D),np.float32)
        self.values[:n]=sen.categorical(self.truth[:n],rng)
        self.auth[:n]=self.handles[:n,None,None]
        self.groups[:n]=opaque(n*F*2,0x1234567890ABCDEF).reshape(n,F,2)
        self.next_group=n*F*2
        # Actual mismatched source receipts and shared-acquisition controls, not silently missing.
        fault=rng.choice(n,size=max(1,n//200),replace=False);j=rng.integers(F,size=len(fault))
        self.auth[fault,j,1]=self.handles[(fault+1)%n]
        fault2=rng.choice(n,size=max(1,n//200),replace=False);j2=rng.integers(F,size=len(fault2))
        self.groups[fault2,j2,1]=self.groups[fault2,j2,0]
        self.observed[:n]=state(self.values[:n],self.auth[:n],self.groups[:n],self.handles[:n])
        for st in range(0,n,B):
            en=min(n,st+B);self.raw[st:en]=sen.raw(self.truth[st:en],self.latent[st:en],rng)
            if st==0:self.raw[1:32:2]=self.raw[0:32:2]
            self.geometry[st:en]=chart(self.raw[st:en])
        # Exact observation-geometry aliases: two distinct external IDs have byte-identical actual sensor data.
        assert np.array_equal(self.geometry[1:32:2],self.geometry[0:32:2])
        self.allocator=n
    def slot(self,handle,require_active=True):
        if type(handle) is not int or not 0<=handle<2**64:raise ValueError("invalid opaque handle")
        at=int(np.searchsorted(self.sorted_handles,np.uint64(handle)))
        if at==len(self.sorted_handles) or int(self.sorted_handles[at])!=handle:raise KeyError("unknown source")
        slot=int(self.order[at])
        if require_active and not self.active[slot]:raise KeyError("inactive source")
        return slot
    def fresh_groups(self,num):
        # Independent acquisition IDs; disjoint from source handle namespace by protocol.
        a=opaque(num,0x1234567890ABCDEF,start=self.next_group)
        self.next_group+=num;return a
    def bytes(self):
        return {k:v.nbytes for k,v in vars(self).items() if isinstance(v,np.ndarray)}
class Posting:
    def __init__(self,s):
        self.s=s;self.data=[];self.ptr=[]
        ids=np.flatnonzero(s.active).astype(np.int32)
        for j,c in enumerate(CARDS):
            v=s.observed[ids,j]-INVALID;order=np.argsort(v,kind='stable')
            self.data.append(ids[order]);self.ptr.append(np.r_[0,np.cumsum(np.bincount(v,minlength=c-INVALID))].astype(np.int32))
        self.changed=np.empty(0,np.int32);self.mask=np.zeros(s.cap,bool);self.base_sha=self.digest();self.mark_ms=0.
    def digest(self):
        h=hashlib.sha256()
        for a,b in zip(self.data,self.ptr):h.update(a.tobytes());h.update(b.tobytes())
        return h.hexdigest()
    def mark(self,i):
        t=now()
        if not self.mask[i]:
            self.changed=np.insert(self.changed,np.searchsorted(self.changed,i),np.int32(i));self.mask[i]=True
        self.mark_ms+=ms(t)
    def base(self,j,v):
        k=v-INVALID;p=self.ptr[j];return self.data[j][p[k]:p[k+1]]
    def validate(self,q):
        if not q or len(q)!=len(set(j for j,v in q)) or any(type(j) is not int or type(v) is not int or not 0<=j<F or not INVALID<=v<CARDS[j] for j,v in q):raise ValueError("invalid explicit observed clauses")
    def query(self,q,force=False):
        self.validate(q);s=self.s
        keys=sorted(q,key=lambda kv:len(self.base(*kv)))
        a=self.base(*keys[0])
        # fixed cardinality dispatch; no timing tuning.
        if not force and len(a)>.28*s.cap:
            return dense_members(s,q), 'dense_broad'
        for j,v in keys[1:]:a=a[s.observed[a,j]==v]
        if not len(self.changed):return a.copy(),'posting'
        a=a[~self.mask[a]];b=self.changed
        m=s.active[b].copy()
        for j,v in q:m&=s.observed[b,j]==v
        b=b[m]
        if len(b):a=np.insert(a,np.searchsorted(a,b),b).astype(np.int32,copy=False)
        return a,'posting_delta'
    def verify(self):
        assert self.digest()==self.base_sha and np.array_equal(np.flatnonzero(self.mask),self.changed)
        for j,c in enumerate(CARDS):
            for v in range(INVALID,c):
                a,_=self.query(((j,v),),force=True);assert np.array_equal(a,dense_members(self.s,((j,v),)))
    def compact(self):
        t=now();old=len(self.changed);mark=self.mark_ms
        r=Posting(self.s);self.__dict__.update(r.__dict__)
        return dict(ms=ms(t),old_delta=old,mark_ms=mark,encoded_geometry=0)
    def bytes(self):return sum(a.nbytes for a in self.data+self.ptr)+self.changed.nbytes+self.mask.nbytes+sum(sys.getsizeof(a)-a.nbytes for a in self.data+self.ptr)+sys.getsizeof(self.data)+sys.getsizeof(self.ptr)
def dense_members(s,q):
    m=s.active.copy()
    for j,v in q:m&=s.observed[:,j]==v
    return np.flatnonzero(m).astype(np.int32)
class Relation:
    def __init__(self,s,rng):
        self.s=s;self.cap=3*s.n+4096
        self.src=np.zeros(self.cap,np.int32);self.dst=np.zeros(self.cap,np.int32)
        self.kind=np.zeros(self.cap,np.int8);self.rev=np.zeros((self.cap,2),np.int32)
        self.endpoint_claim=np.zeros((self.cap,2,2),np.uint64) # two independent received endpoint pairs
        self.groups=np.zeros((self.cap,2),np.uint64)
        self.edge_ids=opaque(self.cap,0x8877665544332211)
        self.active=np.zeros(self.cap,bool);self.valid=np.zeros(self.cap,bool)
        self.count=0;self.base_count=0;self.indexed=np.empty(0,np.int32);self.seen={}
        n=s.n;src=np.concatenate([((np.arange(1,n)-1)//4).astype(np.int32),rng.integers(n,size=n,dtype=np.int32),rng.integers(n,size=n,dtype=np.int32)])
        dst=np.concatenate([np.arange(1,n,dtype=np.int32),rng.integers(n,size=n,dtype=np.int32),rng.integers(n,size=n,dtype=np.int32)])
        kind=np.concatenate([np.full(n-1,PARENT,np.int8),np.full(n,PART,np.int8),np.full(n,ROLE,np.int8)])
        m=len(src);self.count=m;self.src[:m]=src;self.dst[:m]=dst;self.kind[:m]=kind
        self.rev[:m,0]=s.rev[src];self.rev[:m,1]=s.rev[dst]
        self.endpoint_claim[:m,:,0]=s.handles[src,None];self.endpoint_claim[:m,:,1]=s.handles[dst,None]
        self.groups[:m]=opaque(m*2,0xDEADBEEF12345678).reshape(m,2);self.group_counter=m*2;self.initial_group_count=m*2;self.group_used=set()
        fault=rng.choice(m,size=m//100,replace=False);self.endpoint_claim[fault,1,1]=s.handles[(self.dst[fault]+1)%n]
        fault2=rng.choice(m,size=m//100,replace=False);self.groups[fault2,1]=self.groups[fault2,0]
        self.active[:m]=True;self.valid[:m]=self.binding(np.arange(m,dtype=np.int32))
        self.rebuild()
    def binding(self,ids):
        s=self.s;a=self.src[ids];b=self.dst[ids];c=self.endpoint_claim[ids]
        return (c[:,:,0]==s.handles[a,None]).all(1)&(c[:,:,1]==s.handles[b,None]).all(1)&(self.groups[ids,0]!=self.groups[ids,1])
    def eligible(self,ids):
        s=self.s;a=self.src[ids];b=self.dst[ids]
        return self.active[ids]&self.valid[ids]&s.active[a]&s.active[b]&(self.rev[ids,0]==s.rev[a])&(self.rev[ids,1]==s.rev[b])
    def rebuild(self):
        t=now();ids=np.arange(self.count,dtype=np.int32);ids=ids[self.eligible(ids)]
        self.indexed=ids.copy();self.base_count=self.count;self.data={};self.ptr={}
        for d,arr in ((0,self.src),(1,self.dst)):
            for kind in range(K):
                ix=ids[self.kind[ids]==kind];nodes=arr[ix];order=np.argsort(nodes,kind='stable')
                self.data[d,kind]=ix[order];self.ptr[d,kind]=np.r_[0,np.cumsum(np.bincount(nodes,minlength=self.s.cap))].astype(np.int32)
        self.base_sha=self.digest()
        return dict(ms=ms(t),indexed=len(ids),historical=self.count,recoded_edges=0)
    def digest(self):
        h=hashlib.sha256()
        for k in sorted(self.data):h.update(self.data[k].tobytes());h.update(self.ptr[k].tobytes())
        return h.hexdigest()
    def event(self,a,b,k,fault=None):
        s=self.s;groups=opaque(2,0xDEADBEEF12345678,start=self.group_counter);self.group_counter+=2
        claim=np.array([[s.handles[a],s.handles[b]],[s.handles[a],s.handles[b]]],np.uint64)
        if fault=='misbound':claim[1,1]=s.handles[(b+1)%s.n]
        if fault=='correlated':groups[1]=groups[0]
        return dict(src=a,dst=b,kind=k,rev=(int(s.rev[a]),int(s.rev[b])),claims=claim,groups=groups)
    def append(self,e):
        s=self.s;a,b,k=e['src'],e['dst'],e['kind']
        if not (0<=a<s.cap and 0<=b<s.cap and 0<=k<K and s.active[a] and s.active[b]):return None
        if tuple(e['rev'])!=(s.rev[a],s.rev[b]):return None
        if e['groups'][0]==e['groups'][1] or not np.array_equal(e['claims'],np.array([[s.handles[a],s.handles[b]],[s.handles[a],s.handles[b]]],np.uint64)):return None
        key=tuple(map(int,e['groups']));finger=(a,b,k,tuple(e['rev']),sha(e['claims']))
        if key in self.seen:return ('duplicate',self.seen[key][1]) if self.seen[key][0]==finger else None
        inv=pow(0x9E3779B97F4A7C15,-1,2**64)
        seqs=[((v-0xDEADBEEF12345678)*inv)%(2**64) for v in key]
        if any(v in self.group_used for v in key) or any(not self.initial_group_count<=i<self.group_counter for i in seqs):return None
        if self.count==self.cap:raise RuntimeError("bounded relation history exhausted")
        i=self.count;self.src[i]=a;self.dst[i]=b;self.kind[i]=k;self.rev[i]=e['rev'];self.endpoint_claim[i]=e['claims'];self.groups[i]=e['groups'];self.active[i]=True;self.valid[i]=True
        self.count+=1;self.seen[key]=(finger,i);self.group_used.update(key)
        return ('committed',i)
    def edges(self,frontier,kind,d,method):
        arr=self.src if d==0 else self.dst
        if method=='dense':
            ids=np.arange(self.count,dtype=np.int32);return ids[(self.kind[ids]==kind)&self.eligible(ids)&np.isin(arr[ids],frontier)]
        p=self.ptr[d,kind];start=p[frontier];length=p[frontier+1]-start;total=int(length.sum())
        if not total:a=np.empty(0,np.int32)
        else:
            offsets=np.r_[0,np.cumsum(length)[:-1]]
            ix=np.repeat(start.astype(np.int64)-offsets,length)+np.arange(total)
            a=self.data[d,kind][ix]
            a=a[self.eligible(a)]
        b=np.arange(self.base_count,self.count,dtype=np.int32)
        if len(b):b=b[(self.kind[b]==kind)&self.eligible(b)&np.isin(arr[b],frontier)]
        return np.r_[a,b].astype(np.int32)
    def path(self,start,steps,method='csr'):
        if not 1<=len(steps)<=MAX_PATH or any(k not in range(K) or d not in (0,1) for k,d in steps):raise ValueError("invalid typed path")
        frontier=np.asarray(start,np.int32);assert np.array_equal(frontier,np.unique(frontier))
        if not np.all(self.s.active[frontier]):raise ValueError("inactive start")
        witness=np.empty((len(frontier),0),np.uint64);routes=[]
        for k,d in steps:
            choose=method
            if method=='adaptive':
                p=self.ptr[d,k];visits=int((p[frontier+1]-p[frontier]).sum())+self.count-self.base_count
                choose='dense' if visits>.22*max(1,self.count) else 'csr'
            ei=self.edges(frontier,k,d,choose);routes.append(choose)
            if not len(ei):frontier=np.empty(0,np.int32);witness=np.empty((0,witness.shape[1]+1),np.uint64);continue
            u=self.src[ei] if d==0 else self.dst[ei];v=self.dst[ei] if d==0 else self.src[ei]
            at=np.searchsorted(frontier,u);assert np.array_equal(frontier[at],u)
            paths=np.c_[witness[at],self.edge_ids[ei]]
            # Exact deterministic path witness: lex smallest observed opaque edge-ID path for each endpoint.
            keys=tuple(paths[:,j] for j in range(paths.shape[1]-1,-1,-1))+(v,)
            order=np.lexsort(keys);vv=v[order];first=np.r_[True,vv[1:]!=vv[:-1]]
            chooseix=order[first];frontier=v[chooseix];witness=paths[chooseix]
            assert np.array_equal(frontier,np.unique(frontier))
        return frontier,witness,routes
    def check_witness(self,start,steps,end,witness):
        # Independent direct validation of each reported path against stable edge ID ledger and current endpoint revisions.
        inv=pow(0x9E3779B97F4A7C15,-1,2**64)
        for target,path in zip(end,witness):
            cur=set(map(int,start))
            for (k,d),eid in zip(steps,path):
                i=((int(eid)-0x8877665544332211)*inv)%(2**64);assert i<self.count and self.edge_ids[i]==eid and self.kind[i]==k and self.eligible(np.array([i],np.int32))[0]
                u=int(self.src[i] if d==0 else self.dst[i]);v=int(self.dst[i] if d==0 else self.src[i])
                assert u in cur;cur={v}
            assert int(target) in cur
    def bytes(self):
        numeric={k:v.nbytes for k,v in vars(self).items() if isinstance(v,np.ndarray)}
        numeric['csr']=sum(v.nbytes for v in self.ptr.values())+sum(v.nbytes for v in self.data.values())
        numeric['csr_metadata_est']=sum(sys.getsizeof(v)-v.nbytes for v in list(self.ptr.values())+list(self.data.values()))+sys.getsizeof(self.ptr)+sys.getsizeof(self.data)
        return numeric

class Ledger:
    def __init__(self,s,p,g):
        self.s=s;self.p=p;self.g=g;self.events={};self.seq=0
    def digest(self):
        s=self.s;g=self.g;h=hashlib.sha256()
        for a in (s.active,s.rev,s.field_rev,s.truth,s.latent,s.values,s.auth,s.groups,s.observed,s.raw,s.geometry,self.p.changed,self.p.mask,g.src,g.dst,g.kind,g.rev,g.endpoint_claim,g.groups,g.active,g.valid):
            h.update(a.tobytes())
        h.update(self.p.digest().encode());h.update(g.digest().encode());h.update(json.dumps(sorted(self.events.items())).encode());h.update(str((s.allocator,g.count,sorted(g.seen))).encode())
        return h.hexdigest()
    def event(self,idx,fields,rng,op='update',fault=None):
        s=self.s;self.seq+=1;eid=self.seq;fields=tuple(sorted(fields))
        if op=='append':
            truth=labels(rng,1)[0];latent=rng.standard_normal(8,dtype=np.float32)
        else:
            truth=s.truth[idx].copy();latent=s.latent[idx].copy()
            for j in fields:truth[j]=int(rng.integers(ABSENT,CARDS[j]))
        vals=s.sen.categorical(truth[None,:],rng)[0,list(fields)]
        auth=np.full((len(fields),2),s.handles[idx],np.uint64)
        groups=s.fresh_groups(len(fields)*2).reshape(len(fields),2)
        if fault=='misbound':auth[0,1]=s.handles[(idx+1)%s.n]
        if fault=='correlated':groups[0,1]=groups[0,0]
        if fault=='explicit_conflict':vals[0]=[0,1]
        if fault=='unknown':vals[0,0]=UNKNOWN
        raw=s.sen.raw(truth[None,:],latent[None,:],rng)[0];geom=s.chart(raw[None,:])[0]
        return dict(event=eid,slot=idx,handle=int(s.handles[idx]),rev=int(s.rev[idx]),op=op,fields=fields,values=vals,auth=auth,groups=groups,raw=raw,geom=geom,truth=truth,latent=latent)
    def fingerprint(self,e):
        h=hashlib.sha256();h.update(json.dumps([e['event'],e['handle'],e['rev'],e['op'],e['fields']]).encode())
        for k in ('values','auth','groups','raw','geom'):h.update(np.ascontiguousarray(e[k]).tobytes())
        return h.hexdigest()
    def apply(self,e,inject=False):
        s=self.s;i=e['slot'];fp=self.fingerprint(e)
        if e['event'] in self.events:return 'duplicate' if self.events[e['event']]==fp else 'conflict'
        if not (0<=i<s.cap and int(s.handles[i])==e['handle']):return 'unknown'
        if e['rev']!=s.rev[i]:return 'stale'
        op=e['op'];fields=e['fields']
        if op not in ('update','append','retract'):return 'invalid'
        if op=='append':
            if s.active[i] or i!=s.allocator or tuple(fields)!=tuple(range(F)):return 'allocator'
        elif not s.active[i]:return 'inactive'
        if op=='retract':
            if len(fields)!=F or not np.all(e['auth']==s.handles[i]) or np.any(e['groups'][:,0]==e['groups'][:,1]):return 'receipt'
        else:
            if not fields or len(fields)!=len(set(fields)) or any(not 0<=j<F for j in fields):return 'invalid'
            if e['values'].shape!=(len(fields),2) or e['auth'].shape!=e['values'].shape or e['groups'].shape!=e['values'].shape:return 'invalid'
            if any(np.any((e['values'][k]<UNKNOWN)|(e['values'][k]>=CARDS[j])) for k,j in enumerate(fields)):return 'invalid'
            if not np.all(e['auth']==s.handles[i]) or len(set(map(int,e['groups'].ravel())))!=2*len(fields):return 'receipt'
            if not np.isfinite(e['raw']).all() or not np.array_equal(e['geom'],s.chart(e['raw'][None,:])[0]):return 'geometry'
        arrays=(s.active,s.rev,s.field_rev,s.truth,s.latent,s.values,s.auth,s.groups,s.observed,s.raw,s.geometry)
        saved=[a[i].copy() for a in arrays];dirty=self.p.changed.copy();mask_old=bool(self.p.mask[i]);oldalloc=s.allocator
        if op=='retract':
            s.active[i]=False;s.rev[i]+=1
        else:
            s.active[i]=True;s.rev[i]+=1;s.field_rev[i,list(fields)]=s.rev[i]
            s.truth[i]=e['truth'];s.latent[i]=e['latent'];s.values[i,list(fields)]=e['values'];s.auth[i,list(fields)]=e['auth'];s.groups[i,list(fields)]=e['groups']
            s.observed[i]=state(s.values[i:i+1],s.auth[i:i+1],s.groups[i:i+1],s.handles[i:i+1])[0]
            s.raw[i]=e['raw'];s.geometry[i]=e['geom']
            if op=='append':s.allocator+=1
        self.p.mark(i)
        if inject:
            for a,x in zip(arrays,saved):a[i]=x
            self.p.changed=dirty;self.p.mask[i]=mask_old;s.allocator=oldalloc
            return 'rollback'
        self.events[e['event']]=fp
        return 'committed'
    def phase(self,phase,rng):
        s=self.s;g=self.g;t=now();old_geometry=s.geometry.copy();old_raw=s.raw.copy();old_ids=sha(s.handles);old_model=s.chart.digest;old_graph=g.digest();old_post=self.p.digest()
        rows=[];changed=[];success=None
        if phase==1:
            ids=np.arange(128,192);fields=(0,1)
        elif phase==2:
            ids=rng.choice(np.arange(1024,s.n),size=64,replace=False);fields=(2,3)
        else:
            ids=np.arange(256,272);fields=tuple(range(F))
        for k,idx in enumerate(ids):
            op='retract' if phase==3 else 'update'
            fault=None if phase==3 else ('misbound' if k%8==0 else 'correlated' if k%8==1 else 'explicit_conflict' if k%8==2 else 'unknown' if k%8==3 else None)
            e=self.event(int(idx),fields,rng,op,fault)
            status=self.apply(e);rows.append(dict(slot=int(idx),handle=str(e['handle']),op=op,fault=fault,status=status))
            if status=='committed':changed.append(int(idx));success=e if success is None else success
        assert success is not None
        before=self.digest();assert self.apply(success)=='duplicate' and self.digest()==before
        bad=dict(success);bad['raw']=success['raw'].copy();bad['raw'][0]+=np.float32(.1)
        assert self.apply(bad)=='conflict' and self.digest()==before
        stale=dict(success);stale['event']=10**8+phase
        assert self.apply(stale)=='stale' and self.digest()==before
        # Exact staged rollback and retry; no event ledger or dirty-mask change on failure.
        if phase!=3:
            e=self.event(int(ids[-1]),fields,rng);b=self.digest();assert self.apply(e,inject=True)=='rollback' and self.digest()==b
            assert self.apply(e)=='committed';changed.append(int(ids[-1]))
        if phase==3:
            for _ in range(16):
                e=self.event(s.allocator,tuple(range(F)),rng,'append');assert self.apply(e)=='committed';changed.append(e['slot'])
        unchanged=np.ones(s.cap,bool);unchanged[np.unique(changed)]=False
        assert np.array_equal(s.geometry[unchanged],old_geometry[unchanged]) and np.array_equal(s.raw[unchanged],old_raw[unchanged])
        if phase==3:assert np.array_equal(s.geometry[ids],old_geometry[ids]) # retraction never recodes
        del old_geometry,old_raw
        assert old_ids==sha(s.handles) and old_model==s.chart.digest and old_graph==g.digest() and old_post==self.p.digest()
        # Explicit new current relation witness or rejection; no implicit regeneration of stale edges.
        edge_rows=[];active=np.flatnonzero(s.active)
        for k in range(48):
            a=int(rng.choice(active));b=int(rng.choice(active));kind=k%K
            fault='misbound' if k%8==0 else 'correlated' if k%8==1 else None
            e=g.event(a,b,kind,fault)
            if k%8==2:e['rev']=(e['rev'][0]-1,e['rev'][1]);fault='stale'
            r=g.append(e);edge_rows.append(dict(fault=fault,status=r[0] if r else 'rejected'))
            if fault:assert r is None
            else:
                assert r and r[0]=='committed'
                count=g.count;assert g.append(e)==('duplicate',r[1]) and g.count==count
        # Explicit witnessed edge retraction of current base edge; no base CSR rewrite.
        eligible=np.flatnonzero(g.eligible(np.arange(g.count,dtype=np.int32)))
        edge=int(eligible[0]);g.active[edge]=False
        assert not g.eligible(np.array([edge],np.int32))[0]
        assert old_graph==g.digest() and old_post==self.p.digest()
        emit(dict(type='mutation',phase=phase,source_events=rows,commits=sum(x['status']=='committed' for x in rows),changed=len(set(changed)),duplicate_exact=True,conflict_exact=True,stale_exact=True,rollback_exact=phase!=3,untouched_geometry_exact=True,old_identity_handles_exact=True,chart_model_exact=True,edge_events=edge_rows,explicit_edge_retracted=str(int(g.edge_ids[edge])),source_delta=len(self.p.changed),edge_delta=g.count-g.base_count,total_ms=ms(t)))
def exact_score(E,q,ids=None):
    a=E if ids is None else E[ids]
    return np.einsum('ij,j->i',a,q,dtype=np.float64,optimize=False)
def rank(s,ids,scores,k=128):
    # Stable opaque source handle tie order, not internal slot or nearest-vector identity.
    if not len(ids):return np.empty(0,np.int32),np.empty(0,np.float64)
    k=min(k,len(ids));cut=np.partition(scores,len(scores)-k)[len(scores)-k]
    above=np.flatnonzero(scores>cut);tie=np.flatnonzero(scores==cut)
    tie=tie[np.argsort(s.handles[ids[tie]],kind='stable')[:k-len(above)]]
    ix=np.r_[above,tie];order=np.lexsort((s.handles[ids[ix]],-scores[ix]));ix=ix[order]
    return ids[ix],scores[ix]
def path_brute(g,start,steps):
    cur={int(i):() for i in start}
    ids=np.arange(g.count,dtype=np.int32);eligible=ids[g.eligible(ids)]
    for k,d in steps:
        nex={}
        for i in eligible[g.kind[eligible]==k]:
            a=int(g.src[i] if d==0 else g.dst[i]);b=int(g.dst[i] if d==0 else g.src[i])
            if a not in cur:continue
            p=cur[a]+(int(g.edge_ids[i]),)
            if b not in nex or p<nex[b]:nex[b]=p
        cur=nex
    out=np.asarray(sorted(cur),np.int32);w=np.asarray([cur[i] for i in out],np.uint64).reshape(len(out),len(steps))
    return out,w
def query(s,p,g,q,starts,steps,vec,phase,case,kind):
    # External API uses explicit typed clauses and opaque start handles; only storage resolves slots.
    t=now();start=np.asarray(sorted({s.slot(int(h)) for h in starts}),np.int32);resolution_ms=ms(t)
    t=now();base=dense_members(s,q) if q else np.flatnonzero(s.active).astype(np.int32);dense_ms=ms(t)
    t=now();a,route=p.query(q) if q else (np.flatnonzero(s.active).astype(np.int32),'all');post_ms=ms(t)
    assert np.array_equal(a,base)
    path_ms=csr_ms=ref_intersection_ms=intersection_ms=0.;routes=[];witness_sha=None;witness_rows=0
    if steps:
        t=now();ref,w0,_=g.path(start,steps,'dense');path_ms=ms(t)
        t=now();found,w,routes=g.path(start,steps,'adaptive');csr_ms=ms(t)
        assert np.array_equal(found,ref) and np.array_equal(w,w0)
        if case<6 or kind=='alias':
            bb,bw=path_brute(g,start,steps);assert np.array_equal(bb,found) and np.array_equal(bw,w)
        g.check_witness(start,steps,found[:min(32,len(found))],w[:min(32,len(found))])
        t=now();base=np.intersect1d(base,ref,assume_unique=True);ref_intersection_ms=ms(t)
        t=now();a=np.intersect1d(a,found,assume_unique=True);intersection_ms=ms(t)
        assert np.array_equal(a,base);witness_sha=sha(w);witness_rows=len(w)
    # Independent reference scores full current geometry, then typed eligibility. Candidate only exact filtered rows when narrow.
    qv=vec.astype(np.float64);t=now();all_scores=exact_score(s.geometry,qv);refids,refs=rank(s,base,all_scores[base]);full_score_ms=ms(t)
    t=now()
    if len(a)>.28*s.cap:sub=exact_score(s.geometry,qv)[a];rank_route='full_broad'
    else:sub=exact_score(s.geometry,qv,a);rank_route='subset'
    ids,sc=rank(s,a,sub);rank_ms=ms(t)
    assert np.array_equal(sub,all_scores[a]) and np.array_equal(ids,refids) and np.array_equal(sc,refs)
    return dict(type='query',phase=phase,case=case,kind=kind,q=q,starts=len(start),steps=steps,members=len(a),member_sha=sha(np.sort(s.handles[a])),rank_sha=sha(s.handles[ids]),score_sha=sha(sc),path_witness_sha=witness_sha,path_witness_rows=witness_rows,posting_route=route,path_routes=routes,rank_route=rank_route,times_ms=dict(resolution=resolution_ms,dense_members=dense_ms,posting=post_ms,dense_path=path_ms,indexed_path=csr_ms,reference_intersection=ref_intersection_ms,indexed_intersection=intersection_ms,full_score=full_score_ms,filtered_rank=rank_ms))
def workload(s,p,g,rng,phase):
    out=[]
    active=np.flatnonzero(s.active)
    for k in range(108):
        kind=('one','two','three','full','unknown','conflict','absent','invalid','relation','joint','broad_path','alias')[k%12]
        idx=int(rng.choice(active));q=();starts=[];steps=()
        if kind in ('one','two','three','full'):
            count={'one':1,'two':2,'three':3,'full':F}[kind];js=rng.choice(F,size=count,replace=False)
            q=tuple(sorted((int(j),int(s.observed[idx,j])) for j in js))
        elif kind in ('unknown','conflict','absent','invalid'):
            v={'unknown':UNKNOWN,'conflict':CONFLICT,'absent':ABSENT,'invalid':INVALID}[kind];j=int(rng.integers(F));q=((j,v),)
        elif kind in ('relation','joint','broad_path','alias'):
            if kind=='alias':idx=(k//12)%16*2
            start_ids=np.array([idx],np.int32) if kind!='broad_path' else np.sort(rng.choice(active,size=min(4096,len(active)),replace=False).astype(np.int32))
            starts=[int(x) for x in s.handles[start_ids]]
            if kind=='alias':steps=((PARENT,1),(PARENT,0))
            else:steps=tuple((int(rng.integers(K)),int(rng.integers(2))) for _ in range(1+k%3))
            if kind=='joint':
                end,_,_=g.path(start_ids,steps,'dense');pick=int(rng.choice(end)) if len(end) else idx
                j=int(rng.integers(F));q=((j,int(s.observed[pick,j])),)
        x=labels(rng,1);latent=rng.standard_normal((1,8),dtype=np.float32);vec=s.chart(s.sen.raw(x,latent,rng))[0]
        row=query(s,p,g,q,starts,steps,vec,phase,k,kind);out.append(row);emit(row)
    # Explicit alias geometry control: exact same coordinates, distinct authoritative handles.
    ids=np.array([0,1],np.int32);assert np.array_equal(s.geometry[0],s.geometry[1])
    score=exact_score(s.geometry,s.geometry[0].astype(np.float64),ids);ranked,_=rank(s,ids,score)
    assert int(s.handles[ranked[0]])<int(s.handles[ranked[1]]) and score[0]==score[1]
    a0,w0,_=g.path(np.array([0],np.int32),((PARENT,0),),'csr');a1,w1,_=g.path(np.array([1],np.int32),((PARENT,0),),'csr');assert not np.array_equal(a0,a1)
    emit(dict(type='alias_control',phase=phase,distinct_paths=True,distinct_handles=True,geometry_exact=True,tied_scores=True,ordered_handles=[str(int(h)) for h in s.handles[ranked]],identity_admitted=False))
    return out
def main():
    a=argparse.ArgumentParser();a.add_argument('--n',type=int,required=True);a.add_argument('--seed',type=int,required=True);args=a.parse_args()
    guard();rng=np.random.default_rng(args.seed);sen=Sensor(rng);chart=Chart(sen,rng)
    t=now();s=Source(args.n,rng,sen,chart);source_ms=ms(t);t=now();p=Posting(s);post_ms=ms(t);t=now();g=Relation(s,rng);graph_ms=ms(t);ledger=Ledger(s,p,g)
    emit(dict(type='start',n=args.n,seed=args.seed,source_ms=source_ms,post_ms=post_ms,graph_ms=graph_ms,source_fields=F,relation_kinds=K,chart_dim=D,source_handle_sha=sha(s.handles),chart_sha=chart.digest,rss=rss()))
    for phase in range(4):
        guard()
        if phase:ledger.phase(phase,rng)
        p.verify();assert g.digest()==g.base_sha
        ei=np.arange(g.count,dtype=np.int32);assert np.array_equal(g.valid[:g.count],g.binding(ei))
        valid=g.eligible(ei);assert np.all(s.active[g.src[ei[valid]]]) and np.all(s.active[g.dst[ei[valid]]])
        source=s.bytes();relation=g.bytes()
        known=s.active[:,None]&(s.observed>=ABSENT)
        obs_conf=s.active&(s.observed[:,0]>=0)&(s.observed[:,1]>=0)&(s.observed[:,0]!=s.observed[:,1]//4)
        emit(dict(type='phase',phase=phase,active=int(s.active.sum()),current_observed=sha(s.observed),current_geometry=sha(s.geometry),source_handle_sha=sha(s.handles),known_observed=int(known.sum()),known_wrong=int((known&(s.observed!=s.truth)).sum()),unknown=int((s.active[:,None]&(s.observed==UNKNOWN)).sum()),conflict=int((s.active[:,None]&(s.observed==CONFLICT)).sum()),invalid=int((s.active[:,None]&(s.observed==INVALID)).sum()),parent_leaf_observed_conflicts=int(obs_conf.sum()),edge_history=g.count,edge_current=int(valid.sum()),edge_observation_invalid=int((~g.valid[:g.count]).sum()),edge_stale_or_retracted=int((g.valid[:g.count]&~valid).sum()),source_delta=len(p.changed),edge_delta=g.count-g.base_count,source_bytes=source,relation_bytes=relation,posting_bytes=p.bytes(),chart_bytes=chart.bytes(),ledger_est=sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in ledger.events.items())+sys.getsizeof(ledger.events)+sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in g.seen.items())+sys.getsizeof(g.seen)+sys.getsizeof(g.group_used)+sum(sys.getsizeof(x) for x in g.group_used),rss=rss()))
        rr=workload(s,p,g,np.random.default_rng(args.seed+5000+phase),phase)
        if phase==3:
            before=(sha(s.geometry),sha(s.raw),sha(s.handles),sha(g.edge_ids),g.count)
            pp=p.compact();gg=g.rebuild();assert before==(sha(s.geometry),sha(s.raw),sha(s.handles),sha(g.edge_ids),g.count)
            emit(dict(type='compaction',posting=pp,relation=gg,all_source_and_edge_address_bytes_preserved=True))
            rr2=workload(s,p,g,np.random.default_rng(args.seed+5000+phase),4)
            assert [(r['member_sha'],r['rank_sha'],r['score_sha'],r['path_witness_sha']) for r in rr]==[(r['member_sha'],r['rank_sha'],r['score_sha'],r['path_witness_sha']) for r in rr2]
            # Unknown or inactive external handle refused; no nearest-vector fallback or slot reuse.
            for h in (int(s.handles[256]),0):
                try:s.slot(h)
                except KeyError:pass
                else:raise AssertionError("unavailable source admitted")
            emit(dict(type='controls',inactive_and_unknown_handle_refused=True,identity_alias_unresolved=True))
    emit(dict(type='terminal',status='PASS_UNIFIED_EXACT_INDEX',n=args.n,seed=args.seed,rss=rss()))
if __name__=='__main__':main()
