"""V9 bounded source-qualified salience at actual retained-BPE stimulus seam.
No tokenizer or native owner here. Actual occurrence vectors/weights supplied by adapter.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import defaultdict
import math,re
import numpy as np
from typed_geometry import require,canon,sha
from crossed_v7 import parse as parse_v7
from crossed_panel import parse as parse_v4
from lifecycle_v8 import parse as parse_v8

TARGET_FACTORS=('identity_set','quantitative')
PROTECTED_FACTORS=('orientation','categorical','query','context','template','alias')
FIELDS=('ref','mass','kind','texture')
def _hex(s):return type(s)is str and bool(re.fullmatch('[0-9a-f]{64}',s))
def parse(raw):
    for p in (parse_v7,parse_v4,parse_v8):
        f=p(raw)
        if f is not None:return f
    return None

def analog(v,w):
    """Native stimulus arithmetic before temporal transmit: sequential float32 sum then unit norm.
    Adapter baseline is checked to tight tolerance, not assumed.
    """
    s=np.zeros(64,dtype=np.float32)
    for x,a in zip(v,w):s+=np.float32(a)*x
    total=float(np.sum(w,dtype=np.float64))
    z=np.asarray(s/max(1e-5,total),dtype=np.float32)
    n=float(np.linalg.norm(z.astype(np.float64)))
    return np.asarray(z/max(n,1e-12),dtype=np.float32),float(np.linalg.norm(s.astype(np.float64)))
def angle(x,y):
    a=x.astype(float);b=y.astype(float);den=np.linalg.norm(a)*np.linalg.norm(b)
    return math.acos(float(np.clip((a@b)/max(den,1e-15),-1,1)))if den>1e-12 else 0.
def cosine_distance(x,y):
    a=x.astype(float);b=y.astype(float);return float(1-np.clip((a@b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-15),-1,1))
def vector_bytes(x):return np.asarray(x,dtype='<f4').tobytes()

@dataclass(frozen=True)
class TokenInput:
    source_id:str;revision:int;raw:bytes;split:str
    evidence:str # native_adapter / synthetic_fixture; provenance asserted by caller, not physical attestation
    provider_sha:str;owner_sha:str
    token_ids:tuple[int,...];pieces:tuple[bytes,...];retained:tuple[int,...]
    vector_bytes:bytes;weight_bytes:bytes;base_analog_bytes:bytes
    @classmethod
    def from_arrays(cls,source_id,revision,raw,split,evidence,provider_sha,owner_sha,token_ids,pieces,retained,vectors,weights,base_analog):
        v=np.asarray(vectors);w=np.asarray(weights);q=np.asarray(base_analog);retained=tuple(retained)
        require(v.shape==(len(retained),64)and w.shape==(len(retained),)and q.shape==(64,),'actual occurrence array shapes')
        require(v.dtype==np.dtype('float32')and q.dtype==np.dtype('float32')and w.dtype.kind=='f','actual float32 vectors/analog and real weights')
        r=cls(source_id,revision,raw,split,evidence,provider_sha,owner_sha,tuple(token_ids),tuple(pieces),tuple(retained),
              np.asarray(v,dtype='<f4').tobytes(),np.asarray(w,dtype='<f8').tobytes(),np.asarray(q,dtype='<f4').tobytes())
        r.validate();return r
    @property
    def vectors(self):return np.frombuffer(self.vector_bytes,dtype='<f4').reshape(len(self.retained),64)
    @property
    def weights(self):return np.frombuffer(self.weight_bytes,dtype='<f8')
    @property
    def base_analog(self):return np.frombuffer(self.base_analog_bytes,dtype='<f4')
    def validate(self):
        require(type(self.source_id)is str and 0<len(self.source_id)<=256 and type(self.revision)is int and self.revision>=0,'exact source revision')
        require(type(self.raw)is bytes and 0<len(self.raw)<=16384 and self.split in ('fit','cal','heldout','runtime'),'bounded exact raw')
        require(self.evidence in ('native_adapter','synthetic_fixture')and _hex(self.provider_sha)and _hex(self.owner_sha),'actual adapter provenance or explicit synthetic fixture')
        require(type(self.token_ids)is tuple and 0<len(self.token_ids)<=512 and all(type(i)is int and 0<=i<50257 and i!=50256 for i in self.token_ids),'full BPE occurrence IDs')
        require(type(self.pieces)is tuple and len(self.pieces)==len(self.token_ids)and all(type(x)is bytes and x for x in self.pieces)and b''.join(self.pieces)==b' '+self.raw,'actual decoded pieces must reconstruct source bytes')
        require(type(self.retained)is tuple and self.retained and tuple(sorted(set(self.retained)))==self.retained and all(type(i)is int and 0<=i<len(self.token_ids)for i in self.retained),'ordered retained occurrence indices, no ID guessing')
        require(type(self.vector_bytes)is bytes and len(self.vector_bytes)==len(self.retained)*64*4 and type(self.weight_bytes)is bytes and len(self.weight_bytes)==len(self.retained)*8 and type(self.base_analog_bytes)is bytes and len(self.base_analog_bytes)==64*4,'exact actual vector/weight bytes')
        v,w,q=self.vectors,self.weights,self.base_analog
        idpieces={};idvectors={}
        for tid,piece in zip(self.token_ids,self.pieces):
            require(tid not in idpieces or idpieces[tid]==piece,'same BPE ID has inconsistent decoded bytes');idpieces[tid]=piece
        for j,i in enumerate(self.retained):
            tid=self.token_ids[i];b=v[j].tobytes()
            require(tid not in idvectors or idvectors[tid]==b,'same retained ID has inconsistent token vector');idvectors[tid]=b
        require(np.isfinite(v).all()and np.isfinite(w).all()and np.isfinite(q).all()and np.all(w>0)and float(w.sum())<=1e6,'positive finite actual weights/vectors')
        reconstructed,n=analog(v,w)
        require(np.max(np.abs(reconstructed-q))<=2e-6,'actual pre-temporal analog does not match supplied occurrence vectors/weights')
        return n
    @property
    def digest(self):
        return sha(canon({'source_id':self.source_id,'revision':self.revision,'raw_sha':sha(self.raw),'split':self.split,'evidence':self.evidence,'provider':self.provider_sha,'owner':self.owner_sha,
              'ids':self.token_ids,'piece_shas':[sha(p)for p in self.pieces],'retained':self.retained,'vectors':sha(self.vector_bytes),'weights':sha(self.weight_bytes),'analog':sha(self.base_analog_bytes)}))

@dataclass(frozen=True)
class Config:
    enabled:bool=False
    seed:int=0
    max_transfer:float=.20
    max_multiplier:float=3.
    max_radial_change:float=.12
    max_angle:float=.20
    min_abs_gain:float=.0005
    min_rel_gain:float=.10
    min_sham_advantage:float=.0002
    max_protected_erosion:float=.10
    min_pairs:int=2
    min_groups:int=2
    min_sham_direction_diff:float=1e-5
    sham_trials:int=24
    def __post_init__(self):
        require(type(self.enabled)is bool and type(self.seed)is int and 0<=self.seed<2**31,'explicit opt-in')
        require(0<self.max_transfer<=.20 and 1<self.max_multiplier<=4 and 0<self.max_radial_change<=.15 and 0<self.max_angle<=.25,'bounded salience dose')
        require(self.min_abs_gain>=.0005 and self.min_rel_gain>=.10 and self.min_sham_advantage>=.0002 and 0<=self.max_protected_erosion<=.10,'not weaker than preregistered calibration')
        require(type(self.min_pairs)is int and self.min_pairs>=2 and type(self.min_groups)is int and self.min_groups>=2 and type(self.sham_trials)is int and 4<=self.sham_trials<=64 and self.min_sham_direction_diff>=1e-5,'independent evidence and bounded sham search')
    @property
    def digest(self):return sha(canon(asdict(self)))

@dataclass(frozen=True)
class Group:
    participant:int
    ref:str
    field:str
    span:tuple[int,int]
    full_indices:tuple[int,...]
    local_indices:tuple[int,...]

def groups(w):
    f=parse(w.raw)
    require(f is not None,'source grammar refused')
    refs=tuple(p.identity.text(w.raw)for p in f.participants)
    require(len(set(refs))==2,'ambiguous literal refs')
    intervals=[];i=0
    for p in w.pieces:intervals.append((i,i+len(p)));i+=len(p)
    pos={full:i for i,full in enumerate(w.retained)}
    full=b' '+w.raw;out=[];used=set()
    for participant,p in enumerate(f.participants):
        for field,s in zip(FIELDS,(p.identity,p.measurement,p.kind,p.texture)):
            start,end=s.start+1,s.end+1
            ix=tuple(i for i,(a,b)in enumerate(intervals)if a<end and b>start)
            require(ix and intervals[ix[0]][0]<=start and intervals[ix[-1]][1]>=end,'unwitnessed typed span')
            require(all(i in pos for i in ix),'partial typed span lost by retained filter')
            # BPE may include whitespace adjoining source span, not another semantic literal.
            for j in ix:
                a,b=intervals[j]
                require(not full[a:min(b,start)].strip() if a<start else True,'mixed token preceding typed span')
                require(not full[max(a,end):b].strip() if b>end else True,'mixed token following typed span')
            require(not set(ix)&used,'overlapping typed occurrence');used.update(ix)
            out.append(Group(participant,refs[participant],field,(s.start,s.end),ix,tuple(pos[j]for j in ix)))
    return tuple(out)

def factor_values(raw):
    f=parse(raw);require(f is not None,'source grammar')
    canonical=tuple(sorted(f.participants,key=lambda p:p.identity.text(raw)))
    refs=tuple(p.identity.text(raw)for p in canonical)
    order=tuple(refs.index(p.identity.text(raw))for p in f.participants)
    names=tuple(p.name.text(raw)for p in canonical)
    masked=tuple(sorted((f.situation,f.question,*[s for p in canonical for s in(p.name,p.identity,p.measurement,p.kind,p.texture)]),key=lambda s:s.start))
    parts=[];off=0
    for s in masked:parts.extend((raw[off:s.start].decode(),'<span>'));off=s.end
    parts.append(raw[off:].decode())
    return dict(identity_set=refs,orientation=order,quantitative=tuple(p.measurement.text(raw)for p in canonical),
                categorical=tuple(z.text(raw)for p in canonical for z in(p.kind,p.texture)),query=f.question.text(raw),context=f.situation.text(raw),template=tuple(parts),alias=names)

@dataclass(frozen=True)
class Proposal:
    weight_bytes:bytes
    analog_bytes:bytes
    weight_sham_bytes:bytes
    weight_sham_analog_bytes:bytes
    angle_sham_analog_bytes:bytes
    status:str
    receipt_sha:str
    config_sha:str
    model_sha:str|None
    mode:str
    policy:str
    transfer_fraction:float
    ref_share:float
    actual_transfer:float
    candidate_angle:float
    weight_sham_angle:float
    angle_sham_angle:float
    candidate_radial_ratio:float
    weight_sham_radial_ratio:float
    group_receipts:tuple[tuple,...]
    digest:str
    @property
    def weights(self):return np.frombuffer(self.weight_bytes,dtype='<f8')
    @property
    def analog(self):return np.frombuffer(self.analog_bytes,dtype='<f4')
    @property
    def weight_sham(self):return np.frombuffer(self.weight_sham_bytes,dtype='<f8')
    @property
    def weight_sham_analog(self):return np.frombuffer(self.weight_sham_analog_bytes,dtype='<f4')
    @property
    def angle_sham_analog(self):return np.frombuffer(self.angle_sham_analog_bytes,dtype='<f4')

class SalienceV9:
    GRID=((.05,.25),(.05,.5),(.05,.75),(.10,.25),(.10,.5),(.10,.75),(.15,.25),(.15,.5),(.15,.75),(.20,.25),(.20,.5),(.20,.75))
    FIXED=(.10,.5)
    def __init__(self,config=Config()):
        require(type(config)is Config,'exact config');self.config=config
        self._rows=[];self._ids=set();self._raw=set();self._refs={};self._provider=None;self._evidence=None
        self._model=None;self._report=None;self._model_sha=None;self._piece_map={};self._vector_map={}
    @staticmethod
    def _groups(w):return groups(w)
    def _weight_delta(self,w,gs,fraction,share):
        d=np.zeros_like(w);budget={}
        for p in (0,1):
            by={g.field:np.asarray(g.local_indices,dtype=int)for g in gs if g.participant==p}
            totals={k:float(w[i].sum())for k,i in by.items()}
            donors=totals['kind']+totals['texture'];rmax=(self.config.max_multiplier-1)*totals['ref'];amax=(self.config.max_multiplier-1)*totals['mass']
            transfer=min(fraction*donors,self.config.max_transfer*donors,rmax+amax)
            if transfer<=1e-12:return None
            r=float(np.clip(share*transfer,max(0.,transfer-amax),min(rmax,transfer)));a=transfer-r
            for field,amount in [('ref',r),('mass',a),('kind',-transfer*totals['kind']/donors),('texture',-transfer*totals['texture']/donors)]:
                idx=by[field];d[idx]=w[idx]*(amount/totals[field])
            budget[p]=transfer
        return d,budget
    def _valid(self,base,d,gs):
        if not np.all(np.isfinite(d))or not np.all(base+d>0):return False
        active={i for g in gs for i in g.local_indices}
        if any(d[i]!=0 for i in range(len(d))if i not in active):return False
        for p in (0,1):
            ix=[i for g in gs if g.participant==p for i in g.local_indices]
            if abs(float(d[ix].sum()))>1e-10*max(1.,float(base[ix].sum())):return False
        return bool(np.all(d>=-self.config.max_transfer*base-1e-10)and np.all(d<=(self.config.max_multiplier-1)*base+1e-10))
    def _dose(self,w,delta,v,q,n0):
        u,n=analog(v,w+delta);r=n/max(n0,1e-15);a=angle(q,u)
        return u,a,r
    def _acceptable(self,a,r):
        return 0<a<=self.config.max_angle+1e-9 and abs(r-1)<=self.config.max_radial_change+1e-9
    def _stock(self,w,mode,status,gs=(),fraction=0.,share=0.):
        group_receipts=tuple((g.participant,g.ref,g.field,g.span,g.full_indices,g.local_indices)for g in gs)
        fields=dict(status=status,receipt_sha=w.digest,config_sha=self.config.digest,model_sha=self._model_sha,mode=mode,policy=type(self).__name__,transfer_fraction=fraction,ref_share=share,actual_transfer=0.,
                    candidate_angle=0.,weight_sham_angle=0.,angle_sham_angle=0.,candidate_radial_ratio=1.,weight_sham_radial_ratio=1.,group_receipts=group_receipts)
        return Proposal(w.weight_bytes,w.base_analog_bytes,w.weight_bytes,w.base_analog_bytes,w.base_analog_bytes,**fields,digest=sha(canon(dict(fields,weight_sha=sha(w.weight_bytes),analog_sha=sha(w.base_analog_bytes)))))
    def _sham_candidates(self,base,d,gs,fraction,share,scale,rng):
        choices=[]
        for alt in (1-share,.25,.5,.75):
            if abs(alt-share)<1e-12:continue
            g=self._weight_delta(base,gs,fraction,alt)
            if g is not None:choices.append(g[0]*scale)
        for _ in range(self.config.sham_trials):
            z=d.copy()
            for p in (0,1):
                ix=[i for g in gs if g.participant==p for i in g.local_indices]
                z[ix]=d[np.asarray(ix)[rng.permutation(len(ix))]]
            choices.append(z)
        return choices
    def _pair(self,w,fraction,share,mode):
        n0=w.validate();v,base,q=w.vectors,w.weights,w.base_analog
        if n0<=1e-10 or np.linalg.norm(q)<.99:return self._stock(w,mode,'degenerate_baseline',fraction=fraction,share=share)
        try:gs=self._groups(w)
        except ValueError as e:return self._stock(w,mode,'source_span_refused:'+str(e),fraction=fraction,share=share)
        got=self._weight_delta(base,gs,fraction,share)
        if got is None:return self._stock(w,mode,'no_positive_transfer',gs,fraction,share)
        delta,budget=got
        require(self._valid(base,delta,gs),'internal weight budget violation')
        # Bound actual angle/radial change by decreasing transfer dose, same alpha for both participants.
        scale=1.
        for _ in range(12):
            d=delta*scale;u,a,r=self._dose(base,d,v,q,n0)
            if self._acceptable(a,r)and np.linalg.norm(u-q)>1e-7:break
            scale*=.5
        else:return self._stock(w,mode,'degenerate_or_dose_refused',gs,fraction,share)
        if sum(abs(d))<=1e-8:return self._stock(w,mode,'zero_transfer',gs,fraction,share)
        # Exact transferred mass / participant sum and same positive bounds. Search only by physical dose,
        # never by answer or semantic contrast performance.
        rng=np.random.default_rng(np.random.SeedSequence([self.config.seed,int.from_bytes(bytes.fromhex(sha(w.raw))[:4],'little')]))
        choices=self._sham_candidates(base,d,gs,fraction,share,scale,rng)
        best=None
        for z in choices:
            if not self._valid(base,z,gs)or np.array_equal(d,z):continue
            if any(abs(float(np.abs(d[[i for g in gs if g.participant==p for i in g.local_indices]]).sum())-float(np.abs(z[[i for g in gs if g.participant==p for i in g.local_indices]]).sum()))>1e-9 for p in (0,1)):continue
            # Must actually redistribute a type's budget, not only permute subpieces of one field.
            if not any(abs(float((d-z)[list(g.local_indices)].sum()))>1e-10 for g in gs):continue
            zu,za,zr=self._dose(base,z,v,q,n0)
            if not self._acceptable(za,zr)or np.linalg.norm(zu-u)<self.config.min_sham_direction_diff:continue
            # Norm of native normalized analog is one; pre-normalized radial is bounded/reported.
            score=abs(za-a)+abs(zr-r)
            if best is None or score<best[0]:best=(score,z,zu,za,zr)
        if best is None:return self._stock(w,mode,'no_feasible_matched_weight_sham',gs,fraction,share)
        _,z,zu,za,zr=best
        # Exact angle control at ANALOG seam, not claimed achievable by positive weight redistribution.
        q64=q.astype(float);q64/=np.linalg.norm(q64)
        tangent=zu.astype(float)-float(zu.astype(float)@q64)*q64
        if np.linalg.norm(tangent)<=1e-10:return self._stock(w,mode,'degenerate_sham_tangent',gs,fraction,share)
        angle_analog=np.asarray(math.cos(a)*q64+math.sin(a)*tangent/np.linalg.norm(tangent),dtype=np.float32)
        aa=angle(q,angle_analog)
        require(abs(aa-a)<1e-6,'angle sham dose drift')
        actual=base+d;sham=base+z
        require(abs(actual.sum()-base.sum())<1e-8 and abs(sham.sum()-base.sum())<1e-8,'total weight drift')
        gr=tuple((g.participant,g.ref,g.field,g.span,g.full_indices,g.local_indices,float(base[list(g.local_indices)].sum()),float(actual[list(g.local_indices)].sum()),float(sham[list(g.local_indices)].sum()))for g in gs)
        fields=dict(status='bounded_source_salience',receipt_sha=w.digest,config_sha=self.config.digest,model_sha=self._model_sha,mode=mode,policy=type(self).__name__,transfer_fraction=fraction,ref_share=share,
                    actual_transfer=float(np.abs(d).sum()/2),candidate_angle=a,weight_sham_angle=za,angle_sham_angle=aa,candidate_radial_ratio=r,weight_sham_radial_ratio=zr,group_receipts=gr)
        ab=np.asarray(actual,dtype='<f8').tobytes();zb=np.asarray(sham,dtype='<f8').tobytes();ub=vector_bytes(u);zub=vector_bytes(zu);aab=vector_bytes(angle_analog)
        return Proposal(ab,ub,zb,zub,aab,**fields,digest=sha(canon(dict(fields,weights=sha(ab),analog=sha(ub),sham_weights=sha(zb),sham_analog=sha(zub),angle_sham=sha(aab)))))
    def observe(self,w):
        require(type(w)is TokenInput and w.split in ('fit','cal'),'FIT/CAL exact token input only')
        w.validate();require(self._model_sha is None and len(self._rows)<4096,'frozen or bounded source ledger')
        require(w.source_id not in self._ids and sha(w.raw)not in self._raw,'source duplicate')
        require(self._provider is None or self._provider==w.provider_sha,'mixed vector provider')
        require(self._evidence is None or self._evidence==w.evidence,'mixed native/synthetic evidence')
        values=factor_values(w.raw)
        pieces=dict(self._piece_map);vectors=dict(self._vector_map)
        for tid,p in zip(w.token_ids,w.pieces):
            require(tid not in pieces or pieces[tid]==p,'adapter provider BPE bytes changed');pieces[tid]=p
        for j,i in enumerate(w.retained):
            tid=w.token_ids[i];b=w.vectors[j].tobytes()
            require(tid not in vectors or vectors[tid]==b,'adapter provider token vectors changed');vectors[tid]=b
        for r in values['identity_set']:
            require(r not in self._refs or self._refs[r]==w.split,'independent identity group leakage')
        self._rows.append(w);self._ids.add(w.source_id);self._raw.add(sha(w.raw));self._provider=w.provider_sha;self._evidence=w.evidence;self._piece_map=pieces;self._vector_map=vectors
        for r in values['identity_set']:self._refs[r]=w.split
    def _pairs(self,split):
        rows=[r for r in self._rows if r.split==split];vals=[factor_values(r.raw)for r in rows];pairs=defaultdict(list)
        for i,a in enumerate(rows):
            for j in range(i+1,len(rows)):
                delta=[k for k in vals[i]if vals[i][k]!=vals[j][k]]
                if len(delta)==1:pairs[delta[0]].append((a,rows[j],vals[i]['identity_set'],vals[j]['identity_set']))
        out={}
        for k,ps in pairs.items():
            used=set();selected=[]
            for a,b,ga,gb in sorted(ps,key=lambda p:(tuple(sorted({p[2],p[3]})),p[0].source_id,p[1].source_id)):
                if a.source_id in used or b.source_id in used:continue
                selected.append((a,b,ga,gb));used.update((a.source_id,b.source_id))
            out[k]=selected
        return out
    def _metrics(self,split,pairs,proposals):
        out={}
        for factor in (*TARGET_FACTORS,*PROTECTED_FACTORS):
            ps=pairs.get(factor,[]);valid=[];groupset=set()
            for a,b,ga,gb in ps:
                p,q=proposals[a.source_id],proposals[b.source_id]
                if p.status!='bounded_source_salience'or q.status!='bounded_source_salience':continue
                d=dict(stock=cosine_distance(a.base_analog,b.base_analog),candidate=cosine_distance(p.analog,q.analog),
                       weight_sham=cosine_distance(p.weight_sham_analog,q.weight_sham_analog),angle_sham=cosine_distance(p.angle_sham_analog,q.angle_sham_analog))
                valid.append(d);groupset.update((ga,gb))
            m={k:float(np.mean([r[k]for r in valid]))for k in valid[0]}if valid else{}
            ok=len(valid)>=self.config.min_pairs and len(groupset)>=self.config.min_groups and len(valid)==len(ps)
            if ok and factor in TARGET_FACTORS:
                gain=m['candidate']-m['stock'];ok=gain>=self.config.min_abs_gain and gain>=self.config.min_rel_gain*m['stock'] and all(m['candidate']-m[k]>=self.config.min_sham_advantage for k in ('weight_sham','angle_sham'))
            elif ok:
                ok=m['candidate']+max(self.config.min_abs_gain,self.config.max_protected_erosion*m['stock'])>=m['stock']
                if factor in ('orientation','categorical','query'):ok=bool(ok and max(m['stock'],m['candidate'])>1e-8)
            out[factor]={'pairs':len(ps),'valid_pairs':len(valid),'groups':len(groupset),'means':m,'passed':bool(ok)}
        return dict(split=split,qualified=all(v['passed']for v in out.values()),factors=out)
    def fit(self):
        require(self._rows and self._model_sha is None,'prospective frozen fit')
        pairs={s:self._pairs(s)for s in ('fit','cal')}
        fit_trials=[]
        fr=[r for r in self._rows if r.split=='fit'];cr=[r for r in self._rows if r.split=='cal']
        for f,s in self.GRID:
            p={w.source_id:self._pair(w,f,s,'fit_candidate')for w in fr}
            m=self._metrics('fit',pairs['fit'],p)
            score=min((m['factors'][k]['means'].get('candidate',0)-m['factors'][k]['means'].get('stock',0)for k in TARGET_FACTORS),default=0)
            fit_trials.append(dict(fraction=f,share=s,fit=m,score=score,proposal_status=dict(__import__('collections').Counter(x.status for x in p.values()))))
        qualified=[r for r in fit_trials if r['fit']['qualified']]
        selected=max(qualified,key=lambda r:(r['score'],-r['fraction'],-r['share']))if qualified else None
        cal=None
        if selected is not None:
            p={w.source_id:self._pair(w,selected['fraction'],selected['share'],'cal_candidate')for w in cr}
            cal=self._metrics('cal',pairs['cal'],p)
            if cal['qualified']:self._model=(selected['fraction'],selected['share'])
        self._report=dict(fit_trials=fit_trials,selected_fit=None if selected is None else(selected['fraction'],selected['share']),cal=cal,qualified=self._model is not None,
                          evidence=self._evidence,provider_sha=self._provider,source_receipts=sorted(w.digest for w in self._rows),
                          fitted_source_counts={s:sum(r.split==s for r in self._rows)for s in ('fit','cal')},policy=type(self).__name__,scope='source-only pre-temporal contrast; no native outputs or learned knowledge')
        self._model_sha=sha(canon({'config':self.config.digest,'report':self._report}))
        return self.summary()
    def summary(self):
        import copy
        return dict(config_sha=self.config.digest,model_sha=self._model_sha,model=self._model,policy=type(self).__name__,report=copy.deepcopy(self._report),native_updates=0,execution_permitted=False)
    def snapshot(self):
        require(self._model_sha is not None,'frozen calibrated snapshot')
        p=dict(config=asdict(self.config),summary=self.summary(),source_receipts=[{'source':w.source_id,'raw_sha':sha(w.raw),'receipt_sha':w.digest,'split':w.split,'provider':w.provider_sha,'owner':w.owner_sha}for w in self._rows],execution_permitted=False)
        return dict(p,sha256=sha(canon(p)))
    def verify_snapshot(self,snapshot):
        return type(snapshot)is dict and self._model_sha is not None and snapshot==self.snapshot()
    def propose(self,w,mode='adaptive'):
        require(type(w)is TokenInput and mode in ('adaptive','fixed','stock'),'exact source and mode')
        w.validate()
        if not self.config.enabled or mode=='stock':return self._stock(w,mode,'disabled_or_stock')
        if mode=='adaptive':
            if self._model is None:return self._stock(w,mode,'unqualified_adaptive')
            if w.evidence!=self._evidence or w.provider_sha!=self._provider:return self._stock(w,mode,'provider_or_evidence_mismatch')
            if any(i in self._piece_map and self._piece_map[i]!=p for i,p in zip(w.token_ids,w.pieces)) or any(
                w.token_ids[i]in self._vector_map and self._vector_map[w.token_ids[i]]!=w.vectors[j].tobytes()for j,i in enumerate(w.retained)):
                return self._stock(w,mode,'provider_vector_or_piece_drift')
            # New actual provider-consistent IDs are literal source evidence, not inferred hidden identity.
            # Coefficients were qualified across independent ref groups, so no token-specific learned lookup.
            return self._pair(w,*self._model,mode)
        return self._pair(w,*self.FIXED,mode)
