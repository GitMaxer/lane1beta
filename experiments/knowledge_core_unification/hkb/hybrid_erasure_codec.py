"""Detached page-recovery experiment: bounded ordinal erasure parity.

Source-free reconstruction first; independent Atlas verification only after
candidate decode. Known erasures are explicit NaNs; unknown errors are refused,
not located by consulting answers. No runtime, stock memory, or factual writes.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from .body import KnowledgeBody
from .contract import encode,require
from .joint import factual
from .superposition import Slot,_probe,_field,values,TOL
from .erasure import CENTER,TANGENT,_solve,_systematic,restore as stock_restore
from .affine_capacity import _valid_key

P=257
_INV=np.array([0,*[pow(i,-1,P) for i in range(1,P)]],dtype=np.int64)
_INV.setflags(write=False)
BOUND=0;HYBRID=1;PARITY=2;STRIPED=3;SYSTEMATIC=4;INTERLEAVED=5;JOINT=6
NAMES={BOUND:'stock-simplex',HYBRID:'hybrid-affine',PARITY:'parity-contiguous',STRIPED:'parity-striped',SYSTEMATIC:'systematic-affine',INTERLEAVED:'parity-interleaved',JOINT:'joint-anchored'}


def _n(slots):return sum(s.mask.bit_count() for s in slots)


@dataclass(frozen=True)
class Config:
    width:int
    seed:int
    mode:int
    parity:int

    @classmethod
    def create(cls,slots,width,seed,mode):
        n=_n(slots)
        require(type(width) is int and width in (256,512) and type(seed) is int and 0<=seed<2**32 and 0<n*4<=width,'page geometry')
        require(type(mode) is int and mode in NAMES,'codec')
        # Reserve one third of the width for the ordinal channel (1 of 3
        # independent facet coordinates), no data-driven choice of reserve.
        r=(width//3-n) if mode in (PARITY,STRIPED,INTERLEAVED) else 0
        require(r>=0 and n+r<P and width-n-r>=2*n,'ordinal parity capacity')
        return cls(width,seed,mode,r)


def parity_matrix(n,r):
    """Cauchy matrix over GF(257), all square minors nonsingular.

    n direct coordinates are integers 0..63, parity symbols 0..256. Any known
    erasures in the ordinal subcode are solvable iff >= n symbols survive.
    No unmarked error localization or guessing.
    """
    require(0<n and 0<=r and n+r<P,'finite-field domain')
    return _INV[(n+np.arange(r,dtype=np.int64)[:,None]-np.arange(n,dtype=np.int64)[None,:])%P]


def _mod_solve(a,b):
    if len(b)<a.shape[1]:return None
    aug=np.column_stack((a,b)).astype(np.int64)%P
    m,n=aug.shape[0],a.shape[1];row=0
    for col in range(n):
        hits=np.flatnonzero(aug[row:,col])
        if not len(hits):return None
        j=row+int(hits[0]);aug[[row,j]]=aug[[j,row]]
        aug[row]=aug[row]*pow(int(aug[row,col]),-1,P)%P
        coeff=aug[:,col].copy();coeff[row]=0
        aug=(aug-coeff[:,None]*aug[row])%P;row+=1
    x=aug[:n,-1]
    return x if np.all((a@x-b)%P==0) else None


def physical_order(cfg,n):
    """Physical-to-logical permutation; interleave both direct and parity rows."""
    w=cfg.width;r=cfg.parity
    if cfg.mode not in (STRIPED,INTERLEAVED,JOINT):return np.arange(w,dtype=np.int64)
    d=n+r
    physical_ordinal=(np.arange(d,dtype=np.int64)*w)//d
    anchor_positions=(np.arange(n,dtype=np.int64)*d)//n
    is_anchor=np.zeros(d,dtype=bool);is_anchor[anchor_positions]=True
    ordinal_order=np.empty(d,dtype=np.int64);ordinal_order[is_anchor]=np.arange(n);ordinal_order[~is_anchor]=np.arange(n,d)
    order=np.empty(w,dtype=np.int64);is_ordinal=np.zeros(w,dtype=bool);is_ordinal[physical_ordinal]=True
    order[physical_ordinal]=ordinal_order
    relation=np.arange(d,w)
    # Balanced ordinal stripes are fixed; deterministically scramble the
    # remaining relation rows to avoid contiguous Walsh-row rank loss.
    if cfg.mode in (INTERLEAVED,JOINT):relation=np.random.default_rng(cfg.seed^0x9E3779B9).permutation(relation)
    order[~is_ordinal]=relation
    return order


def direct_positions(cfg,n):return np.flatnonzero(physical_order(cfg,n)<n)


def _raw_values(slots,fields):return np.concatenate([values(fields[s.key]) for s in slots])


def _relation_design(slots,cfg,include_levels=False):
    n=_n(slots);start=n+cfg.parity
    m=np.column_stack([s.columns(cfg.width,cfg.seed) for s in slots])[start:]
    if not include_levels:m=m[:,np.arange(4*n)%4!=3]
    return m*np.sqrt(cfg.width/(cfg.width-start))


def encode_page(slots,cfg,fields):
    n=_n(slots);x=_raw_values(slots,fields);rows=x.reshape(-1,4)
    if cfg.mode==BOUND:
        return np.column_stack([s.columns(cfg.width,cfg.seed) for s in slots])@x
    if cfg.mode==SYSTEMATIC:
        free=((rows-CENTER)@TANGENT).ravel()
        return _systematic(cfg.width,len(free),cfg.seed)@free
    ordinals=np.rint(rows[:,3]*63).astype(np.int64)
    parity=parity_matrix(n,cfg.parity)@ordinals%P
    relation=(_relation_design(slots,cfg,True)@x if cfg.mode==JOINT else _relation_design(slots,cfg)@rows[:,:3].ravel())
    logical=np.r_[ordinals/63.,parity/(P-1),relation]
    return logical[physical_order(cfg,n)]


def _fields(slots,x):
    recovered={};start=0
    for slot in slots:
        end=start+4*slot.mask.bit_count();f=_field(slot,x[start:end])
        if f is None:return None
        recovered[slot.key]=f;start=end
    return recovered


def _integer_live(v,scale,high):
    missing=np.isnan(v);live=v[~missing]*scale
    if not np.isfinite(live).all() or np.any(live< -TOL) or np.any(live>high+TOL):return None
    integers=np.rint(live).astype(np.int64)
    if np.any(np.abs(live-integers)>TOL) or np.any(integers<0) or np.any(integers>high):return None
    out=np.zeros(len(v),dtype=np.int64);out[~missing]=integers
    return out,missing


def decode_page(slots,cfg,damaged):
    """Pure geometry and code recovery; no owner or source access."""
    if type(damaged) is not np.ndarray or damaged.shape!=(cfg.width,) or damaged.dtype.kind!='f' or np.isinf(damaged).any():return None
    n=_n(slots)
    if cfg.mode==BOUND:return stock_restore(slots,cfg.seed,damaged,simplex=True)
    if cfg.mode==SYSTEMATIC:
        live=~np.isnan(damaged);a=_systematic(cfg.width,3*n,cfg.seed)
        free=_solve(a[live],damaged[live])
        return None if free is None else _fields(slots,(free.reshape(-1,3)@TANGENT.T+CENTER).ravel())
    logical=np.empty(cfg.width);logical[physical_order(cfg,n)]=damaged
    level=_integer_live(logical[:n],63,63);par=_integer_live(logical[n:n+cfg.parity],P-1,P-1)
    if level is None or par is None:return None
    lvl,missing=level;symbols,missing_par=par
    if cfg.mode==JOINT:
        relation=logical[n:];live=~np.isnan(relation)
        a=_relation_design(slots,cfg,True)[live];blocks=a.reshape(int(live.sum()),n,4)
        levels=blocks[:,:,3]
        # Clean read gets the old small tangent solve after subtracting known
        # direct levels. For known anchor erasures, append only missing level
        # columns. No guessing ordinal values; require full rank/condition.
        rhs=relation[live]-(blocks@CENTER).sum(axis=1)-levels[:,~missing]@(lvl[~missing]/63.)
        tangent=(blocks@TANGENT[:,:2]).reshape(int(live.sum()),2*n)
        design=np.column_stack((tangent,levels[:,missing]))
        sol=_solve(design,rhs)
        if sol is None:return None
        p=(sol[:2*n].reshape(-1,2)@TANGENT[:3,:2].T)+CENTER[:3]
        candidate=lvl.astype(float)/63.;candidate[missing]=sol[2*n:]
        return _fields(slots,np.column_stack((p,candidate)).ravel())
    p=parity_matrix(n,cfg.parity);livepar=~missing_par
    if missing.any():
        rhs=(symbols[livepar]-p[livepar][:,~missing]@lvl[~missing])%P
        sol=_mod_solve(p[livepar][:,missing],rhs)
        if sol is None or np.any(sol>63):return None
        lvl[missing]=sol
    if not np.all((p[livepar]@lvl-symbols[livepar])%P==0):return None
    relation=logical[n+cfg.parity:];live=~np.isnan(relation)
    a=_relation_design(slots,cfg)[live];blocks=a.reshape(int(live.sum()),n,3)
    rhs=relation[live]-(blocks@CENTER[:3]).sum(axis=1)
    x=_solve((blocks@TANGENT[:3,:2]).reshape(int(live.sum()),2*n),rhs)
    if x is None:return None
    p=(x.reshape(-1,2)@TANGENT[:3,:2].T)+CENTER[:3]
    return _fields(slots,np.column_stack((p,lvl/63.)).ravel())


def _same(slots,decoded,expected):
    return decoded is not None and all(decoded[s.key].mask==expected[s.key].mask and np.max(np.abs(values(decoded[s.key])-values(expected[s.key])))<=TOL for s in slots)


def _wire(owner,epoch,slots,cfg,signal_hash):
    # Fixed-width mode/reserve tags: serialized cost identical between all
    # codecs for a matched page, excluding the common owner journal.
    return encode(['hkb.erasure-page.v1',owner._owner.namespace,epoch,cfg.width,cfg.seed,cfg.mode,f'{cfg.parity:04x}',[(s.key,hex(s.mask),s.proof) for s in slots],signal_hash])


@dataclass(frozen=True)
class PageSeal:
    owner:KnowledgeBody
    epoch:int
    slots:tuple
    config:Config
    signal_hash:str
    metadata_hash:str
    _validated:str=field(default='',init=False,repr=False,compare=False)

    @classmethod
    def capture(cls,body,slots,width,seed,mode):
        require(type(body) is KnowledgeBody and type(slots) is tuple and len(slots)>0 and all(type(s) is Slot and _valid_key(s.key) for s in slots) and len({s.key for s in slots})==len(slots),'typed page')
        epoch=body._atlas.epoch;cfg=Config.create(slots,width,seed,mode);expected={}
        for s in slots:
            f=factual(body,_probe(s.key))
            require(f.paired.rows and Slot.from_facts(s.key,f)==s,'current source slot')
            expected[s.key]=f.paired
        signal=encode_page(slots,cfg,expected).astype('<f8')
        decoded=decode_page(slots,cfg,signal)
        require(_same(slots,decoded,expected) and body._atlas.epoch==epoch,'codec acquisition failed')
        h=sha256(signal.tobytes()).hexdigest();meta=sha256(_wire(body,epoch,slots,cfg,h)).hexdigest()
        out=cls(body,epoch,slots,cfg,h,meta);object.__setattr__(out,'_validated',meta)
        return out,signal

    def allocation(self):
        payload=8*self.config.width;directory=len(_wire(self.owner,self.epoch,self.slots,self.config,self.signal_hash))+64
        return dict(payload=payload,directory_and_seal=directory,total=payload+directory,parity_symbols=self.config.parity)

    def current(self):
        self.owner._atlas._check(self.owner._owner)
        return self.epoch==self.owner._atlas.epoch

    def intact(self):
        try:return self._validated==self.metadata_hash==sha256(_wire(self.owner,self.epoch,self.slots,self.config,self.signal_hash)).hexdigest()
        except (TypeError,ValueError,AttributeError):return False

    def recover(self,damaged):
        if not self.current():return 'stale',None
        if not self.intact():return 'invalid_seal',None
        if type(damaged) is not np.ndarray or damaged.shape!=(self.config.width,) or damaged.dtype.kind!='f' or np.isinf(damaged).any():return 'invalid_packet',None
        live=~np.isnan(damaged)
        if live.all() and sha256(damaged.astype('<f8').tobytes()).hexdigest()!=self.signal_hash:return 'unmarked_corruption',None
        candidate=decode_page(self.slots,self.config,damaged)
        if candidate is None:return 'interference',None
        # A complete candidate must reproduce every surviving coordinate. No
        # nearest-neighbour or source content used in geometric recovery.
        predicted=encode_page(self.slots,self.config,candidate)
        if live.any() and np.max(np.abs(predicted[live]-damaged[live]))>TOL:return 'unmarked_corruption',None
        expected={}
        for s in self.slots:
            f=factual(self.owner,_probe(s.key))
            if not f.paired.rows or Slot.from_facts(s.key,f)!=s:return 'source_mismatch',None
            expected[s.key]=f.paired
        if not self.current() or not _same(self.slots,candidate,expected):return 'source_mismatch',None
        return 'recovered',candidate
