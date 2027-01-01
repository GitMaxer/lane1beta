"""Experimental, event-driven signed tensor sketches.

No FFT is required in event/dense modes. Output equals the signed hashed
outer product (within floating arithmetic), not an invertible tensor.
Separate role-indexed hash maps are required for unequal roles.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def _positive_int(x, name):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(x)


def _vec(x, dim, name):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != (dim,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite vector of length {dim}")
    return a


def _frozen(x, dtype):
    a = np.asarray(x, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _count(x, h, s, width):
    nz = np.flatnonzero(x)
    # NumPy empty weighted bincount returns int64, not float64. Keep
    # the declared numeric contract for both silent and active input;
    # otherwise exact dense convolution silently switches dtype/backend.
    return np.bincount(h[nz], weights=x[nz] * s[nz], minlength=width).astype(np.float64,copy=False), int(len(nz))


def _event_conv(a, b):
    # Repeated index additions within one vector update would be lost by
    # advanced indexing. Here each support is already aggregated, unique,
    # and circular shifting is one-to-one, so no np.add.at required.
    ia, ib = np.flatnonzero(a), np.flatnonzero(b)
    if len(ia) > len(ib):
        a,b,ia,ib = b,a,ib,ia
    width = len(a)
    pairs=len(ia)*len(ib)
    # A bounded sparse gather, not a dense outer tensor. The active-pair
    # list is at most 1024 entries; dense or large sparse input falls
    # back to one-row updates with O(width) output scratch.
    if pairs==0:
        return np.zeros(width,dtype=np.float64),0
    if pairs<=1024:
        idx=((ia[:,None]+ib[None,:])%width).ravel()
        terms=(a[ia,None]*b[None,ib]).ravel()
        return np.bincount(idx,weights=terms,minlength=width),pairs
    out = np.zeros(width, dtype=np.float64)
    for i in ia:
        out[(i + ib) % width] += a[i] * b[ib]
    return out, pairs


def _dense_conv(a,b):
    width=len(a)
    v=np.convolve(a,b)
    out=v[:width].copy()
    out[:-1]+=v[width:]
    return out


def _fft_conv(a,b):
    return np.fft.irfft(np.fft.rfft(a)*np.fft.rfft(b), n=len(a))


def _direct_scatter(x,y,left_hash,right_hash,left_sign,right_sign,width):
    ix,iy=np.flatnonzero(x),np.flatnonzero(y)
    idx=((left_hash[ix,None]+right_hash[None,iy])%width).ravel()
    val=((x[ix]*left_sign[ix])[:,None]*(y[iy]*right_sign[iy])[None,:]).ravel()
    return np.bincount(idx,weights=val,minlength=width)


@dataclass(frozen=True)
class BindingReceipt:
    value: np.ndarray
    mode: str
    left_nnz: int
    right_nnz: int
    left_sketch_nnz: int
    right_sketch_nnz: int
    hash_terms: int
    products: int | None
    fold_additions: int
    fft_bins: int
    hash_bytes: int
    dense_scratch_bytes_lower_bound: int
    # Algorithmic counts, not hardware instructions:
    # hash_terms = number of active source hash/sign records consulted.
    # source_sign_terms = actual source amplitudes multiplied by hash signs
    # (outer reference processes dense factors, other modes active terms).
    # pair_address_terms = active/dense pairs assigned circular indices by
    # explicit scatter; not used by np.convolve or FFT.
    # diagnostic_count_terms = extra CountSketch active terms computed only
    # to furnish count_nnz metadata for direct/outer, not part of bind_fast.
    source_sign_terms: int = 0
    pair_address_terms: int = 0
    diagnostic_count_terms: int = 0
    pair_index_bytes_lower_bound: int = 0

    @property
    def event_products(self):
        return self.left_sketch_nnz*self.right_sketch_nnz


@dataclass(frozen=True)
class TensorSketch:
    left_hash: np.ndarray
    right_hash: np.ndarray
    left_sign: np.ndarray
    right_sign: np.ndarray
    width: int

    def __post_init__(self):
        width=_positive_int(self.width,'width')
        for side in ('left','right'):
            h=np.asarray(getattr(self,side+'_hash'))
            s=np.asarray(getattr(self,side+'_sign'))
            if (h.ndim!=1 or len(h)==0 or not np.issubdtype(h.dtype,np.integer)
                or np.any((h<0)|(h>=width)) or s.shape!=h.shape or not np.all(np.isin(s,[-1,1]))):
                raise ValueError("invalid signed hash table")
            object.__setattr__(self,side+'_hash',_frozen(h,np.int64))
            object.__setattr__(self,side+'_sign',_frozen(s,np.int8))
        object.__setattr__(self,'width',width)

    @classmethod
    def create(cls,left_dim,right_dim,width,seed):
        p,q,m=(_positive_int(left_dim,'left_dim'),_positive_int(right_dim,'right_dim'),_positive_int(width,'width'))
        rng=np.random.default_rng(seed)
        return cls(rng.integers(0,m,p),rng.integers(0,m,q),
                   rng.choice((-1,1),p),rng.choice((-1,1),q),m)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.left_hash,self.right_hash,self.left_sign,self.right_sign))

    def count_sketches(self,left,right):
        x=_vec(left,len(self.left_hash),'left')
        y=_vec(right,len(self.right_hash),'right')
        a,nx=_count(x,self.left_hash,self.left_sign,self.width)
        b,ny=_count(y,self.right_hash,self.right_sign,self.width)
        return a,b,nx,ny

    def receipt(self,left,right,mode='event',event_threshold=None):
        x=_vec(left,len(self.left_hash),'left')
        y=_vec(right,len(self.right_hash),'right')
        a,b,nx,ny=self.count_sketches(x,y)
        na,nb=int(np.count_nonzero(a)),int(np.count_nonzero(b))
        m=self.width
        fold=0; bins=0
        source_sign_terms=nx+ny
        pair_address_terms=0
        diagnostic_count_terms=0
        pair_index_bytes=0
        if mode=='auto':
            # Portable heuristic, not learned from held-out data or claimed
            # optimal. Set threshold to calibration result for a platform.
            threshold=(max(8,int(m/4)) if event_threshold is None else event_threshold)
            if not isinstance(threshold,(int,np.integer)) or threshold<0:
                raise ValueError('event threshold must be a nonnegative integer')
            mode='event' if na*nb<=threshold else 'dense'
        if mode=='event':
            out,products=_event_conv(a,b)
            pair_address_terms=products
            pair_index_bytes=8*(products if products<=1024 else max(na,nb))
            scratch=3*m*8+(16*products if products<=1024 else 0)
        elif mode=='dense':
            out=_dense_conv(a,b)
            products=m*m
            fold=m-1
            scratch=(5*m-1)*8
        elif mode=='fft':
            out=_fft_conv(a,b)
            products=None # FFT butterfly accounting is implementation-specific
            bins=m//2+1
            scratch=3*m*8+3*bins*16
        elif mode=='direct':
            # Active input pair scatter, no CountSketch dependency. The
            # two count sketches above are *diagnostic-only* in receipt;
            # bind_fast direct does not construct them.
            out=_direct_scatter(x,y,self.left_hash,self.right_hash,self.left_sign,self.right_sign,m)
            products=nx*ny
            pair_address_terms=products
            pair_index_bytes=8*products
            diagnostic_count_terms=nx+ny
            scratch=16*products+3*m*8
        elif mode=='outer':
            # Explicit materialized reference; independent of CountSketch
            # convolution, but uses the same fixed signed hash tables.
            ij=(self.left_hash[:,None]+self.right_hash[None,:])%m
            terms=(x*self.left_sign)[:,None]*(y*self.right_sign)[None,:]
            out=np.bincount(ij.ravel(),weights=terms.ravel(),minlength=m)
            products=x.size*y.size
            source_sign_terms=x.size+y.size
            pair_address_terms=products
            pair_index_bytes=8*products
            diagnostic_count_terms=nx+ny
            scratch=16*products+3*m*8
        else:
            raise ValueError('unknown backend')
        if not np.isfinite(out).all():
            raise FloatingPointError('nonfinite tensor sketch')
        return BindingReceipt(_frozen(out,np.float64),mode,nx,ny,na,nb,nx+ny,
                              int(products) if products is not None else None,fold,bins,self.nbytes,scratch,
                              source_sign_terms,pair_address_terms,diagnostic_count_terms,pair_index_bytes)

    def bind(self,left,right,mode='event',event_threshold=None):
        return self.receipt(left,right,mode,event_threshold).value

    def bind_fast(self,left,right,mode='event'):
        """Same mathematical output without receipt construction.

        Use when diagnostics are unnecessary. Exact direct mode accumulates
        signed products of input-active pairs directly (no CountSketch).
        """
        x=_vec(left,len(self.left_hash),'left')
        y=_vec(right,len(self.right_hash),'right')
        if mode=='direct':
            out=_direct_scatter(x,y,self.left_hash,self.right_hash,self.left_sign,self.right_sign,self.width)
        else:
            a,_=_count(x,self.left_hash,self.left_sign,self.width)
            b,_=_count(y,self.right_hash,self.right_sign,self.width)
            if mode=='event':
                out,_=_event_conv(a,b)
            elif mode=='dense':
                out=_dense_conv(a,b)
            elif mode=='fft':
                out=_fft_conv(a,b)
            else:
                raise ValueError('unknown fast backend')
        if not np.isfinite(out).all():
            raise FloatingPointError('nonfinite tensor sketch')
        return _frozen(out,np.float64)


@dataclass(frozen=True,init=False,slots=True)
class CachedPairScatter:
    """Explicit compact-table comparison, not a second tensor representation.

    Pair-hash addresses are fixed static state: extra memory is charged.
    No precomputed answer or knowledge-dependent cache. Best when p*q is
    small and inputs dense. Dense pair scratch is limited at construction.
    """
    operator: TensorSketch
    _indices: np.ndarray

    def __init__(self,operator,max_pair_count=65536):
        if not isinstance(operator,TensorSketch):
            raise TypeError('TensorSketch required')
        p,q=len(operator.left_hash),len(operator.right_hash)
        if p*q>_positive_int(max_pair_count,'max_pair_count'):
            raise ValueError('cached table exceeds pair budget')
        ij=(operator.left_hash[:,None]+operator.right_hash[None,:])%operator.width
        object.__setattr__(self,'operator',operator)
        object.__setattr__(self,'_indices',_frozen(ij,np.int64).ravel())

    @property
    def additional_bytes(self):
        return self._indices.nbytes

    def bind(self,left,right):
        op=self.operator
        x=_vec(left,len(op.left_hash),'left')
        y=_vec(right,len(op.right_hash),'right')
        terms=((x*op.left_sign)[:,None]*(y*op.right_sign)[None,:]).ravel()
        out=np.bincount(self._indices,weights=terms,minlength=op.width)
        if not np.isfinite(out).all():
            raise FloatingPointError('nonfinite cached pair scatter')
        return _frozen(out,np.float64)


class BlockCircular:
    """Independent local circular convolutions; no cross-block interactions.

    For a known one-hot unit-amplitude partner, inverse is a local cyclic
    shift by the negated index. General convolution is not always invertible.
    """
    @staticmethod
    def bind(left,right,block_sizes,mode='event'):
        sizes=tuple(_positive_int(v,'block size') for v in block_sizes)
        if not sizes:
            raise ValueError('at least one block')
        n=sum(sizes)
        x,y=_vec(left,n,'left'),_vec(right,n,'right')
        outputs=[]
        off=0
        for size in sizes:
            a,b=x[off:off+size],y[off:off+size]
            if mode=='event':
                c,_=_event_conv(a,b)
            elif mode=='dense':
                c=_dense_conv(a,b)
            elif mode=='fft':
                c=_fft_conv(a,b)
            else:
                raise ValueError('unknown block backend')
            outputs.append(c)
            off+=size
        result=np.concatenate(outputs)
        if not np.isfinite(result).all():
            raise FloatingPointError('nonfinite block convolution')
        return _frozen(result,np.float64)

    @staticmethod
    def unbind_onehot(bound,known,block_sizes):
        sizes=tuple(_positive_int(v,'block size') for v in block_sizes)
        if not sizes:
            raise ValueError('at least one block')
        n=sum(sizes)
        a,b=_vec(bound,n,'bound'),_vec(known,n,'known')
        pieces=[]
        off=0
        for size in sizes:
            c,k=a[off:off+size],b[off:off+size]
            nz=np.flatnonzero(k)
            if len(nz)!=1 or abs(k[nz[0]])!=1:
                raise ValueError('exact inverse requires signed unit one-hot partner in each block')
            pieces.append(np.roll(c,-int(nz[0]))*k[nz[0]])
            off+=size
        return _frozen(np.concatenate(pieces),np.float64)


class StreamingTensorSketch:
    """Exact (up to roundoff) delta update for a persistent query tensor.

    For x'=x+dx, y'=y+dy, use S(dx,y) + S(x,dy) + S(dx,dy).
    Input arrays retained explicitly; no claim that sketch can recover them.
    Apply both deltas atomically or reject if validation fails. Public values
    are immutable copies, preventing unreported updates to state.
    """
    def __init__(self,operator,left,right):
        self.operator=operator
        self._x=_vec(left,len(operator.left_hash),'left').copy()
        self._y=_vec(right,len(operator.right_hash),'right').copy()
        self._a,self._b,_,_=operator.count_sketches(self._x,self._y)
        self._value=operator.bind(self._x,self._y,'event').copy()

    @property
    def value(self):
        return _frozen(self._value,np.float64)

    @property
    def state_bytes(self):
        return sum(v.nbytes for v in (self._x,self._y,self._a,self._b,self._value))

    def update(self,delta_left,delta_right):
        op=self.operator
        dx=_vec(delta_left,len(self._x),'delta_left')
        dy=_vec(delta_right,len(self._y),'delta_right')
        xx,yy=self._x+dx,self._y+dy
        if not np.isfinite(xx).all() or not np.isfinite(yy).all():
            raise FloatingPointError('nonfinite new state')
        # Actual representable input delta (tiny changes may round away).
        da,_=_count(xx-self._x,op.left_hash,op.left_sign,op.width)
        db,_=_count(yy-self._y,op.right_hash,op.right_sign,op.width)
        aa,bb=self._a+da,self._b+db
        vv=self._value.copy()
        # Equivalent to S(da,b)+S(a+da,db). This merges the cross term
        # rather than traversing a separate delta-delta convolution. Each
        # shifted support is unique; events modify only addressed buckets.
        def add_sparse_into(target,a,b):
            ia,ib=np.flatnonzero(a),np.flatnonzero(b)
            if len(ia)>len(ib):
                a,b,ia,ib=b,a,ib,ia
            for i in ia:
                target[(i+ib)%op.width]+=a[i]*b[ib]
            return len(ia)*len(ib)
        n1=add_sparse_into(vv,da,self._b) if np.any(da) else 0
        n2=add_sparse_into(vv,aa,db) if np.any(db) else 0
        if not all(np.isfinite(v).all() for v in (aa,bb,vv)):
            raise FloatingPointError('nonfinite update')
        self._x,self._y,self._a,self._b,self._value=xx,yy,aa,bb,vv
        return self.value,n1+n2

    def rebase(self):
        """Recompute from retained constituents to bound roundoff drift."""
        a,b,_,_=self.operator.count_sketches(self._x,self._y)
        v=self.operator.bind(self._x,self._y,'event')
        self._a,self._b,self._value=a,b,v.copy()
        return self.value

@dataclass(frozen=True)
class ProductReceipt:
    value: np.ndarray
    stage_products: tuple[int|None,...]
    modes: tuple[str,...]
    input_nnz: tuple[int,...]
    count_nnz: tuple[int,...]
    hash_bytes: int

@dataclass(frozen=True,init=False,slots=True)
class TensorProductSketch:
    """Higher-order independent-role sketch.

    Hash each role exactly once and circularly convolve the sketches in any
    parenthesization. Rehashing an intermediate compressed vector is a
    different operator, not this shared tensor feature. Explicit outer
    oracle is bounded to avoid accidental exponential allocation.
    """
    role_dims: tuple[int,...]
    _width: int
    _hash: tuple[np.ndarray,...]
    _sign: tuple[np.ndarray,...]

    def __init__(self,role_dims,width,seed):
        width=_positive_int(width,'width')
        dims=tuple(_positive_int(d,'role dimension') for d in role_dims)
        if len(dims)<2:
            raise ValueError('at least two role factors')
        rng=np.random.default_rng(seed)
        object.__setattr__(self,'role_dims',dims)
        object.__setattr__(self,'_width',width)
        object.__setattr__(self,'_hash',tuple(_frozen(rng.integers(0,width,d),np.int64) for d in dims))
        object.__setattr__(self,'_sign',tuple(_frozen(rng.choice((-1,1),d),np.int8) for d in dims))

    @property
    def width(self):
        return self._width

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self._hash+self._sign)

    def bind(self,vectors,mode='event',order=None,event_threshold=None):
        return self.receipt(vectors,mode,order,event_threshold).value

    def receipt(self,vectors,mode='event',order=None,event_threshold=None):
        vs=tuple(vectors)
        n=len(self._hash)
        if len(vs)!=n:
            raise ValueError('wrong number of factors')
        vs=tuple(_vec(a,len(h),'factor') for a,h in zip(vs,self._hash))
        parts=tuple(_count(x,h,s,self.width) for x,h,s in zip(vs,self._hash,self._sign))
        values,nnz=zip(*parts)
        counts=tuple(int(np.count_nonzero(v)) for v in values)
        if order is None:
            order=tuple(range(n))
        elif isinstance(order,str):
            if order=='sparse_first':
                order=tuple(sorted(range(n),key=lambda i:(counts[i],i)))
            elif order=='support_cost':
                if n!=3:
                    raise ValueError('support_cost currently supports three factors')
                # Predict cardinality of a cyclic sumset without multiplying
                # amplitudes; this is an upper bound because signed terms
                # can cancel. Python int bitsets represent support only.
                supports=tuple(np.flatnonzero(v) for v in values)
                bits=tuple(sum(1<<int(i) for i in a) for a in supports)
                mask=(1<<self.width)-1
                def estimate(pair):
                    i,j,k=pair
                    if counts[i]>counts[j]:
                        i,j=j,i
                    result=0
                    for a in supports[i]:
                        a=int(a)
                        result|=((bits[j]<<a)|(bits[j]>>(self.width-a)))&mask
                    return counts[i]*counts[j]+result.bit_count()*counts[k]
                order=min(((0,1,2),(0,2,1),(1,2,0)),key=estimate)
            else:
                raise ValueError('unknown order policy')
        order=tuple(order)
        if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) for v in order) or sorted(order)!=list(range(n)):
            raise ValueError('order must be a permutation of all factors')
        if mode=='outer':
            size=1
            for x in vs: size*=len(x)
            if size>2_000_000:
                raise ValueError('explicit outer oracle exceeds 2 million coordinates')
            ix=np.array([0],dtype=np.int64)
            weights=np.ones(1)
            for x,h,s in zip(vs,self._hash,self._sign):
                ix=((ix[:,None]+h[None,:])%self.width).ravel()
                weights=(weights[:,None]*(x*s)[None,:]).ravel()
            v=np.bincount(ix,weights=weights,minlength=self.width)
            products=(size,);modes=('outer',)
        else:
            v=values[order[0]]
            modes=[];products=[]
            for i in order[1:]:
                next_v=values[i]
                m=mode
                if m=='auto':
                    threshold=max(8,self.width//4) if event_threshold is None else event_threshold
                    if not isinstance(threshold,(int,np.integer)) or threshold<0:
                        raise ValueError('event threshold must be a nonnegative integer')
                    m='event' if np.count_nonzero(v)*np.count_nonzero(next_v)<=threshold else 'dense'
                if m=='event':
                    v,p=_event_conv(v,next_v)
                elif m=='dense':
                    v,p=_dense_conv(v,next_v),self.width**2
                elif m=='fft':
                    v,p=_fft_conv(v,next_v),None
                else:
                    raise ValueError('unknown backend')
                products.append(p);modes.append(m)
            products=tuple(products);modes=tuple(modes)
        if not np.isfinite(v).all():
            raise FloatingPointError('nonfinite product')
        return ProductReceipt(_frozen(v,np.float64),products,modes,tuple(nnz),counts,self.nbytes)
