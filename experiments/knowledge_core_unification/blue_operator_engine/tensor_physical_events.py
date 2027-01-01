"""Exact binary physical-event and complement kernels, detached audit of
genuine serialized Flat zone_spikes. No native tick or synthetic reconstruction.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import argparse,base64,json,lzma,platform
import numpy as np
from .tensor_sketch import TensorSketch,StreamingTensorSketch,CachedPairScatter,_frozen,_count,_event_conv,_dense_conv,_direct_scatter,_fft_conv


def _binary(x,n):
    a=np.asarray(x,dtype=np.float64)
    if a.shape!=(n,) or not np.all((a==0.)|(a==1.)):
        raise ValueError('finite binary physical-event vector required')
    return a


def _sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


@dataclass(frozen=True)
class BinaryReceipt:
    value: np.ndarray
    mode: str
    left_nnz: int
    right_nnz: int
    left_missing: int
    right_missing: int
    products: int|None
    source_hash_terms: int
    source_scan_coefficients: int
    static_bytes: int
    fold_additions: int
    fft_bins: int


@dataclass(frozen=True,init=False,slots=True)
class BinaryEventSketch:
    """Zero shortcut and exact all-one complement.

    Fixed all-one signed sketches and result are static geometry, not a
    cache of a measured physical output. Costs of three arrays + zero
    constant are measured and charged separately.
    """
    operator: TensorSketch
    _a_on: np.ndarray
    _b_on: np.ndarray
    _on: np.ndarray
    _zero: np.ndarray

    def __init__(self,op):
        if not isinstance(op,TensorSketch):raise TypeError('TensorSketch required')
        p,q=len(op.left_hash),len(op.right_hash)
        a,_=_count(np.ones(p),op.left_hash,op.left_sign,op.width)
        b,_=_count(np.ones(q),op.right_hash,op.right_sign,op.width)
        on,_=_event_conv(a,b)
        object.__setattr__(self,'operator',op)
        object.__setattr__(self,'_a_on',_frozen(a,np.float64))
        object.__setattr__(self,'_b_on',_frozen(b,np.float64))
        object.__setattr__(self,'_on',_frozen(on,np.float64))
        object.__setattr__(self,'_zero',_frozen(np.zeros(op.width),np.float64))

    @property
    def static_bytes(self):
        return sum(a.nbytes for a in (self._a_on,self._b_on,self._on,self._zero))

    def _execute(self,left,right,mode):
        op=self.operator;p,q=len(op.left_hash),len(op.right_hash);m=op.width
        x,y=_binary(left,p),_binary(right,q)
        nx,ny=int(np.count_nonzero(x)),int(np.count_nonzero(y))
        mx,my=p-nx,q-ny
        if mode not in ('active','dense','direct','complement','fft'):
            raise ValueError('invalid binary backend')
        if nx==0 or ny==0:
            return self._zero,'zero',nx,ny,mx,my,0,0,0,0
        fold,bins=0,0
        if mode=='complement':
            # S(1-dx,1-dy)=S(1,1)-S(dx,1)-S(1-dx,dy).
            ix,iy=np.flatnonzero(x==0),np.flatnonzero(y==0)
            da=np.bincount(op.left_hash[ix],weights=op.left_sign[ix],minlength=m)
            db=np.bincount(op.right_hash[iy],weights=op.right_sign[iy],minlength=m)
            a=self._a_on-da
            r,n1=_event_conv(da,self._b_on)
            z,n2=_event_conv(a,db)
            out=self._on-r-z
            products=n1+n2
            hash_terms=mx+my
        elif mode=='direct':
            out=_direct_scatter(x,y,op.left_hash,op.right_hash,op.left_sign,op.right_sign,m)
            products=nx*ny;hash_terms=nx+ny
        else:
            a,_=_count(x,op.left_hash,op.left_sign,m)
            b,_=_count(y,op.right_hash,op.right_sign,m)
            hash_terms=nx+ny
            if mode=='active':
                out,products=_event_conv(a,b)
            elif mode=='dense':
                out=_dense_conv(a,b);products=m*m;fold=m-1
            else:
                out=_fft_conv(a,b);products=None;bins=m//2+1
        if not np.isfinite(out).all():raise FloatingPointError('nonfinite binary sketch')
        return _frozen(out,np.float64),mode,nx,ny,mx,my,products,hash_terms,fold,bins

    def bind(self,left,right,mode='complement'):
        return self._execute(left,right,mode)[0]

    def receipt(self,left,right,mode='complement'):
        v,mode,nx,ny,mx,my,products,terms,fold,bins=self._execute(left,right,mode)
        return BinaryReceipt(v,mode,nx,ny,mx,my,products,terms,
            len(self.operator.left_hash)+len(self.operator.right_hash),self.static_bytes,fold,bins)


@dataclass(frozen=True,init=False,slots=True)
class ZeroGateBinarySketch:
    """Minimal-memory exact signed count of actual binary support.

    Active amplitudes are exactly ones; gather signed hash entries directly
    instead of multiplying by float input. Only static cached output is
    the zero vector (D*8 bytes), no all-on or pair table. The other binary
    operand is still validated before a short-circuit.
    """
    operator: TensorSketch
    _zero: np.ndarray

    def __init__(self,op):
        if not isinstance(op,TensorSketch):raise TypeError('TensorSketch required')
        object.__setattr__(self,'operator',op)
        object.__setattr__(self,'_zero',_frozen(np.zeros(op.width),np.float64))

    @property
    def static_bytes(self):return self._zero.nbytes

    @staticmethod
    def _checked(x,n):
        a=np.asarray(x)
        if a.shape!=(n,) or a.dtype.kind not in 'biuf' or not np.all((a==0)|(a==1)):
            raise ValueError('finite binary physical-event vector required')
        return a

    def _execute(self,left,right,mode):
        op=self.operator;p,q=len(op.left_hash),len(op.right_hash);m=op.width
        if mode not in ('active','dense','direct','fft'):
            raise ValueError('unknown gate backend')
        x=self._checked(left,p);y=self._checked(right,q)
        ix=np.flatnonzero(x)
        if len(ix)==0:
            return self._zero,'zero',0,None,0,0,p,0,0
        iy=np.flatnonzero(y)
        if len(iy)==0:
            return self._zero,'zero',len(ix),0,0,0,p+q,0,0
        nx,ny=len(ix),len(iy)
        fold,bins=0,0
        if mode=='direct':
            idx=((op.left_hash[ix,None]+op.right_hash[None,iy])%m).ravel()
            terms=(op.left_sign[ix,None]*op.right_sign[None,iy]).ravel()
            out=np.bincount(idx,weights=terms,minlength=m)
            products=nx*ny
        else:
            a=np.bincount(op.left_hash[ix],weights=op.left_sign[ix],minlength=m)
            b=np.bincount(op.right_hash[iy],weights=op.right_sign[iy],minlength=m)
            if mode=='active':
                out,products=_event_conv(a,b)
            elif mode=='dense':
                out=_dense_conv(a,b);products=m*m;fold=m-1
            else:
                out=_fft_conv(a,b);products=None;bins=m//2+1
        if not np.isfinite(out).all():raise FloatingPointError('nonfinite binary gate')
        return _frozen(out,np.float64),mode,nx,ny,products,nx+ny,p+q,fold,bins

    def bind(self,left,right,mode='dense'):
        return self._execute(left,right,mode)[0]

    def ledger(self,left,right,mode='dense'):
        value,backend,nx,ny,products,terms,scanned,fold,bins=self._execute(left,right,mode)
        return value,dict(mode=backend,left_nnz=nx,right_nnz=ny,products=products,
            source_hash_terms=terms,support_scan_coefficients=scanned,
            source_validation_coefficients=len(self.operator.left_hash)+len(self.operator.right_hash),
            fold_additions=fold,fft_bins=bins,static_bytes=self.static_bytes)


def ungated_dense_binary_float64(op,left,right):
    """Strong dtype-stable binary baseline, no zero shortcut.

    NumPy bincount with empty weights/indices returns int64. Convert the
    count arrays to float64 in both cases so exact dense convolution does
    not silently switch to a much slower integer kernel on silence.
    """
    x=ZeroGateBinarySketch._checked(left,len(op.left_hash))
    y=ZeroGateBinarySketch._checked(right,len(op.right_hash))
    ix,iy=np.flatnonzero(x),np.flatnonzero(y)
    a=np.bincount(op.left_hash[ix],weights=op.left_sign[ix],minlength=op.width).astype(np.float64,copy=False)
    b=np.bincount(op.right_hash[iy],weights=op.right_sign[iy],minlength=op.width).astype(np.float64,copy=False)
    out=_dense_conv(a,b)
    if not np.isfinite(out).all():raise FloatingPointError('nonfinite dense binary baseline')
    return _frozen(out,np.float64)


class PrefixBinaryAccumulator:
    """Within one actual window only, no cross-rollback persistent memory.

    Accumulated prefix counts can become nonbinary; use exact direct then.
    Empty incoming tick leaves both prefix operands and exact output
    unchanged, explicitly returns the same immutable output.
    """
    def __init__(self,sketch,mode='complement'):
        self.sketch=sketch; self.mode=mode
        op=sketch.operator
        self._x=np.zeros(len(op.left_hash));self._y=np.zeros(len(op.right_hash))
        self._v=sketch._zero
    @property
    def value(self):return self._v
    @property
    def state_bytes(self):return self._x.nbytes+self._y.nbytes+self._v.nbytes
    def update(self,left,right):
        x,y=_binary(left,len(self._x)),_binary(right,len(self._y))
        if not np.any(x) and not np.any(y):
            return self._v,True
        self._x+=x;self._y+=y
        if np.max(self._x)<=1 and np.max(self._y)<=1:
            self._v=self.sketch.bind(self._x,self._y,self.mode)
        else:
            self._v=self.sketch.operator.bind_fast(self._x,self._y,'direct')
        return self._v,False


def parse_source(path):
    blob=Path(path).read_bytes()
    doc=json.loads(lzma.decompress(blob))
    if not isinstance(doc,list) or not doc:
        raise ValueError('expected completed owner receipts')
    owners=[]
    for owner in doc:
        if not owner.get('rollback_exact') or not owner.get('physical_ticks'):
            raise ValueError('incomplete owner or rollback')
        windows=[]
        for row in owner['rows']:
            for arm,actual in row['actual'].items():
                seq=actual['records']
                if len(seq)!=4:raise ValueError('complete 4-tick cycle required')
                ticks=[int(s['physical_tick']) for s in seq]
                cortical=[int(s['cortical_tick']) for s in seq]
                if (list(np.diff(ticks))!=[1,1,1] or list(np.diff(cortical))!=[1,1,1] or
                    [s['t'] for s in seq]!=[0,1,2,3]):
                    raise ValueError('noncontiguous measured clock')
                arrays=[];hashes=[];packed=[]
                for s in seq:
                    rec=s['spikes']
                    raw=base64.b64decode(rec['data'],validate=True)
                    if sha256(raw).hexdigest()!=rec['sha256']:
                        raise ValueError('physical array SHA mismatch')
                    if rec['shape']!=[2,1,128] or len(raw)!=2*128*4:
                        raise ValueError('actual native zone shape mismatch')
                    a=np.frombuffer(raw,dtype='<f4').reshape(2,128)
                    for z in a:_binary(z,128)
                    if float(a.sum())!=s['spike_count']:
                        raise ValueError('spike count differs from actual bytes')
                    bits=np.packbits(a.astype(np.uint8).reshape(-1),bitorder='little').tobytes()
                    restored=np.unpackbits(np.frombuffer(bits,dtype=np.uint8),bitorder='little')[:256].astype('<f4')
                    # Preserve original f32 signed zero if ever present,
                    # otherwise compact exact binary bitstream with verified SHA.
                    original_exact=sha256(restored.tobytes()).hexdigest()==rec['sha256']
                    packed.append(dict(binary_bits=base64.b64encode(bits).decode('ascii') if original_exact else None,
                        float32_raw=None if original_exact else rec['data'],sha256=rec['sha256']))
                    arrays.append(a.copy());hashes.append(rec['sha256'])
                windows.append(dict(split=row['split'],source=int(row['source']),arm=arm,
                    tokens=row['tokens'],actual_ticks=ticks,cortical_ticks=cortical,hashes=hashes,
                    raw_packed=packed,spikes=np.stack(arrays)))
        if len(windows)*4!=int(owner['physical_ticks']):
            raise ValueError('owner tick cardinality mismatch')
        keys={(w['split'],w['source'],w['arm']) for w in windows}
        if len(keys)!=len(windows):
            raise ValueError('duplicate actual source/arm window')
        owners.append(dict(seed=owner['seed'],initial=owner['initial'],native_sdr_hash=owner['native_sdr_hash'],
            integrated_blob=owner['integrated_blob'],physical_ticks=owner['physical_ticks'],windows=windows))
    if len(set(o['seed'] for o in owners))!=len(owners):
        raise ValueError('duplicate owner')
    return sha256(blob).hexdigest(),owners


# Full actual physical zones and two explicitly experimental contiguous
# half-zone slices, never asserted to be natural microzones.
VIEWS=(('actual_zone128',slice(0,128),(64,128,256,512)),
       ('local_first64',slice(0,64),(32,64,256)),
       ('local_last64',slice(64,128),(32,64,256)))
BASE=('event','dense','direct','fft','cached')
BINARY=('zero_active','zero_dense','zero_direct','zero_complement')
MODES={'zero_active':'active','zero_dense':'dense','zero_direct':'direct','zero_complement':'complement'}


def timed(fn):
    t=perf_counter_ns();v=fn();return v,perf_counter_ns()-t


def stream_window(op,binary,arr,mode='complement'):
    p,q=arr.shape[-1],arr.shape[-1]
    cur=StreamingTensorSketch(op,np.zeros(p),np.zeros(q))
    pre=StreamingTensorSketch(op,np.zeros(p),np.zeros(q))
    prefix=PrefixBinaryAccumulator(binary,mode)
    prevx=np.zeros(p);prevy=np.zeros(q)
    sumx=np.zeros(p);sumy=np.zeros(q)
    rec=[]
    pair_sum=np.zeros(op.width)
    for t,(x,y) in enumerate(arr):
        x=np.asarray(x,float);y=np.asarray(y,float)
        dx=x-prevx;dy=y-prevy
        sumx+=x;sumy+=y
        (v,n),tn=timed(lambda:cur.update(dx,dy))
        (pv,pn),pt=timed(lambda:pre.update(x,y))
        (z,noop),zt=timed(lambda:prefix.update(x,y))
        exact=op.bind_fast(x,y,'direct')
        expre=op.bind_fast(sumx,sumy,'direct')
        ref=op.receipt(x,y,'event')
        pref=op.receipt(sumx,sumy,'event')
        _,ft=timed(lambda:op.bind_fast(sumx,sumy,'direct'))
        pair_sum+=exact
        lag=op.bind_fast(x,prevy,'direct')
        rec.append(dict(t=t,delta_x_nnz=int(np.count_nonzero(dx)),delta_y_nnz=int(np.count_nonzero(dy)),
            current_delta_products=n,current_fresh_event_products=ref.products,current_stream_ns=tn,
            current_exact=bool(np.array_equal(v,exact)),prefix_delta_products=pn,prefix_fresh_event_products=pref.products,
            prefix_stream_ns=pt,prefix_noop=bool(noop),prefix_noop_ns=zt,prefix_fresh_direct_ns=ft,
            prefix_stream_exact=bool(np.array_equal(pv,expre)),prefix_shortcut_exact=bool(np.array_equal(z,expre)),
            lag_nonzero=int(np.count_nonzero(lag))))
        prevx=x.copy();prevy=y.copy()
    # Rebase only at actual end of this window. This does not pretend that
    # separately restored physical traces form one continuous episode.
    old=cur.value;oldpre=pre.value
    cpost=cur.rebase();ppost=pre.rebase()
    return dict(records=rec,current_state_bytes=cur.state_bytes,prefix_state_bytes=pre.state_bytes,
        prefix_shortcut_state_bytes=prefix.state_bytes,rebase_current_exact=bool(np.array_equal(old,cpost)),
        rebase_prefix_exact=bool(np.array_equal(oldpre,ppost)),
        prefix_equals_sum_tick_sketch=bool(np.array_equal(ppost,pair_sum)))


def audit_owner(owner,seed_offset=14501):
    rng=np.random.default_rng(owner['seed']+seed_offset)
    result=[]
    # One operator per role view/output width: same hashes for all backend
    # comparisons. Static cache memory charged; no hidden labels.
    for view,sl,widths in VIEWS:
        p=sl.stop-sl.start
        for width in widths:
            op=TensorSketch.create(p,p,width,owner['seed']+seed_offset+101*p+3*width+(1 if view=='local_last64' else 0))
            binary=BinaryEventSketch(op)
            cached=CachedPairScatter(op)
            rows=[]
            for w in owner['windows']:
                arr=w['spikes'][:,:,sl]
                records=[]
                for tick,(x,y) in enumerate(arr):
                    ref=op.receipt(x,y,'outer')
                    receipts={name:binary.receipt(x,y,MODES[name]) for name in BINARY}
                    values={name:op.bind_fast(x,y,name) for name in BASE if name!='cached'}
                    values['cached']=cached.bind(x,y)
                    err={name:float(np.max(np.abs(v-ref.value))) for name,v in values.items()}
                    err.update({name:float(np.max(np.abs(r.value-ref.value))) for name,r in receipts.items()})
                    eq={name:bool(np.array_equal(v,ref.value)) for name,v in values.items()}
                    eq.update({name:bool(np.array_equal(r.value,ref.value)) for name,r in receipts.items()})
                    times={name:[] for name in BASE+BINARY}
                    # Full validation/support scans are timed, no pre-read
                    # support list from stored spike_count. Interleaved order.
                    def f(name):
                        if name=='cached':return cached.bind(x,y)
                        if name in MODES:return binary.bind(x,y,MODES[name])
                        return op.bind_fast(x,y,name)
                    for rep in range(7):
                        for name in rng.permutation(list(times)):
                            name=str(name)
                            _,ns=timed(lambda:f(name))
                            if rep>=2:times[name].append(int(ns))
                    e=op.receipt(x,y,'event')
                    rec=dict(t=tick,source_sha=w['hashes'][tick],x_nnz=int(np.count_nonzero(x)),
                        y_nnz=int(np.count_nonzero(y)),event_count_nnz=(e.left_sketch_nnz,e.right_sketch_nnz),
                        event_products=e.products,dense_products=width**2,direct_products=int(np.count_nonzero(x)*np.count_nonzero(y)),
                        cached_products=p*p,source_scan_coefficients=2*p,
                        hash_bytes=op.nbytes,binary_static_bytes=binary.static_bytes,cached_additional_bytes=cached.additional_bytes,
                        binary={name:dict(selected=r.mode,products=r.products,hash_terms=r.source_hash_terms,
                            left_missing=r.left_missing,right_missing=r.right_missing,fold_additions=r.fold_additions) for name,r in receipts.items()},
                        max_abs_error=err,exact_equal=eq,output_hash=_sha(ref.value),
                        timing_ns=times,timing_us={name:float(np.median(v)/1000) for name,v in times.items()})
                    records.append(rec)
                stream=stream_window(op,binary,arr)
                rows.append(dict(split=w['split'],source=w['source'],arm=w['arm'],records=records,stream=stream))
            result.append(dict(view=view,input_dims=(p,p),width=width,rows=rows))
    return dict(seed=owner['seed'],initial=owner['initial'],native_sdr_hash=owner['native_sdr_hash'],
        integrated_blob=owner['integrated_blob'],source_physical_ticks=owner['physical_ticks'],new_physical_ticks=0,
        raw_windows=[{k:v for k,v in w.items() if k!='spikes'} for w in owner['windows']],panels=result)


GATE=('gate_active','gate_dense','gate_direct','gate_fft')
GATE_MODES={'gate_active':'active','gate_dense':'dense','gate_direct':'direct','gate_fft':'fft'}


def audit_minimal(owner,seed_offset=14501,corrected=False):
    rng=np.random.default_rng(owner['seed']+seed_offset+99)
    panels=[]
    for view,sl,widths in VIEWS:
        p=sl.stop-sl.start
        for width in widths:
            op=TensorSketch.create(p,p,width,owner['seed']+seed_offset+101*p+3*width+(1 if view=='local_last64' else 0))
            gate=ZeroGateBinarySketch(op)
            cached=CachedPairScatter(op)
            binary=BinaryEventSketch(op)
            rows=[]
            for w in owner['windows']:
                arr=w['spikes'][:,:,sl]
                records=[]
                prefix=PrefixBinaryAccumulator(gate,'dense')
                sumx=np.zeros(p);sumy=np.zeros(p)
                for tick,(x,y) in enumerate(arr):
                    ref=op.bind_fast(x,y,'direct')
                    values={name:gate.bind(x,y,GATE_MODES[name]) for name in GATE}
                    exact_equal={name:bool(np.array_equal(v,ref)) for name,v in values.items()}
                    err={name:float(np.max(np.abs(v-ref))) for name,v in values.items()}
                    _,ledger=gate.ledger(x,y,'dense')
                    mode_list=(tuple('dense_f64' if x=='dense' else x for x in BASE) if corrected else BASE)+GATE+('zero_complement',)
                    times={name:[] for name in mode_list}
                    def f(name):
                        if name=='cached':return cached.bind(x,y)
                        if name=='dense_f64':return ungated_dense_binary_float64(op,x,y)
                        if name=='zero_complement':return binary.bind(x,y,'complement')
                        if name in GATE_MODES:return gate.bind(x,y,GATE_MODES[name])
                        return op.bind_fast(x,y,name)
                    for rep in range(7):
                        for name in rng.permutation(list(times)):
                            name=str(name)
                            _,ns=timed(lambda:f(name))
                            if rep>=2:times[name].append(int(ns))
                    sumx+=x;sumy+=y
                    (pv,noop),pt=timed(lambda:prefix.update(x,y))
                    # Same accumulated prefix, fresh strong exact path and
                    # zero-gated dense; no recurrent state or native run.
                    pd,dt=timed(lambda:ungated_dense_binary_float64(op,sumx,sumy)) if corrected and np.max(sumx)<=1 and np.max(sumy)<=1 else timed(lambda:op.bind_fast(sumx,sumy,'dense'))
                    pc,ct=timed(lambda:cached.bind(sumx,sumy))
                    pp,gt=timed(lambda:gate.bind(sumx,sumy,'dense')) if np.max(sumx)<=1 and np.max(sumy)<=1 else timed(lambda:op.bind_fast(sumx,sumy,'dense'))
                    records.append(dict(t=tick,source_sha=w['hashes'][tick],x_nnz=int(np.count_nonzero(x)),y_nnz=int(np.count_nonzero(y)),
                        output_hash=_sha(ref),exact_equal=exact_equal,max_abs_error=err,gate_dense_ledger=ledger,
                        timing_ns=times,timing_us={name:float(np.median(v)/1000) for name,v in times.items()},
                        prefix_noop=bool(noop),prefix_exact=bool(np.array_equal(pv,pd) and np.array_equal(pd,pc) and np.array_equal(pd,pp)),
                        prefix_noop_ns=pt,prefix_fresh_dense_ns=dt,prefix_fresh_cached_ns=ct,prefix_fresh_gate_ns=gt,
                        prefix_state_bytes=prefix.state_bytes))
                rows.append(dict(split=w['split'],source=w['source'],arm=w['arm'],records=records))
            panels.append(dict(view=view,input_dims=(p,p),width=width,gate_static_bytes=gate.static_bytes,
                cached_additional_bytes=cached.additional_bytes,complement_static_bytes=binary.static_bytes,
                hash_bytes=op.nbytes,rows=rows))
    return dict(seed=owner['seed'],initial=owner['initial'],native_sdr_hash=owner['native_sdr_hash'],
        integrated_blob=owner['integrated_blob'],source_physical_ticks=owner['physical_ticks'],new_physical_ticks=0,panels=panels)


def fit_gate_policy(owner):
    """Select only from declared source FIT rows, not HELD or another owner."""
    policy={}
    for panel in owner['panels']:
        rows=[r for w in panel['rows'] if w['split']=='fit' for r in w['records']]
        if not rows:raise ValueError('missing fit rows')
        def choose(modes):
            return min(modes,key=lambda mode:sum(r['timing_us'][mode] for r in rows))
        key=f"{panel['view']}:{panel['width']}"
        dense='dense_f64' if 'dense_f64' in rows[0]['timing_us'] else 'dense'
        bases=tuple(dense if x=='dense' else x for x in BASE)
        policy[key]={'gate_exact':choose(('gate_active','gate_dense','gate_direct')),
           'fixed_exact_no_cache':choose(('event',dense,'direct')),
           'fixed_any':choose(bases),'gate_any':choose(GATE+('zero_complement',))}
    return policy


def evaluate_gate_policy(owner,policy,splits):
    out=[]
    for panel in owner['panels']:
        key=f"{panel['view']}:{panel['width']}";sel=policy[key]
        rows=[r for w in panel['rows'] if w['split'] in splits for r in w['records']]
        if not rows:raise ValueError('missing evaluation rows')
        times={name:float(sum(r['timing_us'][mode] for r in rows)) for name,mode in sel.items()}
        zero=[r for r in rows if not r['x_nnz'] or not r['y_nnz']]
        active=[r for r in rows if r['x_nnz'] and r['y_nnz']]
        g=sel['gate_exact']
        out.append(dict(view=panel['view'],width=panel['width'],cases=len(rows),zero=len(zero),active=len(active),
            selected=sel,total_case_medians_us=times,
            gate_exact_count=sum(r['exact_equal'][g] for r in rows),
            eventful_median_us=float(np.median([r['timing_us'][g] for r in active])) if active else None,
            silent_median_us=float(np.median([r['timing_us'][g] for r in zero])) if zero else None,
            prefix_noop_count=sum(r['prefix_noop'] for r in rows),prefix_exact_count=sum(r['prefix_exact'] for r in rows),
            prefix_total_us={k:sum(r[k] for r in rows)/1000 for k in ('prefix_noop_ns','prefix_fresh_dense_ns','prefix_fresh_cached_ns','prefix_fresh_gate_ns')},
            gate_static_bytes=panel['gate_static_bytes'],cached_additional_bytes=panel['cached_additional_bytes'],
            complement_static_bytes=panel['complement_static_bytes'],hash_bytes=panel['hash_bytes']))
    return out


def compare_evidence(files):
    owners=[];protocols=set()
    for f in files:
        doc=json.loads(lzma.decompress(Path(f).read_bytes()))
        if not doc.get('minimal'):raise ValueError('minimal gate evidence required')
        protocols.add(bool(doc.get('normalized_dense')))
        owners.extend(doc['owners'])
    if len(protocols)!=1:raise ValueError('do not mix legacy and dtype-stable timing')
    if len(set(o['seed'] for o in owners))!=len(owners):
        raise ValueError('duplicate evidence owner')
    primary=next((o for o in owners if int(o['seed'])==13411),None)
    if primary is None:raise ValueError('13411 calibration owner missing')
    fit=fit_gate_policy(primary)
    return dict(fitted_from_seed=13411,fitted_split='fit',normalized_dense=next(iter(protocols)),policy=fit,
       first_cal=evaluate_gate_policy(primary,fit,('cal',)),
       first_held=evaluate_gate_policy(primary,fit,('held',)),
       independent=[dict(seed=o['seed'],panels=evaluate_gate_policy(o,fit,('fit','cal','held')))
          for o in owners if int(o['seed'])!=13411],
       note='Minimize sum of per-case median kernel latencies only on FIT. Every comparison uses a fixed backend on actual raw source support. Gate has no target oracle. Sum of case medians, not native tick throughput.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path(__file__).with_name('native_phasor_evidence.xz'))
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('physical_event_evidence.json.xz'))
    p.add_argument('--seeds',type=int,nargs='*')
    p.add_argument('--minimal',action='store_true')
    p.add_argument('--corrected',action='store_true',help='dtype-stable float64 dense binary baseline in minimal audit')
    p.add_argument('--compare',type=Path,nargs='+',help='compare completed minimal evidence files; choose on 13411 FIT only')
    args=p.parse_args()
    if args.compare:
        result=compare_evidence(args.compare)
        args.out.write_bytes(lzma.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),preset=6))
        print('policy',result['policy'],flush=True)
        return
    file_sha,owners=parse_source(args.source)
    result=[]
    for o in owners:
        if args.seeds and o['seed'] not in args.seeds:continue
        r=audit_minimal(o,corrected=args.corrected) if args.minimal else audit_owner(o)
        result.append(r)
        print(o['seed'],o['physical_ticks'],flush=True)
    if not result:raise ValueError('no requested completed owners')
    out=dict(source_name=args.source.name,source_file_sha=file_sha,new_physical_ticks=0,
        numpy=np.__version__,platform=platform.platform(),owners=result,
        note='Actual serialized binary zone_spikes verified SHA/clock; no additional physical ticks. Full 128-channel zone pairs and experimental fixed local 64-channel slices. Time includes validation/scan; static table memory charged. Independent 4-tick stream resets.',minimal=args.minimal,normalized_dense=args.corrected)
    args.out.write_bytes(lzma.compress(json.dumps(out,separators=(',',':'),allow_nan=False).encode(),preset=6))

if __name__=='__main__':main()
