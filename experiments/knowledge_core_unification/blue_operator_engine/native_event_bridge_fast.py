"""Read-only immediate CPU torch->NumPy bridge for actual binary event sidecar.

No retained native tensor/view, no mutation, no GPU performance claim. Safe
copy fallback when CPU contiguous-view preconditions are not satisfied.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import argparse,base64,json,lzma,random
import numpy as np
import torch
from .tensor_sketch import TensorSketch
from .tensor_physical_events import ZeroGateBinarySketch,parse_source
from .native_event_sidecar_speed import (DenseBinarySidecar,build_schedule,source_ids as previous_ids,
    pack,sha,physical_arrays,weight_hashes,blob,INTEGRATED_BLOB,FLAT_BLOB,HARMONIC_BLOB,
    make_core,req,data_sha256,rng_pin,export_runtime_tree,integrated,flat,harmonic,REPS,COUNT,WARMUP)

SEEDS=(13721,13723)
ARMS=('dense_copy','gate_copy','gate_view')
WIDTH=512
_NUMPY_DTYPES=frozenset((torch.bool,torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64,
                        torch.float16,torch.float32,torch.float64))
_REAL_DTYPES=_NUMPY_DTYPES|{torch.bfloat16}


@dataclass(frozen=True)
class BridgeReceipt:
    path: str
    fallback_reason: str|None
    input_dtype: str
    input_device: str
    input_shape: tuple[int,...]
    input_contiguous: bool
    copied_host_bytes: int
    device_transfer: bool
    binary_validated: bool
    immediate_contract: bool


class NativeEventBridge:
    """CPU contiguous view is allowed ONLY for synchronous immediate read.

    The caller must guarantee no concurrent writer until this method returns.
    The local NumPy view is made readonly, discarded before return, and
    all output arrays are independent immutable bytes-backed values.
    """
    def __init__(self,op):
        if len(op.left_hash)!=128 or len(op.right_hash)!=128:
            raise ValueError('expected physical two-zone128 pair operator')
        self.op=op
        self.gate=ZeroGateBinarySketch(op)
        self.dense=DenseBinarySidecar(op,normalize_dtype=True)

    @staticmethod
    def _checked_tensor(t):
        if not isinstance(t,torch.Tensor) or tuple(t.shape)!=(2,1,128):
            raise ValueError('expected actual physical event tensor [2,1,128]')
        if t.layout!=torch.strided or t.dtype not in _REAL_DTYPES or t.device.type=='meta':
            raise ValueError('unsupported event tensor layout/dtype/device')
        return t.detach()

    @staticmethod
    def _view_reason(t,immediate):
        if not immediate:return 'immediate_contract_unavailable'
        if t.device.type!='cpu':return 'device_transfer_required'
        if not t.is_contiguous():return 'noncontiguous'
        if t.dtype not in _NUMPY_DTYPES:return 'numpy_dtype_unsupported'
        if t.is_neg() or t.is_conj():return 'lazy_value_flags'
        return None

    @staticmethod
    def _copy(t):
        # Unsupported NumPy bfloat16 is accepted only after exact binary
        # validation in torch, then conversion to float32 is lossless for
        # 0/1. No approximation or omitted validation.
        if t.dtype not in _NUMPY_DTYPES:
            if not bool(torch.all((t==0)|(t==1)).item()):
                raise ValueError('nonbinary unsupported-dtype event tensor')
            t=t.to(torch.float32)
        t=t.resolve_neg().resolve_conj()
        a=t.cpu().contiguous().numpy().copy()
        a.setflags(write=False)
        return a

    def execute(self,tensor,mode='gate_view',immediate=False):
        if mode not in ('dense_copy','gate_copy','gate_view','torch_zero'):
            raise ValueError('unknown bridge mode')
        t=self._checked_tensor(tensor)
        reason=self._view_reason(t,immediate)
        if mode in ('dense_copy','gate_copy') or reason is not None:
            a=self._copy(t)
            v=self.dense.bind(a[0,0],a[1,0]) if mode=='dense_copy' else self.gate.bind(a[0,0],a[1,0],'dense')
            path='explicit_copy' if mode in ('dense_copy','gate_copy') else 'fallback_copy'
            return v,BridgeReceipt(path,None if path=='explicit_copy' else reason,str(t.dtype),str(t.device),
                tuple(t.shape),bool(t.is_contiguous()),int(a.nbytes),t.device.type!='cpu',True,bool(immediate))
        if mode=='torch_zero':
            # CPU-only exact early zero test; still validate BOTH full input
            # vectors before returning the mathematical zero. Nonempty case
            # uses the same validated view path as gate_view, no bypass.
            if not bool(torch.any(t[0]).item()) or not bool(torch.any(t[1]).item()):
                if not bool(torch.all((t==0)|(t==1)).item()):
                    raise ValueError('nonbinary physical event input')
                return self.gate._zero,BridgeReceipt('torch_zero',None,str(t.dtype),str(t.device),
                    tuple(t.shape),True,0,False,True,True)
        a=t.numpy();a.setflags(write=False)
        v=self.gate.bind(a[0,0],a[1,0],'dense')
        # Independent output: no native tensor or NumPy view retained in
        # bridge metadata or operator state.
        return v,BridgeReceipt('cpu_view',None,str(t.dtype),str(t.device),tuple(t.shape),
            True,0,False,True,True)


def source_ids():
    old1=np.random.default_rng(13200).permutation(np.arange(32,50256))[:128*18]
    old2=np.random.default_rng(134000).choice(np.arange(32,50256),size=264,replace=False)
    old3=np.r_[previous_ids('preliminary').ravel(),previous_ids('corrected').ravel()]
    pool=np.setdiff1d(np.arange(32,50256),np.r_[old1,old2,old3])
    return np.random.default_rng(137200).choice(pool,size=len(SEEDS)*(COUNT//4)*3,replace=False).reshape(len(SEEDS),-1)


def compare(group):
    a,b,c=(group[k] for k in ARMS)
    req(len(a)==len(b)==len(c)==COUNT,'same arm count')
    n=0
    for x,y,z in zip(a,b,c):
        fields=('rep','i','clock_before','clock_after','cortical_before','cortical_after','input_sha','physical','chemistry_sha','rng_sha','sidecar')
        req(all(x[k]==y[k]==z[k] for k in fields),'physical/RNG/sidecar byte parity failed')
        n+=1
    return n


def native_run(seed,ids,assets,outpath):
    blobs=dict(integrated=blob(integrated.__file__),flat=blob(flat.__file__),harmonic=blob(harmonic.__file__))
    req(blobs==dict(integrated=INTEGRATED_BLOB,flat=FLAT_BLOB,harmonic=HARMONIC_BLOB),'exact HMT14 runtime blobs missing')
    core=make_core(seed,assets)
    result=dict(seed=seed,status='preflight',runtime_blobs=blobs,new_physical_ticks=0,width=WIDTH,arms=ARMS,
        protocol='read-only immediate CPU event boundary',torch=torch.__version__,cuda_available=torch.cuda.is_available(),
        reps=REPS,count=COUNT,warmup=WARMUP,records={},parity=[],rollback_verified=0)
    def save():
        tmp=outpath.with_suffix('.tmp')
        tmp.write_bytes(lzma.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),preset=3));tmp.replace(outpath)
    save()
    try:
        core.configure_online_learning(enabled=False)
        inputs,sources,sdr=build_schedule(core,seed,ids)
        op=TensorSketch.create(128,128,WIDTH,seed+310)
        bridge=NativeEventBridge(op)
        init=core.export_runtime_state();pin=data_sha256(init);rpin=rng_pin();iw=weight_hashes(init)
        tr=torch.random.get_rng_state().clone();py=random.getstate();nr=np.random.get_state()
        result.update(status='running',sources=sources,source_sdr_sha=sdr,initial_sha=pin,initial_rng_sha=rpin,
            initial_weights=iw,hash_bytes=op.nbytes,gate_static_bytes=bridge.gate.static_bytes)
        def restore():
            core.load_runtime_state(init,remove_missing_attributes=True,_transactional=False)
            torch.random.set_rng_state(tr);random.setstate(py);np.random.set_state(nr)
            req(data_sha256(core.export_runtime_state())==pin and rng_pin()==rpin,'exact initial owner/RNG rollback')
            result['rollback_verified']+=1
        base=np.random.default_rng(seed+791).permutation(ARMS).tolist()
        orders=[base[r:]+base[:r] for r in range(REPS)]
        result['arm_orders']=orders;save()
        for rep,order in enumerate(orders):
            group={};ends={}
            for arm in order:
                restore();rows=[]
                for i,x in enumerate(inputs):
                    b=int(core.chemistry.tick);c0=int(core.moe_cortex.global_clock_tick)
                    start=perf_counter_ns()
                    out=core._single_tick_cortical_step(x,hippocampal_learning_override=False)
                    mid=perf_counter_ns()
                    try:
                        # Current tensor, immediate same-thread read before
                        # any next physical tick; no retain native view.
                        val,receipt=bridge.execute(out.zone_spikes,arm,immediate=True)
                        end=perf_counter_ns()
                    finally:
                        req(int(core.chemistry.tick)==b+1 and int(core.moe_cortex.global_clock_tick)==c0+1,'exactly one committed physical tick')
                        result['new_physical_ticks']+=1
                    q=out.zone_spikes.detach().cpu().contiguous().numpy()
                    req(q.shape==(2,1,128) and np.all((q==0)|(q==1)),'observed actual binary output')
                    nx,ny=int(np.count_nonzero(q[0])),int(np.count_nonzero(q[1]))
                    rows.append(dict(rep=rep,i=i,warmup=i<WARMUP,input_sha=sha(x.numpy()),
                        clock_before=b,clock_after=b+1,cortical_before=c0,cortical_after=c0+1,
                        physical_ns=mid-start,reader_ns=end-mid,total_ns=end-start,left_nnz=nx,right_nnz=ny,
                        physical=physical_arrays(out),sidecar=pack(val),bridge=asdict(receipt),
                        chemistry_sha=data_sha256(export_runtime_tree(core.chemistry)),rng_sha=rng_pin()))
                after=core.export_runtime_state();wh=weight_hashes(after)
                ends[arm]=dict(full_sha=data_sha256(after),rng_sha=rng_pin(),weights=wh,
                    changed_from_initial=sorted(k for k in set(iw)|set(wh) if iw.get(k)!=wh.get(k)))
                group[arm]=rows;result['records'][f'{rep}:{arm}']=dict(rows=rows,terminal=ends[arm]);save()
                print(seed,rep,arm,result['new_physical_ticks'],flush=True)
            n=compare(group)
            req(ends[ARMS[0]]==ends[ARMS[1]]==ends[ARMS[2]],'terminal full owner/RNG/weight differs')
            result['parity'].append(dict(rep=rep,matched_tick_groups=n,terminal_equal=True,
                terminal_sha=ends[ARMS[0]]['full_sha'],named_weight_paths=len(iw),
                changed_from_initial=ends[ARMS[0]]['changed_from_initial']));save()
        restore()
        result.update(status='complete',rollback_exact=True)
        req(result['new_physical_ticks']==REPS*COUNT*len(ARMS),'physical count')
        save();return result
    except BaseException as e:
        result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()


def decode_pack(record):
    raw=base64.b64decode(record['data'],validate=True)
    req(sha256(raw).hexdigest()==record['sha256'],'raw measured array SHA mismatch')
    return np.frombuffer(raw,dtype=np.dtype(record['dtype'])).reshape(record['shape'])


def detached_audit(phasor_source,sidecar_files):
    source_sha,owners=parse_source(phasor_source)
    cohorts=[]
    for o in owners:
        cohorts.append(dict(seed=o['seed'],scope='isolated_actual_phasor_windows',
            events=[(w['hashes'][t],w['spikes'][t].reshape(2,1,128)) for w in o['windows'] for t in range(4)]))
    for f in sidecar_files:
        o=json.loads(lzma.decompress(Path(f).read_bytes()))
        req(o['status']=='complete' and o['protocol']=='corrected','completed corrected sidecar source')
        rows=o['records']['0:no_sidecar']['rows']
        cohorts.append(dict(seed=o['seed'],scope='continuous_actual_sidecar_ticks',
            events=[(r['physical']['spikes']['sha256'],decode_pack(r['physical']['spikes'])) for r in rows]))
    results=[]
    for co in cohorts:
        op=TensorSketch.create(128,128,WIDTH,co['seed']+310)
        bridge=NativeEventBridge(op);rng=np.random.default_rng(co['seed']+88)
        rows=[]
        for i,(pin,a) in enumerate(co['events']):
            req(sha(a)==pin,'actual measured source bytes')
            t=torch.as_tensor(np.array(a,copy=True))
            modes=('dense_copy','gate_copy','gate_view','torch_zero')
            outputs={k:bridge.execute(t,k,immediate=True) for k in modes}
            ref=outputs['dense_copy'][0]
            req(all(v[0].tobytes()==ref.tobytes() for v in outputs.values()),'detached bridge parity')
            times={k:[] for k in modes}
            for rep in range(9):
                for mode in rng.permutation(modes):
                    mode=str(mode)
                    start=perf_counter_ns();bridge.execute(t,mode,immediate=True);ns=perf_counter_ns()-start
                    if rep>=2:times[mode].append(int(ns))
            req(sha(t.numpy())==pin,'bridge modified actual input')
            # Same genuine values in an explicitly noncontiguous storage
            # view. This is a layout fallback test, not a physical trace.
            backing=torch.zeros((2,1,256),dtype=t.dtype)
            view=backing[:,:,::2];view.copy_(t)
            v,fb=bridge.execute(view,'gate_view',immediate=True)
            req(v.tobytes()==ref.tobytes() and fb.path=='fallback_copy','strided actual-value fallback parity')
            rows.append(dict(i=i,source_sha=pin,left_nnz=int(np.count_nonzero(a[0])),right_nnz=int(np.count_nonzero(a[1])),
                output_hash=sha(ref),bridge={k:asdict(v[1]) for k,v in outputs.items()},
                strided_fallback=asdict(fb),timing_ns=times,timing_us={k:float(np.median(v)/1000) for k,v in times.items()}))
        results.append(dict(seed=co['seed'],scope=co['scope'],rows=rows))
    return dict(phasor_source_sha=source_sha,new_physical_ticks=0,cohorts=results)


def summarize(owners,detached):
    native=[]
    for o in owners:
        rows={}
        for arm in ARMS:
            r=[r for rep in range(REPS) for r in o['records'][f'{rep}:{arm}']['rows'] if not r['warmup']]
            rows[arm]=dict(n=len(r),silent=sum(not x['left_nnz'] or not x['right_nnz'] for x in r),
                mean_reader_us=float(np.mean([x['reader_ns'] for x in r])/1000),median_reader_us=float(np.median([x['reader_ns'] for x in r])/1000),
                mean_tick_us=float(np.mean([x['physical_ns'] for x in r])/1000),mean_total_us=float(np.mean([x['total_ns'] for x in r])/1000),
                median_total_us=float(np.median([x['total_ns'] for x in r])/1000),
                fallback_count=sum(x['bridge']['path']=='fallback_copy' for x in r),
                bytes_copied=sum(x['bridge']['copied_host_bytes'] for x in r),
                path_counts={k:sum(x['bridge']['path']==k for x in r) for k in sorted({x['bridge']['path'] for x in r})})
        diffs=[];blocks=[];rep_means=[];reader=[]
        for rep in range(REPS):
            a=[r for r in o['records'][f'{rep}:gate_copy']['rows'] if not r['warmup']]
            b=[r for r in o['records'][f'{rep}:gate_view']['rows'] if not r['warmup']]
            v=[(x['total_ns']-y['total_ns'])/1000 for x,y in zip(a,b)]
            reader.extend((x['reader_ns']-y['reader_ns'])/1000 for x,y in zip(a,b))
            diffs.extend(v);rep_means.append(float(np.mean(v)));blocks.extend(float(np.mean(v[i:i+4]))for i in range(0,len(v),4))
        rng=np.random.default_rng(o['seed']+93);res=rng.choice(blocks,size=(2000,len(blocks)),replace=True).mean(1)
        native.append(dict(seed=o['seed'],arms=rows,paired_copy_view_reader_mean_us=float(np.mean(reader)),paired_copy_view_total_mean_us=float(np.mean(diffs)),
            paired_total_std_us=float(np.std(diffs)),paired_rep_means_us=rep_means,block_resample_interval_us=np.quantile(res,[.025,.975]).tolist(),
            ticks=o['new_physical_ticks'],parity=o['parity'],rollback=o['rollback_verified']))
    dr=[]
    for co in detached['cohorts']:
        r=co['rows'];d={}
        for mode in ('dense_copy','gate_copy','gate_view','torch_zero'):
            d[mode]=dict(mean_case_medians_us=float(np.mean([x['timing_us'][mode] for x in r])),
                median_case_medians_us=float(np.median([x['timing_us'][mode] for x in r])),
                path_counts={k:sum(x['bridge'][mode]['path']==k for x in r) for k in sorted({x['bridge'][mode]['path'] for x in r})},
                copied_host_bytes=sum(x['bridge'][mode]['copied_host_bytes'] for x in r))
        dr.append(dict(seed=co['seed'],scope=co['scope'],n=len(r),arms=d,strided_fallback_exact=len(r)))
    return dict(native=native,detached=dr)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--folder',type=Path,default=Path(__file__).parent)
    args=p.parse_args();folder=args.folder
    owners=[]
    for seed,ids in zip(SEEDS,source_ids()):
        owners.append(native_run(seed,ids,args.assets,folder/f'native_event_bridge_evidence_{seed}.json.xz'))
    detached=detached_audit(folder/'native_phasor_evidence.xz',[folder/f'native_event_sidecar_evidence_{s}.json.xz' for s in (13673,13679)])
    (folder/'native_event_bridge_evidence_detached.json.xz').write_bytes(lzma.compress(json.dumps(detached,separators=(',',':'),allow_nan=False).encode(),preset=6))
    (folder/'native_event_bridge_evidence_summary.json').write_text(json.dumps(summarize(owners,detached),indent=2,allow_nan=False))

if __name__=='__main__':main()
