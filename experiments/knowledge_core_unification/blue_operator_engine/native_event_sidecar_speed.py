"""Actual Flat/HMT14 full-tick benchmark with read-only binary sidecar.

No sidecar output is fed back to the organism. Physical clock always commits
one tick, including silent spike ticks. Full initial and terminal snapshots,
RNG, chemistry and physical outputs compared across balanced arm order.
"""
from __future__ import annotations
import argparse,base64,json,lzma,random,subprocess
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns
import numpy as np
import torch
import ziwago.organism.integrated as integrated
import ziwago.organism.flat as flat
import ziwago.core.harmonic_microzones as harmonic
from ziwago.core.harmonic_microzones import compile_native_tokens
from ziwago.cortex.moe_cortex import export_runtime_tree
from ..blue_zone_activation.benchmark import make_core
from ..blue_zone_activation.geometry import Geometry,unit
from ..blue_wave17_hypergraph.native_candidate import req,data_sha256,hasharray
from .native_phasor_transport import construct,rng_pin
from .tensor_sketch import TensorSketch,_frozen,_dense_conv
from .tensor_physical_events import ZeroGateBinarySketch

PRELIMINARY_SEEDS=(13661,13669)
SEEDS=(13673,13679)
ARMS=('no_sidecar','dense_binary','zero_gate')
WIDTH=512
REPS=3
COUNT=40
WARMUP=8
INTEGRATED_BLOB='644ca0a5cdceb30d2744518e03688272de9d9a60'
FLAT_BLOB='7d4d69a8e5e44d7882ed2fc177b017af73b5f449'
HARMONIC_BLOB='6a656b7ed04d290d66e8826d429f752ed67ea060'


def blob(path):
    return subprocess.check_output(['git','hash-object',str(Path(path).resolve())],text=True).strip()


def sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def pack(a):
    if a is None:return None
    if isinstance(a,torch.Tensor):a=a.detach().cpu().contiguous().numpy()
    a=np.ascontiguousarray(a)
    return dict(shape=list(a.shape),dtype=a.dtype.str,data=base64.b64encode(a.tobytes()).decode('ascii'),sha256=sha(a))


def physical_arrays(out):
    return dict(spikes=pack(out.zone_spikes),combined=pack(getattr(out,'combined_spikes',None)),
        mesh=pack(getattr(out,'mesh_activity',None)),presented=pack(getattr(out,'presented_input',None)),
        router=pack(out.zone_event_frames[0].router_input) if len(out.zone_event_frames)==1 else None)


class DenseBinarySidecar:
    """Strong exact baseline: signed binary gather + dense convolution,
    no special zero short-circuit and no cached pair table."""
    def __init__(self,op,normalize_dtype=True):
        self.op=op
        self.normalize_dtype=bool(normalize_dtype)
    def bind(self,left,right):
        op=self.op
        x=ZeroGateBinarySketch._checked(left,len(op.left_hash))
        y=ZeroGateBinarySketch._checked(right,len(op.right_hash))
        ix,iy=np.flatnonzero(x),np.flatnonzero(y)
        a=np.bincount(op.left_hash[ix],weights=op.left_sign[ix],minlength=op.width)
        b=np.bincount(op.right_hash[iy],weights=op.right_sign[iy],minlength=op.width)
        # NumPy's empty weighted bincount returns int64, not float64.
        # An integer all-zero np.convolve is far slower at these widths.
        # Force the same exact f64 arithmetic for nonempty and empty support.
        if self.normalize_dtype:
            a=a.astype(np.float64,copy=False)
            b=b.astype(np.float64,copy=False)
        out=_dense_conv(a,b)
        if not np.isfinite(out).all():raise FloatingPointError('nonfinite dense binary sketch')
        return _frozen(out,np.float64)


def source_ids(protocol='corrected'):
    # Disjoint from earlier actual source support/sparsify and phasor
    # cohorts. New independent Flat seeds and disjoint literal BPE IDs.
    old1=np.random.default_rng(13200).permutation(np.arange(32,50256))[:128*18]
    old2=np.random.default_rng(134000).choice(np.arange(32,50256),size=264,replace=False)
    pool=np.setdiff1d(np.arange(32,50256),np.r_[old1,old2])
    first=np.random.default_rng(136600).choice(pool,size=2*(COUNT//4)*3,replace=False).reshape(2,-1)
    if protocol=='preliminary':return first
    if protocol!='corrected':raise ValueError('unknown sidecar protocol')
    rest=np.setdiff1d(pool,first.ravel())
    return np.random.default_rng(136700).choice(rest,size=2*(COUNT//4)*3,replace=False).reshape(2,-1)


def build_schedule(core,seed,ids):
    ids=np.asarray(ids,dtype=int)
    req(ids.shape==(COUNT//4*3,) and len(np.unique(ids))==len(ids),'fresh unique source IDs')
    before=int(core.chemistry.tick)
    table=compile_native_tokens(core.vsa_encoder,ids.tolist(),dtype=np.float64)
    req(len({v.tobytes() for v in table.bins})==len(ids),'native SDR addresses unique')
    v=unit(table.flat);geo=Geometry(seed+145)
    rows=[];inputs=[]
    for i in range(COUNT//4):
        k=np.arange(3*i,3*i+3);tok=ids[k].tolist()
        frame=geo.frame(v[k],'factorized')
        raw=core.compute_stimulus_vec64(tok).detach().cpu().contiguous().numpy().reshape(64).astype(float)
        req(np.linalg.norm(raw)>1e-12,'native source anchor nonzero')
        _,stim,_,_=construct(frame.h,unit(raw),seed*1000+i)
        name='AB' if i%2==0 else 'BA'
        seq=np.asarray(stim[name],dtype=np.float32)
        req(seq.shape==(4,64),'declared four-bin source cue')
        rows.append(dict(source=i,tokens=tok,h_digest=frame.digest,pulse_order=name,stimuli=pack(seq),raw=pack(raw)))
        inputs.extend(torch.as_tensor(x.copy(),dtype=torch.float32) for x in seq)
    req(int(core.chemistry.tick)==before,'source extraction advanced clock')
    return inputs,rows,sha(table.bins)


def weight_hashes(snapshot):
    out={}
    def rec(v,path=()):
        if isinstance(v,dict):
            for k,a in v.items():rec(a,path+(k,))
        elif isinstance(v,(list,tuple)):
            for i,a in enumerate(v):rec(a,path+(i,))
        elif isinstance(v,torch.Tensor) and path:
            k=path[-1]
            if isinstance(k,str) and (k.lower().startswith('w_') or k.lower() in {'w','weight','weights','ip_gain','homeostatic_expert_theta','b_out','bias'}):
                out[json.dumps(list(path),separators=(',',':'))]=data_sha256(v)
    rec(snapshot);return out


def _sidecar_ledger(mode,nx,ny,p,q,width):
    if mode=='no_sidecar':return dict(products=0,hash_terms=0,support_scan_coefficients=0,validation_coefficients=0,selected='none',fold_additions=0)
    if mode=='zero_gate' and (nx==0 or ny==0):
        return dict(products=0,hash_terms=0,support_scan_coefficients=p if nx==0 else p+q,validation_coefficients=p+q,selected='zero',fold_additions=0)
    return dict(products=width**2,hash_terms=nx+ny,support_scan_coefficients=p+q,validation_coefficients=p+q,selected='dense',fold_additions=width-1)


def compare_records(arms):
    """Same rep/tick across actual independent arm executions."""
    base=arms['no_sidecar'];dense=arms['dense_binary'];gate=arms['zero_gate']
    req(len(base)==len(dense)==len(gate)==COUNT,'same tick count')
    physical=0;sidecar=0;chem=0;rng=0
    for a,b,c in zip(base,dense,gate):
        key=lambda r:(r['rep'],r['i'],r['clock_before'],r['clock_after'],r['cortical_before'],r['cortical_after'],r['input_sha'])
        req(key(a)==key(b)==key(c),'arm clock/input mismatch')
        req(a['physical']==b['physical']==c['physical'],'physical output bytes differ between arms')
        physical+=1
        req(a['chemistry_sha']==b['chemistry_sha']==c['chemistry_sha'],'chemistry differs between arms');chem+=1
        req(a['rng_sha']==b['rng_sha']==c['rng_sha'],'RNG differs between arms');rng+=1
        req(b['sidecar']==c['sidecar'],'dense/gate sidecar output bytes differ');sidecar+=1
    return dict(physical_equal=physical,sidecar_equal=sidecar,chemistry_equal=chem,rng_equal=rng)


def run(seed,ids,assets,outpath,protocol='corrected'):
    blobs=dict(integrated=blob(integrated.__file__),flat=blob(flat.__file__),harmonic=blob(harmonic.__file__))
    req(blobs==dict(integrated=INTEGRATED_BLOB,flat=FLAT_BLOB,harmonic=HARMONIC_BLOB),'exact HMT14 runtime blobs missing')
    core=make_core(seed,assets)
    result=dict(seed=seed,protocol=protocol,baseline_dtype='float64' if protocol=='corrected' else 'legacy_numpy_bincount',status='preflight',runtime_blobs=blobs,new_physical_ticks=0,arms=list(ARMS),
        width=WIDTH,reps=REPS,count=COUNT,warmup=WARMUP,records={},parity=[],rollback_verified=0,
        scope='actual full-tick read-only binary sidecar; no sidecar feedback, no clock skip',
        torch=torch.__version__,cuda_available=torch.cuda.is_available())
    def save():
        tmp=outpath.with_suffix('.tmp')
        tmp.write_bytes(lzma.compress(json.dumps(result,separators=(',',':'),allow_nan=False).encode(),preset=3));tmp.replace(outpath)
    save()
    try:
        core.configure_online_learning(enabled=False)
        inputs,sources,source_sha=build_schedule(core,seed,ids)
        op=TensorSketch.create(128,128,WIDTH,seed+310)
        dense=DenseBinarySidecar(op,normalize_dtype=protocol=='corrected');gate=ZeroGateBinarySketch(op)
        # One dense sidecar operation per tick, not inflated by multiple
        # widths. Gate adds only immutable zero output to common hash map.
        initial=core.export_runtime_state()
        pin=data_sha256(initial);rng0=rng_pin()
        tr=torch.random.get_rng_state().clone();py=random.getstate();nr=np.random.get_state()
        w0=weight_hashes(initial)
        result.update(status='running',sources=sources,source_sdr_sha=source_sha,initial_sha=pin,initial_rng_sha=rng0,
            initial_weights=w0,hash_bytes=op.nbytes,gate_static_bytes=gate.static_bytes)
        def restore():
            core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False)
            torch.random.set_rng_state(tr);random.setstate(py);np.random.set_state(nr)
            req(data_sha256(core.export_runtime_state())==pin and rng_pin()==rng0,'exact initial owner/RNG rollback')
            result['rollback_verified']+=1
        # Latin arm order: every arm occurs once in each position.
        base=np.random.default_rng(seed+791).permutation(ARMS).tolist()
        orders=[base[r:]+base[:r] for r in range(REPS)]
        result['arm_orders']=orders;save()
        for rep,order in enumerate(orders):
            group={};terminal={}
            for arm in order:
                restore()
                rows=[]
                for i,x in enumerate(inputs):
                    b=int(core.chemistry.tick);c0=int(core.moe_cortex.global_clock_tick)
                    start=perf_counter_ns()
                    out=core._single_tick_cortical_step(x,hippocampal_learning_override=False)
                    mid=perf_counter_ns()
                    try:
                        if arm=='no_sidecar':
                            val=None;copy=None;end=mid
                        else:
                            # Current observed events, detached independent CPU
                            # copy. No references from sidecar into core state.
                            copy=out.zone_spikes.detach().cpu().contiguous().numpy().copy()
                            req(copy.shape==(2,1,128),'actual two-zone binary events')
                            a,z=copy[:,0,:]
                            val=dense.bind(a,z) if arm=='dense_binary' else gate.bind(a,z,'dense')
                            end=perf_counter_ns()
                    finally:
                        # Executed after the timed components, even if a
                        # sidecar refuses after the physical tick committed.
                        req(int(core.chemistry.tick)==b+1 and int(core.moe_cortex.global_clock_tick)==c0+1,'exactly one committed full physical tick; sidecar cannot advance clock')
                        result['new_physical_ticks']+=1
                    q=out.zone_spikes.detach().cpu().contiguous().numpy()
                    req(q.shape==(2,1,128) and np.all((q==0)|(q==1)),'observed actual binary shape')
                    if copy is not None:req(copy.tobytes()==q.tobytes(),'sidecar changed observed input')
                    nx,ny=int(np.count_nonzero(q[0])),int(np.count_nonzero(q[1]))
                    rows.append(dict(rep=rep,i=i,warmup=i<WARMUP,input_sha=sha(x.numpy()),
                        clock_before=b,clock_after=b+1,cortical_before=c0,cortical_after=c0+1,
                        physical_ns=mid-start,sidecar_ns=end-mid,total_ns=end-start,
                        left_nnz=nx,right_nnz=ny,physical=physical_arrays(out),sidecar=pack(val),
                        chemistry_sha=data_sha256(export_runtime_tree(core.chemistry)),rng_sha=rng_pin(),
                        ledger=_sidecar_ledger(arm,nx,ny,128,128,WIDTH)))
                after=core.export_runtime_state()
                wh=weight_hashes(after)
                terminal[arm]=dict(full_sha=data_sha256(after),rng_sha=rng_pin(),weights=wh,
                    changed_from_initial=sorted(k for k in set(w0)|set(wh) if w0.get(k)!=wh.get(k)))
                group[arm]=rows
                result['records'][f'{rep}:{arm}']=dict(rows=rows,terminal=terminal[arm])
                save()
                print(seed,rep,arm,result['new_physical_ticks'],flush=True)
            parity=compare_records(group)
            ref=terminal['no_sidecar']
            req(terminal['dense_binary']==ref==terminal['zero_gate'],'terminal full state/weight/RNG differs between arms')
            parity.update(rep=rep,terminal_full_equal=True,terminal_weights_equal=True,
                terminal_rng_equal=True,terminal_sha=ref['full_sha'],named_weight_paths=len(ref['weights']),
                named_weights_changed_from_initial=len(ref['changed_from_initial']))
            result['parity'].append(parity);save()
        restore()
        result.update(status='complete',rollback_exact=True,source_clock_unchanged=True)
        req(result['new_physical_ticks']==REPS*COUNT*len(ARMS),'physical tick ledger mismatch')
        save()
        return result
    except BaseException as e:
        result.update(status='failed',error=type(e).__name__+': '+str(e));save();raise
    finally:core.close()


def summarize(owners):
    out=[]
    for o in owners:
        req(o['status']=='complete','completed owner required')
        result={}
        for arm in ARMS:
            rec=[r for rep in range(REPS) for r in o['records'][f'{rep}:{arm}']['rows'] if not r['warmup']]
            med=lambda k:float(np.median([r[k] for r in rec])/1000)
            mean=lambda k:float(np.mean([r[k] for r in rec])/1000)
            result[arm]=dict(timed=len(rec),silent=sum(not r['left_nnz'] or not r['right_nnz'] for r in rec),
                mean_tick_us=mean('physical_ns'),median_tick_us=med('physical_ns'),
                mean_reader_us=mean('sidecar_ns'),median_reader_us=med('sidecar_ns'),
                mean_total_us=mean('total_ns'),median_total_us=med('total_ns'),
                p95_total_us=float(np.quantile([r['total_ns'] for r in rec],.95)/1000),
                total_product_count=sum(r['ledger']['products'] for r in rec),
                total_hash_terms=sum(r['ledger']['hash_terms'] for r in rec))
        diffs=[];per_rep=[];side_diff=[];blocks=[]
        for rep in range(REPS):
            dense=[r for r in o['records'][f'{rep}:dense_binary']['rows'] if not r['warmup']]
            gate=[r for r in o['records'][f'{rep}:zero_gate']['rows'] if not r['warmup']]
            v=[(a['total_ns']-b['total_ns'])/1000 for a,b in zip(dense,gate)]
            s=[(a['sidecar_ns']-b['sidecar_ns'])/1000 for a,b in zip(dense,gate)]
            diffs.extend(v);side_diff.extend(s);per_rep.append(float(np.mean(v)))
            blocks+= [float(np.mean(v[i:i+4])) for i in range(0,len(v),4)]
        rng=np.random.default_rng(o['seed']+93)
        # Paired 4-tick block resampling is descriptive, not an independent
        # trial confidence interval for the full system.
        samples=rng.choice(blocks,size=(2000,len(blocks)),replace=True).mean(1)
        out.append(dict(seed=o['seed'],arms=result,paired_total_mean_us=float(np.mean(diffs)),
            paired_total_median_us=float(np.median(diffs)),paired_total_std_us=float(np.std(diffs)),
            paired_total_block_resample_q025_q975_us=np.quantile(samples,[.025,.975]).tolist(),
            paired_rep_mean_us=per_rep,paired_reader_mean_us=float(np.mean(side_diff)),
            paired_reader_median_us=float(np.median(side_diff)),physical_ticks=o['new_physical_ticks'],
            terminal_parity=o['parity'],rollback_verified=o['rollback_verified']))
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--folder',type=Path,default=Path(__file__).parent)
    p.add_argument('--protocol',choices=('corrected','preliminary'),default='corrected')
    args=p.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    owners=[]
    seeds=SEEDS if args.protocol=='corrected' else PRELIMINARY_SEEDS
    for seed,ids in zip(seeds,source_ids(args.protocol)):
        owners.append(run(seed,ids,args.assets,args.folder/f'native_event_sidecar_evidence_{seed}.json.xz',args.protocol))
    (args.folder/('native_event_sidecar_evidence_summary.json' if args.protocol=='corrected' else 'native_event_sidecar_evidence_summary_prelim.json')).write_text(json.dumps(summarize(owners),indent=2,allow_nan=False))

if __name__=='__main__':main()
