"""Reproducible detached benchmark of equal-width Phasor operators.

FIT, CAL, HELD use disjoint generated source vectors. No neuron tick claims.
Run from repo root:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m \
    experiments.knowledge_core_unification.blue_operator_engine.benchmark_phasors
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
from time import perf_counter
import numpy as np
from .phasors import PhasePermutation, encode_events, decode_events, fit_phase_permutation, pack_complex, unpack_real
from .tensor_sketch import TensorSketch

WIDTH=32
SLOTS=(12,12,8)
SEEDS=(12301,12307,12311,12317,12319,12323,12329,12343)
COUNTS=(48,32,128)
BINS=(4,8,16,32,64,128)


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def relative(pred,target):
    return float(np.linalg.norm(pred-target)/max(np.linalg.norm(target),1e-15))


def cleanup(pred, target):
    """Known target dictionary only; not an inference that synthesizes facts."""
    pred=unit(pred)
    target=unit(target)
    mat=np.real(pred @ target.conj().T)
    return int(np.count_nonzero(mat.argmax(1)==np.arange(len(target))))


def local_cyclic(shifts):
    p=[]
    i=0
    for d,shift in zip(SLOTS,shifts):
        p.extend((np.arange(d)+shift)%d+i)
        i+=d
    return np.array(p)


def local_control(rng):
    shift=np.array([rng.integers(1,d) for d in SLOTS])
    phi=2*np.pi*rng.integers(0,32,WIDTH)/32
    return PhasePermutation(local_cyclic(shift),phi)


def fit_cyclic(x,y,calx,caly,fit_gain=False):
    """Select each role's shift using CAL residual; only observed transitions."""
    shifts=[]
    phases=[]
    gains=[]
    counts=[]
    i=0
    for d in SLOTS:
        xx,yy=x[:,i:i+d],y[:,i:i+d]
        cx,cy=calx[:,i:i+d],caly[:,i:i+d]
        candidates=[]
        for shift in range(d):
            p=(np.arange(d)+shift)%d
            op=fit_phase_permutation(xx,yy,p,fit_gain)
            candidates.append((relative(op.apply(cx),cy),shift,op))
        loss,shift,op=min(candidates,key=lambda row:(row[0],row[1]))
        shifts.append(shift)
        phases.extend(op.phase)
        gains.extend(op.gain)
        counts.append(len(candidates))
        i+=d
    return PhasePermutation(local_cyclic(shifts), phases, gains), tuple(shifts), int(sum(counts))


def median_us(fn,repetitions=61):
    for _ in range(5): fn()
    samples=[]
    for _ in range(repetitions):
        t=perf_counter(); fn(); samples.append((perf_counter()-t)*1e6)
    return float(np.median(samples))


def run(seed):
    rng=np.random.default_rng(seed)
    train_n,cal_n,held_n=COUNTS
    prefix=train_n+cal_n
    # Unit phase sources. Independently generated rows; no overlap of FIT,
    # CAL and HELD. These are not natural-language semantic labels.
    z=np.exp(1j*rng.uniform(-np.pi,np.pi,(prefix+held_n,WIDTH)))
    x,c,h=z[:train_n],z[train_n:prefix],z[prefix:]
    a,b=local_control(rng),local_control(rng)
    noiseless={'A':a.apply(z),'B':b.apply(z)}
    true={'A':a,'B':b}
    path_true={'AB':a.then(b),'BA':b.then(a)}
    result={'seed':seed,'source_rows':list(COUNTS),'slots_real':[2*d for d in SLOTS], 'conditions':[]}
    for sigma in [0.,.05,.2,.5]:
        learned={}; phaseonly={}; sham={}; fitted_gain={}
        train_diag={}
        for name, y0 in noiseless.items():
            y=y0[:prefix]*np.exp(1j*rng.normal(scale=sigma,size=(prefix,WIDTH)))
            fit,shifts,n_candidates=fit_cyclic(x,y[:train_n],c,y[train_n:],False)
            learned[name]=fit
            phaseonly[name]=fit_phase_permutation(x,y[:train_n],np.arange(WIDTH),False)
            # Equal monomial family and same storage, incorrect shifted source
            # coordinates. Fit own phases on FIT, not true label permutation.
            sh=np.array(shifts)+1
            sh=local_cyclic(sh)
            sham[name]=fit_phase_permutation(x,y[:train_n],sh,False)
            fitted_gain[name]=fit_phase_permutation(x,y[:train_n],fit.permutation,True)
            train_diag[name]={'perm_correct':int(np.count_nonzero(fit.permutation==true[name].permutation)), 'candidates':n_candidates}
            if name=='A':
                a_before_b=fit.apply(h).copy()
        cond={'phase_noise_sigma':sigma,'learned':train_diag,'paths':{}}
        for path, targetop in path_true.items():
            target=targetop.apply(h)
            modes={
                'learned':learned[path[0]].then(learned[path[1]]),
                'phaseonly':phaseonly[path[0]].then(phaseonly[path[1]]),
                'wrong_local_permutation_sham':sham[path[0]].then(sham[path[1]]),
                'learned_gain':fitted_gain[path[0]].then(fitted_gain[path[1]]),
                'static_first':learned[path[0]],'static_second':learned[path[1]]}
            cond['paths'][path]={}
            for name,op in modes.items():
                p=op.apply(h)
                cond['paths'][path][name]={
                    'relative_error':relative(p,target), 'cleanup_correct':cleanup(p,target),
                    'inverse_error':relative(op.inverse().apply(p),h)}
        # Same held rows, AB and BA truth distinct. Test ability to separate
        # two order alternatives per input. Learned never sees composition.
        p_ab=learned['A'].then(learned['B']).apply(h)
        p_ba=learned['B'].then(learned['A']).apply(h)
        t_ab=path_true['AB'].apply(h); t_ba=path_true['BA'].apply(h)
        cond['order_ab_correct']=int(np.sum(np.linalg.norm(p_ab-t_ab,axis=1)<np.linalg.norm(p_ab-t_ba,axis=1)))
        cond['order_ba_correct']=int(np.sum(np.linalg.norm(p_ba-t_ba,axis=1)<np.linalg.norm(p_ba-t_ab,axis=1)))
        cond['order_truth_median_relative_distance']=float(np.median(np.linalg.norm(t_ab-t_ba,axis=1)/np.linalg.norm(t_ab,axis=1)))
        # Retention at fixed operator bank: learning B does not mutate A.
        anew=learned['A'].apply(h)
        cond['A_exact_copy_rows']=int(np.sum(np.all(anew==a_before_b,axis=1)))
        result['conditions'].append(cond)
    e_op=a.then(b)
    result['quantization']=[]
    for bins in BINS:
        ev=encode_events(h,bins)
        decoded=decode_events(ev)
        p=e_op.apply(decoded)
        target=e_op.apply(h)
        row={'bins':bins,'max_abs_angle':float(np.max(abs(np.angle(decoded*h.conj())))),
             'bound':np.pi/bins,'relative_error':relative(p,target),'cleanup_correct':cleanup(p,target),
             'events':ev.count,'packed_real_channels':2*WIDTH,
             'event_payload_bits_per_row':ev.ideal_payload_bits/held_n,
             'actual_payload_bytes_per_row':ev.payload_nbytes/held_n}
        # Actual phase-grid exact shift only when compatible bins; otherwise
        # explicitly mark unsupported rather than re-rounding operator phase.
        try:
            shifted=e_op.apply_events(ev)
            recovered=e_op.inverse().apply_events(shifted)
            row['exact_grid_event_roundtrip']=bool(np.array_equal(ev.indices,recovered.indices) and np.array_equal(ev.time_bins,recovered.time_bins))
            row['continuous_vs_grid_max_error']=float(np.max(abs(decode_events(shifted)-p)))
        except ValueError:
            row['exact_grid_event_roundtrip']=None
        result['quantization'].append(row)
    # Amplitude side payload and random silence. Shape still equal 64 real.
    amplitudes=rng.uniform(0,1,(held_n,WIDTH))
    amplitudes[rng.random(amplitudes.shape)<.5]=0
    h_amp=amplitudes*h
    amp_rows=[]
    for bits in [0,2,4,8,16]:
        ev=encode_events(h_amp,32,bits)
        recovered=decode_events(ev)
        p=e_op.apply_events(ev)
        inv=e_op.inverse().apply_events(p)
        amp_rows.append({'bits':bits,'events':ev.count,'relative_error':relative(recovered,h_amp),
                         'max_amplitude_error':float(np.max(abs(abs(recovered)-abs(h_amp)))),
                         'payload_bits_per_row':ev.ideal_payload_bits/held_n,
                         'exact_timing_and_amplitude_code_inverse':bool(np.array_equal(ev.indices,inv.indices)
                            and np.array_equal(ev.time_bins,inv.time_bins)
                            and np.array_equal(ev.amplitude_codes,inv.amplitude_codes))})
    result['amplitude']=amp_rows
    # Fit general positive per-channel amplitude as a *different contract*
    # from unitary maps: inverse works, inner-product geometry does not in general.
    g=rng.uniform(.25,2.,WIDTH)
    gop=PhasePermutation(a.permutation,a.phase,g)
    amp_target=gop.apply(z)
    fit,gshifts,_=fit_cyclic(x,amp_target[:train_n],c,amp_target[train_n:prefix],True)
    result['amplitude_fit']={'relative_error':relative(fit.apply(h),amp_target[prefix:]),
        'inverse_error':relative(fit.inverse().apply(fit.apply(h)),h),'gram_relative_drift':relative(
        fit.apply(h)@fit.apply(h).conj().T,h@h.conj().T)}
    # Compare recovery under a known partner at fixed real output dimension.
    # TensorSketch's binding task differs: not a monomial isometry and not
    # advertised as invertible. Report rank/pseudoinverse, not a superiority
    # claim for symbolic pair learning.
    sketch=TensorSketch.create(64,64,64,seed+100)
    partner=unit(rng.normal(size=64))
    eye=np.eye(64)
    mat=np.column_stack([sketch.bind(xj,partner,mode='outer') for xj in eye])
    mat_rank=int(np.linalg.matrix_rank(mat,tol=1e-10))
    pinv=np.linalg.pinv(mat,rcond=1e-10)
    real=pack_complex(h)
    exact=np.stack([sketch.bind(r,partner,mode='dense') for r in real])
    np.testing.assert_allclose(exact, real@mat.T,atol=1e-11)
    op_real=e_op.apply_real(real)
    amp_base=np.sqrt(np.mean(exact**2))
    phase_base=np.sqrt(np.mean(op_real**2))
    rows=[]
    for noise in [0.,.01,.05,.2,.5]:
        common=rng.normal(size=real.shape)
        sk=exact+noise*amp_base*common
        ph=op_real+noise*phase_base*common
        rec_sk=sk@pinv.T
        rec_ph=e_op.inverse().apply_real(ph)
        rows.append({'relative_input_noise':noise,'sketch_reconstruction_error':relative(rec_sk,real),
            'phase_reconstruction_error':relative(rec_ph,real),'sketch_dictionary_cleanup':cleanup(rec_sk,real),
            'phase_dictionary_cleanup':cleanup(rec_ph,real)})
    q=h[0]
    ev=encode_events(q,32)
    compiled=e_op.compile(32)
    # Distinct sparse activations, before decoding. Record reference and
    # compiled latency, actual payload bytes, and exact parity on the grid.
    event_perf=[]
    for density in [0.,.05,.2,.5,1.]:
        u=q.copy()
        active=round(density*len(u)); idx=rng.permutation(len(u))[active:]; u[idx]=0.
        events=encode_events(u,32)
        ref=e_op.apply_events(events); fast=compiled.apply_events(events)
        assert np.array_equal(ref.indices,fast.indices) and np.array_equal(ref.time_bins,fast.time_bins)
        event_perf.append({'density':density,'actual_count':events.count,'payload_bytes':events.payload_nbytes,
          'ideal_payload_bits':events.ideal_payload_bits,
          'reference_us':median_us(lambda:e_op.apply_events(events)),
          'compiled_us':median_us(lambda:compiled.apply_events(events)),
          'codec_encode_us':median_us(lambda:encode_events(u,32)),
          'codec_decode_us':median_us(lambda:decode_events(events))})
    result['event_perf']=event_perf
    result['known_partner']={'width_real':64,'sketch_linear_rank':mat_rank,'samples':rows,
      'single_input_local_phase_apply_us':median_us(lambda:e_op.apply(q)),
      'single_input_compiled_phase_apply_us':median_us(lambda:compiled.apply(q)),
      'compiled_cache_bytes':compiled.additional_bytes,
      'single_input_grid_event_apply_us':median_us(lambda:e_op.apply_events(ev)),
      'single_input_sketch_dense_us':median_us(lambda:sketch.bind(real[0],partner,'dense')),
      'single_input_sketch_event_us':median_us(lambda:sketch.bind(real[0],partner,'event')),
      'phase_parameter_bytes':int(e_op.permutation.nbytes+e_op.phase.nbytes+e_op.gain.nbytes),
      'sketch_hash_bytes':sketch.nbytes,
      'phase_complex_multiplications':WIDTH,'sparse_grid_timing_shifts':ev.count,
      'sketch_event_products':sketch.receipt(real[0],partner).event_products}
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('phasor_evidence.json'))
    args=parser.parse_args()
    rows=[run(s)for s in args.seeds]
    args.output.write_text(json.dumps({'method':'detached synthetic observed transitions, NumPy CPU','seeds':rows},indent=2)+'\n')
    print(f"{len(rows)} seeds, {sum(len(s['conditions']) for s in rows)} trials; receipt {args.output}")

if __name__=='__main__':main()
