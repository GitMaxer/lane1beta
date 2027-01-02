"""R27 pinned actual WISDM detached joint source/model precision benchmark."""
from __future__ import annotations
import argparse,hashlib,json,time,statistics
from pathlib import Path
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from ..goa_orange_integration.benchmark_wisdm_phase_residual import filehash,weight,standard,endpoint_hash
from ..goa_orange_integration.benchmark_contrastive_wisdm import select_model
from ..goa_orange_integration.benchmark_progressive_wisdm_cells import simplex_encode
from ..goa_orange_integration.round_progressive_directed import replay_rounds
from ..goa_orange_geometry.progressive_model_precision import encode
from .joint_source_model import TriangleProducer,run_joint_source_model,replay_model_wire,D,FACES

POLICY_SHA='ddf7931e9091c103e5c1c4eb57080078419f61b7592808f42989b5bea4876b05'
MANIFEST_SHA='a184abc106a3a8f50dd06ca661da65276f09f2a0d55b3a9084b0bf0f2261ffdd'
ARMS=('bulk16','fixed16','fixed8','joint')
def load_policy():
    p=Path(__file__).with_name('R27_JOINT_SOURCE_MODEL_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=POLICY_SHA:raise ValueError('R27 policy changed')
    return json.loads(p.read_bytes())

def fit_panel(root,meta):
    path=root/meta['source_file'];assert filehash(path)==meta['source_sha']
    with np.load(path,allow_pickle=False)as f:S={k:f[k]for k in f.files}
    for k in ('fit','sel','cal','held'):
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x'],strict=True))
    sets=[set(S[k+'_g'])for k in ('fit','sel','cal','held')];assert all(not sets[i]&sets[j]for i in range(4)for j in range(i))
    def target(k):
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    g,sg=S['fit_g'],S['sel_g'];w=weight(g);rm,rs=standard(S['fit_x'],w);Ty=target('fit');tm,ts=standard(Ty,w)
    Xp={k:simplex_encode((S[k+'_x']-rm)/rs)for k in ('fit','sel','cal','held')}
    Yp={'fit':simplex_encode((Ty-tm)/ts),'sel':simplex_encode((target('sel')-tm)/ts)}
    X0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Xp.items()};Y0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Yp.items()}
    xm,xs=standard(X0['fit'],w);ym,ys=standard(Y0['fit'],w)
    X={k:(v-xm)/xs for k,v in X0.items()};Y={k:(v-ym)/ys for k,v in Y0.items()}
    m,fn,sel,fit_ms=select_model(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,'cross_full',meta['source'],meta['target'])
    # No CAL/HELD target points used by model fitting/selection.
    for k in ('cal','held'):
        Yp[k]=simplex_encode((target(k)-tm)/ts);Y[k]=((Yp[k]@_SIMPLEX).reshape(len(Yp[k]),D)-ym)/ys
    t=np.asarray(m.coefficients);planes=encode(t,'column')
    return S,X,Y,Yp,ym,ys,m,planes,t,fit_ms,sel

def assert_audit(r,truth,planes,t,available,policy,n):
    L=np.asarray(r.lower);H=np.asarray(r.upper);gap=np.asarray(r.shared_gap_lower);delta=truth[:,None]-truth[None,:]
    if not(np.all(L<=truth)and np.all(truth<=H)and np.all(gap<=delta)):raise AssertionError('joint lower bound violation')
    true=int(np.argmin(truth))
    assert true in r.possible
    if r.winner is not None:assert r.winner==true and available.all()
    if r.independent_winner is not None:assert r.independent_winner==true and available.all()
    if not available.all():assert r.winner is None and all(i in r.possible for i in np.flatnonzero(~available))
    theta,rad=planes.decode(np.asarray(r.tiers));err=np.abs(t-theta);col=np.max(err[:-D].reshape(D,D),axis=0);p=np.max(err[-D:]);gcoef=max(1.,np.max(abs(theta)),planes.max_ref)*2**-40
    assert np.all(np.r_[col,p]<=rad+gcoef)
    if policy!='bulk16':
        d,c,nr=replay_rounds(r.cell_round_wire,n,FACES);assert tuple(tuple(map(int,v))for v in d)==r.depths and tuple(tuple(map(int,v))for v in c)==r.codes and nr==r.cell_rounds
        tiers=replay_model_wire(r.model_wire,16 if policy=='fixed16'else 8);assert tuple(map(int,tiers))==r.tiers
    valid=np.isfinite(gap);margin=float(np.min(delta[valid]-gap[valid],initial=np.inf))
    return dict(bound_checks=2*n+int(valid.sum()),minimum_gap_margin=margin if np.isfinite(margin)else None,
                exact_numeric_winner=true,actual_model_radius_checks=D+1)

def run_panel(root,meta):
    S,X,Y,Yp,ym,ys,m,planes,t,fit_ms,sel=fit_panel(root,meta);records=[];unavailable=[]
    for phase,qcount in (('cal',2),('held',3)):
        known=np.isin(S[phase+'_a'],meta['known']);actors=S[phase+'_g'];first_control=True
        for actor in sorted(set(actors[known]))[:2]:
            ids=np.flatnonzero((actors==actor)&known)
            for qi in ids[:qcount]:
                q=X[phase][qi];raw=Yp[phase][ids];pair=int(np.flatnonzero(ids==qi)[0]);n=len(ids)
                if n<2:continue
                direct_times=[];truth=None
                for _ in range(5):
                    st=time.process_time_ns();target=((raw@_SIMPLEX).reshape(n,D)-ym)/ys;truth=m.score(q[None,:],target,source_view=meta['source'],target_view=meta['target'])[0];direct_times.append((time.process_time_ns()-st)/1e6)
                assert np.array_equal(target,Y[phase][ids])
                for mode in ('full','facet_missing'):
                    points=raw.copy()
                    if mode=='facet_missing':
                        # Predetermined mask from inventory indices only, no source values.
                        facets=(np.arange(n)+int(qi)+int(meta['seed']))%FACES;points[np.arange(n),facets]=np.nan
                    avail=np.ones(n,bool)
                    for cap in (4,8):
                        for policy in ARMS:
                            prod=TriangleProducer(points,avail);r=run_joint_source_model(q,ym,ys,planes,prod,source_view=meta['source'],target_view=meta['target'],
                                budget_bits=n*FACES*2*cap,policy=policy,bulk_depth=cap)
                            audit=assert_audit(r,truth,planes,t,avail,policy,n)
                            records.append(dict(phase=phase,actor=int(actor),query_index=int(qi),candidates=n,observed_pair=pair,variant=mode,cap=cap,policy=policy,
                              certified=r.winner is not None,independent_certified=r.independent_winner is not None,possible=len(r.possible),
                              numeric_correct_pair=r.winner==pair if r.winner is not None else False,reference_correct_pair=audit['exact_numeric_winner']==pair,
                              logical_cell_bits=r.cell_bits,cell_command_bytes=len(r.cell_round_wire),cell_final_wire_bytes=r.cell_final_wire_bytes,
                              model_command_bytes=len(r.model_wire),unique_model_read_bytes=r.unique_model_read_bytes,repeated_model_decode_bytes=r.repeated_model_decode_bytes,
                              resident_model_bytes=r.resident_model_bytes,direct_FP64_model_bytes=t.nbytes,direct_normalized_target_bytes=n*D*8,
                              direct_raw_probability_bytes=n*FACES*3*8,total_wire_proxy=r.unique_model_read_bytes+len(r.model_wire)+len(r.cell_round_wire)+r.cell_final_wire_bytes,
                              direct_numeric_score_ms=statistics.median(direct_times),total_cpu_ms=r.total_cpu_ms,model_decode_cpu_ms=r.model_decode_cpu_ms,
                              bounds_cpu_ms=r.bounds_cpu_ms,producer_cpu_ms=r.producer_cpu_ms,decision_cpu_ms=r.decision_cpu_ms,
                              center_evaluations=r.center_evaluations,pair_evaluations=r.pair_evaluations,cell_rounds=r.cell_rounds,model_rounds=r.model_rounds,tiers=r.tiers,
                              **audit))
                if first_control:
                    avail=np.ones(n,bool);avail[-1]=False
                    r=run_joint_source_model(q,ym,ys,planes,TriangleProducer(raw,avail),source_view=meta['source'],target_view=meta['target'],budget_bits=n*FACES*2*4,policy='joint')
                    audit=assert_audit(r,truth,planes,t,avail,'joint',n);assert r.status=='unavailable_candidate'and r.winner is None
                    unavailable.append(dict(phase=phase,actor=int(actor),query_index=int(qi),candidates=n,unavailable_index=n-1,winner=r.winner,possible=len(r.possible),**audit));first_control=False
    return dict(seed=meta['seed'],source=meta['source'],target=meta['target'],fit_ms=fit_ms,model_bytes=m.model_bytes,converged=m.converged,selection_mrr=sel,
        packed_model_bytes=planes.bytes,records=records,whole_unavailable_controls=unavailable)

def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--out',type=Path,required=True);p=a.parse_args()
    policy=load_policy();manifest=p.shards/'manifest.json'
    if filehash(manifest)!=MANIFEST_SHA:raise ValueError('changed WISDM source manifest')
    src=json.loads(manifest.read_text());result=dict(policy_sha=POLICY_SHA,policy=policy,manifest_sha=MANIFEST_SHA,source_manifest=src,panels=[])
    for meta in src['cases']:
        r=run_panel(p.shards,meta);result['panels'].append(r)
        p.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('R27 complete',meta['seed'],meta['source'],len(r['records']),flush=True)
if __name__=='__main__':main()
