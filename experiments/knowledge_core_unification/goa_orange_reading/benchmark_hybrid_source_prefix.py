"""R28 independent CAL selection then locked held hybrid source prefix."""
from __future__ import annotations
import argparse,hashlib,json,time,statistics
from pathlib import Path
import numpy as np
from ..goa_orange.cross_space import _SIMPLEX
from ..goa_orange_integration.benchmark_wisdm_phase_residual import filehash,weight,standard,endpoint_hash
from ..goa_orange_integration.benchmark_contrastive_wisdm import select_model
from ..goa_orange_integration.benchmark_progressive_wisdm_cells import simplex_encode
from ..goa_orange_geometry.progressive_model_precision import encode
from .joint_source_model import TriangleProducer,run_joint_source_model,replay_hybrid_cells,replay_model_wire,D,FACES

POLICY_SHA='18862f94a164c41ed1100a0277a25b446e6a1c24f861954281d2beacfef7a990'
MANIFEST_SHA='a184abc106a3a8f50dd06ca661da65276f09f2a0d55b3a9084b0bf0f2261ffdd'
CONTROLS=('bulk16','fixed16','fixed8','joint')
CANDIDATES=tuple(f'hybrid_joint_d{d}_r{w}'for w in (8,16)for d in (1,2,3))+tuple(f'hybrid_fixed16_d{d}_r16'for d in (1,2,3))
def load_policy():
    p=Path(__file__).with_name('R28_HYBRID_SOURCE_PREFIX_PROTOCOL.json')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=POLICY_SHA:raise ValueError('R28 policy changed')
    return json.loads(p.read_bytes())

def fit_phase(root,meta,phase,expected_model=None):
    if phase not in ('cal','held'):raise ValueError('explicit independent phase')
    groups=[set(v)for v in meta['groups'].values()];assert all(not groups[i]&groups[j]for i in range(len(groups))for j in range(i))
    path=root/meta['source_file'];assert filehash(path)==meta['source_sha']
    allowed=('fit','sel',phase)
    # CAL phase does not load HELD source vectors or any HELD target file.
    with np.load(path,allow_pickle=False)as f:S={k:f[k]for k in f.files if k.split('_')[0]in allowed}
    for k in allowed:
        assert set(S[k+'_g'])<=set(meta['groups'][k])
        assert all(pin==endpoint_hash(u,a,meta['source'],x)for pin,u,a,x in zip(S[k+'_pins'],S[k+'_g'],S[k+'_a'],S[k+'_x'],strict=True))
    def target(k):
        if k not in allowed:raise ValueError('target outside current independent phase')
        p=root/meta[k+'_target'];assert filehash(p)==meta[k+'_sha']
        with np.load(p,allow_pickle=False)as f:
            assert np.array_equal(f['ids'],S[k+'_ids']);y=f['y'];assert all(pin==endpoint_hash(u,a,meta['target'],v)for pin,u,a,v in zip(f['pins'],S[k+'_g'],S[k+'_a'],y,strict=True));return y
    g,sg=S['fit_g'],S['sel_g'];w=weight(g);rm,rs=standard(S['fit_x'],w);Ty=target('fit');tm,ts=standard(Ty,w)
    Xp={k:simplex_encode((S[k+'_x']-rm)/rs)for k in allowed}
    Yp={'fit':simplex_encode((Ty-tm)/ts),'sel':simplex_encode((target('sel')-tm)/ts)}
    X0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Xp.items()};Y0={k:(p@_SIMPLEX).reshape(len(p),D)for k,p in Yp.items()}
    xm,xs=standard(X0['fit'],w);ym,ys=standard(Y0['fit'],w)
    X={k:(v-xm)/xs for k,v in X0.items()};Y={k:(v-ym)/ys for k,v in Y0.items()}
    m,fn,sel,fit_ms=select_model(X['fit'],Y['fit'],g,X['sel'],Y['sel'],sg,'cross_full',meta['source'],meta['target'])
    t=np.asarray(m.coefficients);digest=hashlib.sha256(np.concatenate((t,rm,rs,tm,ts,xm,xs,ym,ys)).astype('<f8').tobytes()).hexdigest()
    if expected_model is not None and digest!=expected_model:raise ValueError('HELD model differs from frozen CAL FIT/SEL model')
    # Only now load the requested phase target, after model selection.
    Yp[phase]=simplex_encode((target(phase)-tm)/ts);Y[phase]=((Yp[phase]@_SIMPLEX).reshape(len(Yp[phase]),D)-ym)/ys
    planes=encode(t,'column')
    return S,X,Y,Yp,ym,ys,m,planes,t,fit_ms,sel,digest

def policy_args(name):
    if name in CONTROLS:return dict(policy=name,coarse_depth=0,round_width=8)
    if name not in CANDIDATES:raise ValueError('unknown prelocked hybrid candidate')
    _,p,d,w=name.split('_')
    return dict(policy=p,coarse_depth=int(d[1:]),round_width=int(w[1:]))

def audit(r,truth,planes,t,available,policy,n):
    L=np.asarray(r.lower);H=np.asarray(r.upper);gap=np.asarray(r.shared_gap_lower);delta=truth[:,None]-truth[None,:]
    if not(np.all(L<=truth)and np.all(truth<=H)and np.all(gap<=delta)):raise AssertionError('hybrid lower bound violation')
    true=int(np.argmin(truth));assert true in r.possible
    if r.winner is not None:assert r.winner==true and available.all()
    if r.independent_winner is not None:assert r.independent_winner==true and available.all()
    if not available.all():assert r.winner is None and all(i in r.possible for i in np.flatnonzero(~available))
    theta,rad=planes.decode(np.asarray(r.tiers));err=np.abs(t-theta);col=np.max(err[:-D].reshape(D,D),axis=0);p=np.max(err[-D:]);gcoef=max(1.,np.max(abs(theta)),planes.max_ref)*2**-40
    assert np.all(np.r_[col,p]<=rad+gcoef)
    d,c,nr=replay_hybrid_cells(r.initial_cell_packets,r.cell_round_wire,n)
    assert tuple(tuple(map(int,v))for v in d)==r.depths and tuple(tuple(map(int,v))for v in c)==r.codes and nr==r.cell_rounds
    tiers=replay_model_wire(r.model_wire,16 if policy in ('bulk16','fixed16')else 8);assert tuple(map(int,tiers))==r.tiers
    valid=np.isfinite(gap);margin=float(np.min(delta[valid]-gap[valid],initial=np.inf))
    return dict(bound_checks=2*n+int(valid.sum()),minimum_gap_margin=margin if np.isfinite(margin)else None,exact_numeric_winner=true,actual_model_radius_checks=D+1)

def run_panel(root,meta,phase,selected=None,expected_model=None):
    S,X,Y,Yp,ym,ys,m,planes,t,fit_ms,sel,digest=fit_phase(root,meta,phase,expected_model);records=[];unavailable=[]
    qcount=2 if phase=='cal'else 3;known=np.isin(S[phase+'_a'],meta['known']);actors=S[phase+'_g'];first_control=True
    for actor in sorted(set(actors[known]))[:2]:
        ids=np.flatnonzero((actors==actor)&known)
        for qi in ids[:qcount]:
            q=X[phase][qi];raw=Yp[phase][ids];pair=int(np.flatnonzero(ids==qi)[0]);n=len(ids)
            if n<2:continue
            direct_times=[];truth=None
            for _ in range(5):
                st=time.process_time_ns();target=((raw@_SIMPLEX).reshape(n,D)-ym)/ys;truth=m.score(q[None,:],target,source_view=meta['source'],target_view=meta['target'])[0];direct_times.append((time.process_time_ns()-st)/1e6)
            assert np.array_equal(target,Y[phase][ids])
            for variant in (('full',)if phase=='cal'else('full','facet_missing')):
                points=raw.copy()
                if variant=='facet_missing':
                    facets=(np.arange(n)+int(qi)+int(meta['seed']))%FACES;points[np.arange(n),facets]=np.nan
                avail=np.ones(n,bool)
                for cap in (4,8):
                    arms=CONTROLS+CANDIDATES if phase=='cal'else CONTROLS+(selected[str(cap)],)
                    for name in arms:
                        args=policy_args(name);prod=TriangleProducer(points,avail)
                        r=run_joint_source_model(q,ym,ys,planes,prod,source_view=meta['source'],target_view=meta['target'],budget_bits=n*FACES*2*cap,bulk_depth=cap,**args)
                        a=audit(r,truth,planes,t,avail,args['policy'],n)
                        records.append(dict(phase=phase,actor=int(actor),query_index=int(qi),candidates=n,observed_pair=pair,variant=variant,cap=cap,arm=name,
                           certified=r.winner is not None,independent_certified=r.independent_winner is not None,possible=len(r.possible),
                           numeric_correct_pair=r.winner==pair if r.winner is not None else False,reference_correct_pair=a['exact_numeric_winner']==pair,coarse_depth=args['coarse_depth'],round_width=args['round_width'],
                           logical_cell_bits=r.cell_bits,initial_cell_bits=r.initial_cell_bits,initial_packet_bytes=r.initial_cell_wire_bytes,source_round_bytes=len(r.cell_round_wire),final_cell_archive_bytes=r.cell_final_wire_bytes,
                           model_command_bytes=len(r.model_wire),unique_model_read_bytes=r.unique_model_read_bytes,repeated_model_decode_bytes=r.repeated_model_decode_bytes,resident_model_bytes=r.resident_model_bytes,
                           direct_FP64_model_bytes=t.nbytes,direct_normalized_target_bytes=n*D*8,direct_raw_probability_bytes=n*FACES*3*8,
                           transport_bytes=r.transport_bytes,transport_plus_final_archive_bytes=r.transport_plus_final_archive_bytes,direct_numeric_score_ms=statistics.median(direct_times),
                           online_cpu_ms=r.online_cpu_ms,total_cpu_ms=r.total_cpu_ms,model_decode_cpu_ms=r.model_decode_cpu_ms,model_command_cpu_ms=r.model_command_cpu_ms,
                           initial_encode_cpu_ms=r.initial_cell_encode_cpu_ms,initial_decode_cpu_ms=r.initial_cell_decode_cpu_ms,round_encode_cpu_ms=r.cell_round_encode_cpu_ms,round_decode_cpu_ms=r.cell_round_decode_cpu_ms,
                           bounds_cpu_ms=r.bounds_cpu_ms,decision_cpu_ms=r.decision_cpu_ms,center_evaluations=r.center_evaluations,pair_evaluations=r.pair_evaluations,cell_rounds=r.cell_rounds,model_rounds=r.model_rounds,tiers=r.tiers,**a))
            if phase=='held'and first_control:
                avail=np.ones(n,bool);avail[-1]=False;args=policy_args(selected['4'])
                r=run_joint_source_model(q,ym,ys,planes,TriangleProducer(raw,avail),source_view=meta['source'],target_view=meta['target'],budget_bits=n*FACES*2*4,**args)
                a=audit(r,truth,planes,t,avail,args['policy'],n);assert r.status=='unavailable_candidate'and r.winner is None
                unavailable.append(dict(actor=int(actor),query_index=int(qi),candidates=n,unavailable_index=n-1,winner=r.winner,possible=len(r.possible),**a));first_control=False
    return dict(seed=meta['seed'],source=meta['source'],target=meta['target'],fit_ms=fit_ms,model_bytes=m.model_bytes,converged=m.converged,selection_mrr=sel,
        packed_model_bytes=planes.bytes,model_digest=digest,records=records,whole_unavailable_controls=unavailable)

def select_cal(result,raw_sha):
    rows=[r for p in result['panels']for r in p['records']]
    choices={};scores={}
    for cap in (4,8):
        cr={}
        for arm in CONTROLS+CANDIDATES:
            q=[r for r in rows if r['cap']==cap and r['arm']==arm]
            cr[arm]=dict(n=len(q),cert=sum(r['certified']for r in q),mean_transport=statistics.mean(r['transport_bytes']for r in q),median_cpu=statistics.median(r['online_cpu_ms']for r in q))
        best=min(CANDIDATES,key=lambda arm:(-cr[arm]['cert'],cr[arm]['mean_transport'],cr[arm]['median_cpu'],arm))
        choices[str(cap)]=best;scores[str(cap)]=cr
    return dict(policy_sha=POLICY_SHA,cal_raw_sha=raw_sha,selected=choices,scores=scores,
        model_digests={f"{p['seed']}:{p['source']}":p['model_digest']for p in result['panels']},criterion='maximum CAL strict certificate count, minimum mean transport, median online CPU, lexical')

def main():
    a=argparse.ArgumentParser();a.add_argument('--shards',type=Path,required=True);a.add_argument('--phase',choices=('cal','held'),required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--selection',type=Path,required=True)
    a.add_argument('--cal-raw',type=Path);a.add_argument('--selection-sha');p=a.parse_args()
    policy=load_policy();manifest=p.shards/'manifest.json'
    if filehash(manifest)!=MANIFEST_SHA:raise ValueError('changed WISDM source manifest')
    src=json.loads(manifest.read_text());selected=None;digests={}
    if p.phase=='held':
        if not p.selection_sha or not p.cal_raw or filehash(p.selection)!=p.selection_sha:raise ValueError('HELD requires exact frozen CAL selection hash')
        lock=json.loads(p.selection.read_text())
        if lock['policy_sha']!=POLICY_SHA or lock['cal_raw_sha']!=filehash(p.cal_raw):raise ValueError('CAL result differs from frozen selection')
        selected=lock['selected'];digests=lock['model_digests']
    result=dict(policy_sha=POLICY_SHA,policy=policy,manifest_sha=MANIFEST_SHA,phase=p.phase,selected=selected,panels=[])
    for meta in src['cases']:
        expected=digests.get(f"{meta['seed']}:{meta['source']}")if p.phase=='held'else None
        if p.phase=='held'and not expected:raise ValueError('missing frozen CAL model digest')
        r=run_panel(p.shards,meta,p.phase,selected,expected);result['panels'].append(r)
        p.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('R28',p.phase,'complete',meta['seed'],meta['source'],len(r['records']),flush=True)
    if p.phase=='cal':
        lock=select_cal(result,filehash(p.out));p.selection.write_text(json.dumps(lock,indent=2,allow_nan=False)+'\n');print('R28 CAL lock',lock['selected'],filehash(p.selection),flush=True)
if __name__=='__main__':main()
