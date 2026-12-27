"""Fixed-physical-carrier VSA pooling counterexample on disposable native 3×128 CPU.

Synthetic valid sparse role codes, actual role operator and real physical frames.
No external learned model, trainer edits, checkpoints, or inference interventions.
Use PYTHONPATH=$PWD:$PWD/tests. This is observation of an optional adapter, not
proof that the live organism possesses the supplied role annotation.
"""
from __future__ import annotations

import argparse
import json
import torch

from tools.probes.nightlab_round05_native_response import fixture, controlled_inputs
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.role_vsa import role_trace, token_code_to_projector_column
from ziwago.cognition.language.speech_trace import grounded_zone_trace
from ziwago.cognition.language.trace_capture import capture_native_observations


def codes():
    a=torch.zeros(8,256)
    for i in range(8):a[i,5*i:5*i+5]=1.
    b=a.roll(1,dims=0)
    return {'AGENT':a,'RECIPIENT':b,'ACTION':a.roll(64,dims=1),'OBJECT':a.roll(128,dims=1)}


def frame_sha(frames):
    return data_sha256([(f.tick_id,f.active_zone_ids, f.zone_weights,
                         f.spikes_by_zone,f.mesh_final_source,f.mesh_activity,
                         f.zone_afferents) for f in frames])


def pooling_weights(ticks,bins):
    weight=torch.zeros(ticks,dtype=torch.float64)
    for j in range(bins):
        lo=j*ticks//bins; hi=((j+1)*ticks+bins-1)//bins
        weight[lo:hi]+=1/(hi-lo)
    return weight.tolist()


def trial(core,anchor,trace):
    exact=data_sha256(anchor)
    core.load_runtime_state(anchor,remove_missing_attributes=True)
    if data_sha256(core.export_runtime_state())!=exact:raise RuntimeError('restore failed')
    loop=core.spiking_language_loop; history=[]
    try:
        for p,x in enumerate(controlled_inputs(2)):
            out=core.life.present(core,x,plastic_override=False,
                hippocampal_learning_override=False,route_lock_ids=[0,1]);out.language_onset=p==0
            # Only the external onset trace is supplied. No x_ff or weights
            # change, no trace supplied to continuation in this experiment.
            loop._active_role_aligned_trace=trace if p==0 else None
            try:
                with capture_native_observations(loop,verify_destination_support=True) as cap:
                    logits=loop.predict(out,loop.token_ids).detach().clone()
                obs=cap.observations[0]
            finally:loop._active_role_aligned_trace=None
            frames=out.zone_event_frames
            field=grounded_zone_trace(frames,n_zones=3,width=64,bins=loop.temporal_bins)
            if not torch.equal(loop.decoder_input(loop.last_features)@loop.w_projector,logits):raise RuntimeError('score mismatch')
            history.append({'position':p,'ticks':list(obs.tick_ids),'eventful':bool(obs.eventful),
                            'frame_sha':frame_sha(frames),'field_sha':data_sha256(field),
                            'pre_role':obs.pre_role,'features':obs.post_role,'bins':obs.mesh_bins,
                            'scores':logits,'runtime_sha':data_sha256(core.export_runtime_state()),
                            'shared_ff_max_delta':max(float((f.zone_afferents[0]-f.zone_afferents[1]).abs().max()) for f in frames),
                            'pooling_weights':pooling_weights(len(frames),loop.temporal_bins),
                            'winner_counts':[[int((f.mesh_final_source==z).sum()) for z in range(3)] for f in frames]})
    finally:
        core.load_runtime_state(anchor,remove_missing_attributes=True)
        if data_sha256(core.export_runtime_state())!=exact:raise RuntimeError('trial changed anchor')
    return history


def compare(a,b):
    return [{'physical_same':x['frame_sha']==y['frame_sha'],
             'ground_trace_same':x['field_sha']==y['field_sha'],
             'pre_role_l2':float((x['pre_role']-y['pre_role']).norm()),
             'blocks_l2':[float((x['features'][lo:hi]-y['features'][lo:hi]).norm()) for lo,hi in ((0,64),(64,128),(128,384),(384,512),(512,516))],
             'score_l2':float((x['scores']-y['scores']).norm()),
             'score_equal':bool(torch.equal(x['scores'],y['scores'])),
             'feature_equal':bool(torch.equal(x['features'],y['features'])),
             'state_equal':x['runtime_sha']==y['runtime_sha']} for x,y in zip(a,b)]


def summarize(history):
    return [{**{k:v for k,v in row.items() if not torch.is_tensor(v)},
             'feature_sha':data_sha256(row['features']),'mesh_bins_sha':data_sha256(row['bins']),
             'score_sha':data_sha256(row['scores']),'top1':int(row['scores'].argmax()),
             'mesh_supported_bins':int((row['bins'].abs().mean(0)>0).sum())} for row in history]


def run(seed,cap,ff,dwell):
    core=fixture(seed,capacitance=cap,ff_strength=ff,dwell=dwell)
    anchor=core.export_runtime_state(); exact=data_sha256(anchor)
    scene=codes(); a=role_trace(scene,'AGENT').reshape(8,256); b=role_trace(scene,'RECIPIENT').reshape(8,256)
    # Record actual role cleanup; compare direct nullspace witness separately
    # if this synthetic bundle failed to recover its intended fillers.
    trace_ok=bool(torch.equal(a,scene['AGENT']) and torch.equal(b,scene['RECIPIENT']))
    if not trace_ok:a,b=scene['AGENT'],scene['RECIPIENT']
    assert not torch.equal(a,b) and torch.equal(a.sum(0),b.sum(0))
    assert torch.equal(token_code_to_projector_column(a,516),token_code_to_projector_column(b,516))
    shifted=a.roll(1,dims=1)
    obs={name:trial(core,anchor,trace) for name,trace in [('none',None),('a',a),('b',b),('shifted',shifted)]}
    result={'seed':seed,'c_m':cap,'ff_strength':ff,'dwell':dwell,'anchor_sha':exact,
            'restored_sha':data_sha256(core.export_runtime_state()),
            'synthetic_roles_cleanup_exact':trace_ok,'role_hamming':int((a!=b).sum()),
            'role_pooled_delta':float((a.sum(0)-b.sum(0)).norm()),'projector_column_equal':True,
            'arms':{name:summarize(rows) for name,rows in obs.items()},
            'a_vs_b':compare(obs['a'],obs['b']),'a_vs_shifted':compare(obs['a'],obs['shifted']),
            'a_vs_none':compare(obs['a'],obs['none']),
            'physical_ticks_measured':sum(len(row['ticks']) for arm in obs.values() for row in arm),
            'scope':'same-anchor controlled exogenous role adapter on real native carrier, no G3/language-quality claim'}
    for pos,pair in enumerate(result['a_vs_b']):
        if not (pair['physical_same'] and pair['feature_equal'] and pair['score_equal'] and pair['state_equal']):
            raise AssertionError(f'pooled collision not exact at position {pos}')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--quick',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1)
    reports=[run(19,2.,.05,6)]
    if not args.quick:reports.extend([run(73,1.,.05,6),run(19,.1,2.,3)])
    print(json.dumps(reports,sort_keys=True,allow_nan=False))

if __name__=='__main__':main()
