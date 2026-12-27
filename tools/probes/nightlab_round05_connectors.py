"""Read-only native inter-column delivery audit, including explicit non-ring anatomy.

This is not a new wiring rule. It compares frozen configured connector edges
with physical use receipts and distinct previous-tick source events. Missing
configured edges are reported even when their source was silent; only nonzero
omitted linear contributions constitute an event-delivery witness.
"""
from __future__ import annotations

import argparse
import json
import torch


def capture_map(cortex):
    """CPU frozen snapshot, never call connector.forward on the live owner."""
    n, p = cortex.n_columns, cortex.neurons_per_column
    result = {}
    for key, edge in cortex.inter_column_32x32.items():
        if (not isinstance(key, tuple) or len(key) != 2
                or any(type(i) is not int or not 0 <= i < n for i in key)
                or key[0] == key[1]):
            raise ValueError('invalid physical connector identity')
        s = edge.block_size
        w, idx = edge.block_weights, edge.col_indices
        if (edge.n_pre != p or edge.n_post != p or type(s) is not int
                or s < 1 or p % s or idx.ndim != 2 or idx.shape[0] != p//s
                or idx.dtype != torch.long or not idx.shape[1]
                or w.shape != (*idx.shape, s, s) or not w.is_floating_point()
                or w.device.type != 'cpu' or idx.device.type != 'cpu'
                or not bool(torch.isfinite(w).all())
                or bool(((idx < 0) | (idx >= p//s)).any())):
            raise ValueError('invalid physical connector geometry')
        result[key] = (idx.detach().clone(), w.detach().clone())
    return result


def frozen_map_sha(mapping):
    from ziwago.organism.trainer_handoff import data_sha256
    return data_sha256(mapping)


def capture_frame(cortex, out):
    """Read one materialized physical output, no hooks or owner mutation."""
    if len(out.zone_event_frames) != 1:
        raise ValueError('require one physical frame, not pooled dwell')
    f = out.zone_event_frames[0]
    if (type(f.tick_id) is not int or f.tick_id != cortex.global_clock_tick
            or not isinstance(f.recurrent_telemetry, dict)
            or 'connector_edges_used' not in f.recurrent_telemetry):
        raise ValueError('missing current physical connector-use telemetry')
    active = tuple(f.active_zone_ids)
    n = cortex.n_columns
    if (not active or len(set(active)) != len(active)
            or any(type(z) is not int or not 0 <= z < n for z in active)
            or active != tuple(out.active_expert_ids)):
        raise ValueError('invalid active zone receipt')
    if f.spikes_by_zone.device.type != 'cpu':
        raise ValueError('CPU-only receipt')
    expected_shape = (n, 1, cortex.neurons_per_column)
    if f.spikes_by_zone.shape != expected_shape:
        raise ValueError('single-batch genuine spike raster required')
    if any((cortex.column_last_active_tick[z] == f.tick_id) != (z in active)
           or not torch.equal(cortex.columns[z]._last_s, f.spikes_by_zone[z])
           for z in range(n)):
        raise ValueError('physical output does not match zonal owner')
    edges = [tuple(edge) for edge in f.recurrent_telemetry['connector_edges_used']]
    if f.recurrent_telemetry.get('connector_edges_read') != len(edges):
        raise ValueError('inconsistent physical connector receipt count')
    return dict(tick=f.tick_id,active=active,spikes=f.spikes_by_zone.detach().clone(),
                used=edges, frozen_map_sha=frozen_map_sha(capture_map(cortex)),
                feedback={z:cortex.columns[z]._last_x_fb.detach().clone() for z in active},
                mesh=f.mesh_activity.detach().clone(),
                final_source=f.mesh_final_source.detach().clone())


def _check_frame(frame,n,p):
    ids=frame['active']
    spikes=frame['spikes']
    if (type(frame['tick']) is not int or frame['tick'] < 1
            or not ids or len(ids)!=len(set(ids))
            or any(type(z) is not int or not 0<=z<n for z in ids)
            or spikes.shape!=(n,1,p) or spikes.device.type!='cpu'
            or not bool(((spikes==0)|(spikes==1)).all())
            or any(bool(spikes[z].any()) for z in range(n) if z not in ids)):
        raise ValueError('invalid physical sender exposure')


def audit_pairs(frames,mapping,n,p):
    """Compare only contiguous real frames under proven frozen map identity."""
    from ziwago.organism.trainer_handoff import data_sha256
    if len(frames)<2:
        raise ValueError('need two adjacent physical frames, no inferred prior events')
    digest=frozen_map_sha(mapping)
    report=[]
    for f in frames:
        _check_frame(f,n,p)
        if f['frozen_map_sha']!=digest:
            raise ValueError('connector map changed or evidence is stale')
    for prev,cur in zip(frames,frames[1:]):
        if cur['tick']!=prev['tick']+1:
            raise ValueError('missing previous physical tick')
        used=cur['used']
        if (any(not isinstance(e,tuple) or len(e)!=2 or any(type(z) is not int for z in e)
                or e not in mapping or e[1] not in cur['active'] for e in used)
                or len(set(used))!=len(used)):
            raise ValueError('unknown, repeated or inactive physical destination receipt')
        expected=[e for e in sorted(mapping) if e[1] in cur['active']]
        missing=[]
        for edge in expected:
            if edge in used:
                continue
            src,dst=edge
            idx,w=mapping[edge]
            # Reference in FP64 for evidence of the missing linear path,
            # preserving repeated block contacts by summation, not overwrite.
            x=prev['spikes'][src].double().reshape(p//w.shape[-1],w.shape[-1])
            y=torch.einsum('rki,rkio->ro',x[idx],w.double()).reshape(p)
            missing.append(dict(edge=edge,source_active=src in prev['active'],
                                previous_spikes=int(prev['spikes'][src].sum()),
                                missing_reference_l2=float(y.norm()),
                                missing_reference_sha=data_sha256(y),
                                min=float(y.min()), max=float(y.max())))
        report.append(dict(tick=cur['tick'],previous_tick=prev['tick'],
                           active=cur['active'],expected=expected,observed=used,missing=missing,
                           source_frame_sha=data_sha256(prev['spikes']),
                           feedback_sha={z:data_sha256(v) for z,v in cur['feedback'].items()}))
    return dict(map_sha=digest,physical_pairs=report,
                nonzero_missing=sum(m['missing_reference_l2']>0 for row in report for m in row['missing']),
                limitations=['frozen explicit map only','reference missing path, not counterfactual full trajectory','no new topology policy'])


def _new_core(seed,zones,width,ordinary):
    from test_scco_integration import reduced
    c=reduced(seed=seed,zones=zones,width=width)
    c.learning_enabled=False;c.life.training_active=False
    cx=c.moe_cortex
    cx.collect_telemetry=True
    if not ordinary:
        for e in cx.inter_column_32x32.values():e.block_weights.zero_()
    cx.columns[0].pyr.v_s.fill_(30.);cx.columns[0].pyr.refr.zero_()
    return c


def _add_witness_edge(cx):
    from ziwago.cortex.moe_cortex import BlockSparse32x32Connector
    e=BlockSparse32x32Connector(32,32,seed=5);e.block_weights.fill_(.25)
    cx.inter_column_32x32[0,3]=e


def _run(c,capture,ordinary,*,include_receipts=False):
    from ziwago.cortex.moe_cortex import export_runtime_tree
    from ziwago.cortex.grouped_external_cortex import connector_matrix
    from ziwago.organism.trainer_handoff import data_sha256
    cx=c.moe_cortex
    zones,width=cx.n_columns,cx.neurons_per_column
    mapping=capture_map(cx) if capture else None
    matrix_norm=None
    if zones==4 and width==32 and (0,3) in cx.inter_column_32x32:
        matrix_norm=float(connector_matrix(cx,32)[96:128,:32].norm())
    rows=[];states=[];outputs=[]
    if ordinary:
        routes=[[i%zones,(i+1)%zones] for i in range(12)]
    else:
        routes=[[0,1],[2,3],[2,3]]
    for route in routes:
        out=c.life.tick(c,torch.ones(64),route_lock_ids=route)
        f=out.zone_event_frames[0]
        if capture:
            rows.append(capture_frame(cx,out))
        states.append(data_sha256(c.export_runtime_state()))
        outputs.append(dict(tick=f.tick_id,spikes=f.spikes_by_zone.sum((1,2)).tolist(),
                            spikes_sha=data_sha256(f.spikes_by_zone),
                            mesh_sha=data_sha256(f.mesh_activity),
                            final_source_sha=data_sha256(f.mesh_final_source),
                            columns_sha=data_sha256(export_runtime_tree(cx.columns)),
                            mesh_owner_sha=data_sha256(export_runtime_tree(cx.synaptic_mesh)),
                            active=tuple(f.active_zone_ids),
                            feedback={z:data_sha256(cx.columns[z]._last_x_fb) for z in f.active_zone_ids},
                            feedback_norm={z:float(cx.columns[z]._last_x_fb.norm()) for z in f.active_zone_ids}))
    result=dict(report=audit_pairs(rows,mapping,zones,width) if capture else None,
                states=states,outputs=outputs,grouped_reference_block_l2=matrix_norm)
    if include_receipts:result.update(receipts=rows,mapping=mapping)
    return result


def fixture(*,custom=False,capture=True,seed=314,zones=4,width=32,ordinary=False,
            include_receipts=False):
    c=_new_core(seed,zones,width,ordinary)
    if custom:
        if zones!=4 or width!=32 or ordinary:raise ValueError('controlled witness geometry')
        _add_witness_edge(c.moe_cortex)
    return _run(c,capture,ordinary,include_receipts=include_receipts)


def same_owner_pair():
    """Branch from one snapshot on one actual organism, no checkpoint reload."""
    from ziwago.organism.trainer_handoff import data_sha256
    c=_new_core(314,4,32,False)
    cx=c.moe_cortex
    # Materialize all lazy native paths before taking a strict equality anchor.
    # A cold legacy snapshot can retain newly created attributes after restore.
    for i in range(8):
        c.life.tick(c,torch.ones(64),route_lock_ids=[i%4,(i+1)%4])
    cx.columns[0].pyr.v_s.fill_(30.);cx.columns[0].pyr.refr.zero_()
    anchor=c.export_runtime_state()
    anchor_sha=data_sha256(anchor)
    control=_run(c,True,False)
    c.load_runtime_state(anchor)
    restored=data_sha256(c.export_runtime_state())
    if restored!=anchor_sha or c.moe_cortex is not cx:
        raise RuntimeError('same-owner anchor not restored exactly')
    _add_witness_edge(cx)
    witness=_run(c,True,False)
    return dict(witness=witness,control=control,anchor_sha=anchor_sha,
                restored_anchor_sha=restored,same_owner=True,
                exact_physical_outputs_equal=witness['outputs']==control['outputs'])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parity',action='store_true')
    args=parser.parse_args()
    result=same_owner_pair()
    result['cold_witness']=fixture(custom=True)
    result['cold_control']=fixture()
    result['cold_outputs_equal']=result['cold_witness']['outputs']==result['cold_control']['outputs']
    if args.parity:
        checks=[]
        for zones,width in [(2,32),(3,64),(4,32),(5,64),(8,32)]:
            for seed in [11,314]:
                observed=fixture(seed=seed,zones=zones,width=width,ordinary=True)
                plain=fixture(seed=seed,zones=zones,width=width,ordinary=True,capture=False)
                checks.append(dict(zones=zones,width=width,seed=seed,
                    exact_state=observed['states']==plain['states'],
                    exact_physical_outputs=observed['outputs']==plain['outputs'],
                    hashes=observed['states'],outputs=observed['outputs'],
                    missing=observed['report']['nonzero_missing']))
        result['ordinary_parity']=checks
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
