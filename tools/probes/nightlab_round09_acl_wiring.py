"""Actual ACL row ownership and gated-dense vs sparse bank scope (CPU).
Portable readout checkpoints, synthetic fixture, no live training/checkpoint.
"""
from __future__ import annotations

import argparse
import json
import torch
import test_v21_acl_wiring as fixtures
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree


def fixture(*,dcc=False,d_dend=32,tile=8):
    ro=fixtures.ACLWiringTests()._readout(d_dend)
    ro.acl_tile_size=tile;ro.dcc_enabled=dcc
    return ro


def raw(ro):return data_sha256(export_runtime_tree(ro))


def teach(ro,mode):
    q=fixtures.ACLWiringTests()._steps()[0][1];vec=[q,q.roll(1)]
    if mode=='sequence':
        return ro.imprint_response_sequence(q,vec,[101,102],f_mod=1.,stimulus_ids=[10,20],response_content_ids=[101,102])
    if mode=='batch':return ro.imprint_response_batch_vectorized([(q,vec,[101,102],1.,[10,20],[101,102])])
    if mode=='token':
        d=torch.zeros(ro.d_dend);d[16:18]=1.
        return ro._learn_readout_token(d,q,0,1.)
    raise AssertionError(mode)


def ordinary():
    ro=fixture(tile=16,dcc=True)
    out={'anchor_sha':raw(ro),'steps':[]}
    for mode in ('sequence','batch','token'):
        stats=teach(ro,mode)
        out['steps'].append({'mode':mode,'state_sha':raw(ro),
                            'portable_sha':data_sha256(ro.export_state_dict()),'stats':stats,
                            'acl_sha':data_sha256(ro._acl.export_state_dict()),
                            'dcc_sha':data_sha256(ro._dcc.export_state_dict())})
    portable=ro.export_state_dict(); clone=fixture(tile=16,dcc=True)
    clone.load_state_dict(portable)
    out['reloaded_raw_sha']=raw(clone)
    d=torch.zeros(32);d[16:18]=1.;rows=torch.nonzero(d).flatten()
    ga=ro._acl_row_gain(d,rows,.5);gb=clone._acl_row_gain(d,rows,.5)
    assert torch.equal(ga,gb)
    a,b=teach(ro,'token'),teach(clone,'token')
    assert a==b
    assert data_sha256(ro.export_state_dict())==data_sha256(clone.export_state_dict())
    out['continuation']={'gate':ga.tolist(),'source_raw_sha':raw(ro),'loaded_raw_sha':raw(clone),
                         'portable_sha':data_sha256(ro.export_state_dict()),'stats':a}
    return out


def checkpoint():
    ro=fixture(tile=8,dcc=False)
    for d,q,t in fixtures.ACLWiringTests()._steps()[:2]:ro._learn_readout_token(d,q,t,1.)
    portable=ro.export_state_dict(); clone=fixtures.ACLWiringTests()._readout()
    clone.load_state_dict(portable)
    d=torch.zeros(32); d[16:18]=1.; rows=torch.nonzero(d).flatten()
    result={'source_tile_size':ro.acl_tile_size,'loaded_wrapper_tile_size':clone.acl_tile_size,
            'saved_owner_tile_size':clone._acl.tile_size,'saved_owner_tiles':clone._acl.n_tiles,
            'source_portable_sha':data_sha256(portable),'loaded_portable_sha':data_sha256(clone.export_state_dict()),
            'source_raw_sha':raw(ro),'loaded_raw_sha':raw(clone),'pre_calcium':ro._acl.C.tolist()}
    ga=ro._acl_row_gain(d,rows,.5);gb=clone._acl_row_gain(d,rows,.5)
    result.update(rows=rows.tolist(),source_gate=ga.tolist(),loaded_gate=gb.tolist(),
                  same_gate=bool(torch.equal(ga,gb)),same_glia_state=data_sha256(ro._acl.export_state_dict())==data_sha256(clone._acl.export_state_dict()),
                  post_calcium=ro._acl.C.tolist())
    a,b=teach(ro,'token'),teach(clone,'token')
    result.update(next_stats_equal=a==b,next_portable_equal=data_sha256(ro.export_state_dict())==data_sha256(clone.export_state_dict()),
                  next_source_portable_sha=data_sha256(ro.export_state_dict()),next_loaded_portable_sha=data_sha256(clone.export_state_dict()))
    return result


def rejected():
    rows=[]
    for mode in ('sequence','batch','token'):
        ro=fixture();ro.acl_dt=0.;before=raw(ro);reason=None
        try:teach(ro,mode)
        except Exception as exc:reason=f'{type(exc).__name__}: {exc}'
        rows.append({'mode':mode,'reason':reason,'anchor_sha':before,'after_sha':raw(ro),
                     'ca3_poles':len(ro.w_ca3_attractors),'tokens':len(ro.col_to_tok),
                     'acl_created':ro._acl is not None,'fisher_created':ro._fisher_anchor is not None,
                     'mca_created':ro._mca is not None})
    return rows


def zero_gate_bank():
    # Controlled calibration, not proposed biological or inference policy.
    # Disable separate regulators to isolate the declared ACL row-gain point.
    ro=fixture();ro.fisher_anchor_enabled=False;ro.mca_enabled=False;teach(ro,'token')
    ro._acl.beta_g=-1000.;ro._acl.rho=0.;ro._acl.diffusion=0.
    q=torch.nn.functional.normalize(torch.arange(1,9,dtype=torch.float32),dim=0)
    d=torch.zeros(32);d[16:18]=.8
    rows=torch.nonzero(d).flatten();w=ro.w_dend_out.clone();core=ro.w_core_dend_out.clone();bank=data_sha256(export_runtime_tree(ro.bank_router));before=raw(ro)
    stats=ro._learn_readout_token(d,q,3,1.)
    result={'scope':'synthetic exact-zero ACL gate, only dense row update promised; no proposed bank policy',
            'anchor_sha':before,'after_sha':raw(ro),'drive_rows':rows.tolist(),
            'dense_delta_l2':float((ro.w_dend_out-w).norm()),'protected_delta_l2':float((ro.w_core_dend_out-core).norm()),
            'bank_before_sha':bank,'bank_after_sha':data_sha256(export_runtime_tree(ro.bank_router)),
            'stats':{k:v for k,v in stats.items() if k.startswith(('bank_','acl_'))}}
    assert result['stats']['acl_mean_gate']==0 and result['dense_delta_l2']==0 and result['stats']['bank_token_updates']==1
    assert result['bank_before_sha']!=result['bank_after_sha']
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--ordinary-only',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1)
    result={'ordinary':ordinary()}
    if not args.ordinary_only:result.update(checkpoint=checkpoint(),rejected=rejected(),zero_gate_bank=zero_gate_bank())
    print(json.dumps(result,sort_keys=True,allow_nan=False))

if __name__=='__main__':main()
