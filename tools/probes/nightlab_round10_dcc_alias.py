"""One actual readout, two same-count DCC partition receipts; diagnostic only."""
import json
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[2]),str(Path(__file__).resolve().parents[2]/'tests')]
import torch
from test_nightlab_10_dcc_admission import dcc_only
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree

def study():
    ro=dcc_only();d=torch.zeros(32);d[8]=1.;q=torch.ones(8)/8**.5
    ro._learn_readout_token(d,q,0,1.);before=ro._dcc.readiness.tolist()
    snapshot=export_runtime_tree(ro);h=data_sha256(snapshot);arms=[]
    for ts in (8,9):
        load_runtime_tree(ro,snapshot,_remove_missing_attributes=True)
        assert data_sha256(export_runtime_tree(ro))==h
        ro.acl_tile_size=ts;res=ro._learn_readout_token(d,q,0,1.)
        arms.append({'width':ts,'n_zones':ro._dcc.n_zones,'readiness':ro._dcc.readiness.tolist(),'eta':ro._dcc.eta.tolist(),'reported_eta':res['dcc_mean_plasticity']})
    load_runtime_tree(ro,snapshot,_remove_missing_attributes=True);assert data_sha256(export_runtime_tree(ro))==h
    assert arms[0]['n_zones']==arms[1]['n_zones']==4
    assert arms[0]['eta']==arms[1]['eta'] and arms[0]['readiness']!=arms[1]['readiness']
    return {'anchor_sha':h,'initial_readiness':before,'restored_sha':data_sha256(export_runtime_tree(ro)),'arms':arms}
if __name__=='__main__':print(json.dumps(study(),sort_keys=True,indent=2))
