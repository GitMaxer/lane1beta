"""Small algebra tests; native paired physical evaluation is separate."""
import torch,pytest
from ziwago.research.cam_drift_alignment import fit_drift_map,geometry_error,calibrate_alignment
from ziwago.organism.trainer_handoff import data_sha256

def test_dual_map_identity_and_cap():
    x=torch.randn(16,12,generator=torch.Generator().manual_seed(7))
    identity=fit_drift_map(x,x)
    assert torch.equal(identity.transform(x),x)
    y=x*3
    f=fit_drift_map(x,y,ridge=.001,max_rel=.2)
    z=f.transform(x)
    assert float(((z-x).norm(dim=1)/x.norm(dim=1)).max())<=.200001
    assert geometry_error(z,y)<geometry_error(x,y)

def test_target_free_bidirectional_gate():
    x=torch.randn(12,6,generator=torch.Generator().manual_seed(3))
    y=x*1.1
    def rows(values,anchor,g,offset):
        return [dict(key=str(offset+i),group=g,anchor_sha256=anchor,source_sha256="actual-test-fixture",physical_ticks=1,
            native_dot_exact=True,eventful=True,feature=z.tolist(),decoder_input_sha256=data_sha256(z)) for i,z in enumerate(values)]
    old={"fit":rows(x[:8],"old","fit",0),"dev":rows(x[8:],"old","dev",8)}
    new={"fit":rows(y[:8],"new","fit",0),"dev":rows(y[8:],"new","dev",8)}
    f,r,report=calibrate_alignment(old,new,old_anchor="old",new_anchor="new",source_sha256="actual-test-fixture")
    assert report["admitted"] and report["dev_aligned"]<report["dev_identity"]
    old["dev"][0]["decoder_input_sha256"]="bad"
    with pytest.raises(ValueError):calibrate_alignment(old,new,old_anchor="old",new_anchor="new",source_sha256="actual-test-fixture")

@pytest.mark.parametrize("kind",["nans","zero","shape","dtype"])
def test_bad_geometry(kind):
    x=torch.ones(8,8);y=x.clone()
    if kind=="nans":y[0,0]=float("nan")
    if kind=="zero":y[0].zero_()
    if kind=="shape":y=y[:-1]
    if kind=="dtype":y=y.double()
    with pytest.raises(ValueError):fit_drift_map(x,y)
