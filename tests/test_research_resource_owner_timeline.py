import torch,pytest
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from tools.probes.deep_research.owner_archive.resource_owner_checkpoint import capture,reconstruct
from tools.probes.deep_research.owner_archive.resource_owner_timeline import ResourceOwnerTimeline,ResourceOwnerTimelineReader
def test_bound_resource_history_requires_exact_partial_and_scope():
    s=GenesisSynapse(8,16,USSynapseCfg(density=.3),seed=2);scope="a"*64;h=ResourceOwnerTimeline(scope)
    h.append(capture(s,scope));s.externally_clocked=True;s.learning_enabled=False;s.advance_time(1.,s_pre=torch.ones(8),decay_weights=False,plasticity_enabled=False)
    z=capture(s,scope);h.append(z);m,b,d,p=h.seal()
    r=ResourceOwnerTimelineReader(m,b,p,scope,d);assert r.frame(1).full_sha256==z.full_sha256
    with pytest.raises(ValueError):ResourceOwnerTimelineReader(m,b,p,"b"*64,d)
    q=ResourceOwnerTimelineReader(m,b,tuple(reversed(p)),scope,d)
    with pytest.raises(ValueError):q.frame(0)
