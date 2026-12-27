"""Detached paired input reliability, no native activation or speech claim."""
from contextlib import nullcontext
import copy
import pytest
import torch

from tools.probes.deep_research.sensory_reliability import (
    fit_site_reliability,sensory_view,validate_profile,ordered_reliability_input)
from ziwago.organism.trainer_handoff import data_sha256


class Toy:
    def __init__(self):
        self.vectors=torch.eye(64)
    def encode_text(self,text):return [int(x) for x in text.split()]
    def decode_tokens(self,ids):return ' '.join(map(str,ids))
    def evaluation_context(self):return nullcontext()
    def get_vec64(self,i):return self.vectors[i]


@pytest.mark.parametrize('site',[0,1,2])
def test_learned_site_reliability_is_detached_and_coordinate_bound(site):
    core=Toy()
    def prompt(pair,nuisance):
        seq=list(pair)
        seq.insert(site,nuisance)
        return ' '.join(map(str,seq))
    pairs=[(prompt((1,2),8),prompt((1,2),9)),(prompt((3,4),8),prompt((3,4),9))]
    p,sha=fit_site_reliability(core,pairs)
    assert p['mask'].tolist()==[i!=site for i in range(3)]
    core.research_sensory_profile=p
    core.research_sensory_profile_sha256=sha
    a=sensory_view(core,prompt((5,6),10),'sensory_reliability')
    b=sensory_view(core,prompt((5,6),11),'sensory_reliability')
    assert a[1]==b[1]==[5,6]
    assert torch.equal(ordered_reliability_input(core,a[0],a[3],torch.ones(64)),
                       ordered_reliability_input(core,b[0],b[3],torch.ones(64)))
    a[3].logical_not_()
    assert data_sha256(p)==sha
    changed=copy.deepcopy(p);changed['mask'].logical_not_()
    with pytest.raises(ValueError):validate_profile(changed,sha)
    with pytest.raises(ValueError):validate_profile(changed,data_sha256(changed))
    with pytest.raises(ValueError,match='unaligned'):fit_site_reliability(core,[pairs[0],pairs[0]])
    with pytest.raises(ValueError,match='length'):sensory_view(core,'1 2','sensory_reliability')
    core.vectors[1].roll_(1) if hasattr(core.vectors[1], 'roll_') else core.vectors[1].copy_(core.vectors[1].roll(1))
    with pytest.raises(ValueError,match='coordinate'):sensory_view(core,prompt((5,6),10),'sensory_reliability')
