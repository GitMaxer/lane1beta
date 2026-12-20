import pytest
import torch

from ziwago.cognition.language.phase_novelty import reopen_sites
from ziwago.cognition.language.query_preparation import fit_phase_map,prepare_ordered_residual_input


class Sensory:
    def encode_text(self,text):
        return [int(i) for i in text.split()]

    def get_vec64(self,i):
        return torch.eye(64)[i]


def test_novelty_restores_a_silent_input_contrast_without_touching_existing_sites():
    core=Sensory()
    base=fit_phase_map(core,["1 2 3","1 4 3"])
    after,record=reopen_sites(core,base,["1 5 3","1 4 7","9 9 9 9"])
    assert record=={"aligned":2,"unmatched_width":1,"sites":[2]}
    assert after["rms"][2]>0 and base["rms"][2]==0
    for key in ("center","rms"):
        assert torch.equal(base[key][:2],after[key][:2])
        assert base[key].data_ptr()!=after[key].data_ptr()
    def probe(phase,token):
        return prepare_ordered_residual_input(core,f"1 5 {token}",torch.ones(64),phase=phase)[0]
    assert torch.equal(probe(base,8),probe(base,9))
    assert not torch.equal(probe(after,8),probe(after,9))
    unchanged,info=reopen_sites(core,after,["1 2 3","1 4 6"])
    assert not info["sites"] and torch.equal(unchanged["rms"],after["rms"])


def test_no_growth_from_padding_or_missing_input():
    core=Sensory()
    base=fit_phase_map(core,["1 2 3","1 4 3"])
    for inputs in (["1 5","1 3 6"],["1 2 3",""],[]):
        with pytest.raises(ValueError):
            reopen_sites(core,base,inputs)
