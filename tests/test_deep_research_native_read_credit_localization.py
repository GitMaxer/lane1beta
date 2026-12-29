import pytest
import torch
from tools.probes.native_read_credit_localization_v671 import token_scores,extra_cases
from tools.probes.native_content_role_contrast_v670 import inventory


def test_full_vocab_rank_ties_and_correct_content_rival():
    ids=[2,4,5,7,9];logits=torch.tensor([1.,2.,2.,3.,4.]);r=token_scores(ids,logits,[4,5,7,9],9)
    assert r['4']['rank']==3 and r['5']['rank']==4 and r['9']['rank']==1
    assert r['4']['best_other_content']==7 and r['7']['best_other_content']==4
    assert r['7']['versus_content']==1. and r['7']['versus_eos']==-1.
    assert r['9']['best_other_content']==7
    with pytest.raises(ValueError):token_scores(ids,logits,[4,10,9],9)


def test_extra_heldout_disjoint_from_all_training_prompts():
    _,_,base,lessons=inventory();e=extra_cases();assert len(e['S'])==len(e['V'])==4
    hold={c.prompt for g in e.values() for c in g};train={p for seq in lessons.values() for p,_ in seq}
    assert not hold&train and not hold&{c.prompt for g in base.values() for c in g}
