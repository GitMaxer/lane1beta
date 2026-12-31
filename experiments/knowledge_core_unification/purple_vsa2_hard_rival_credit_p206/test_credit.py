import torch
from experiments.knowledge_core_unification.purple_vsa2_hard_rival_credit_p206.credit import concentrate

def test_norm_and_real_rival():
    logits=torch.zeros(50257);logits[7]=3;logits[8]=2;target=9;e=-logits.softmax(0);e[target]+=1
    for k in (1,8):
        c,m=concentrate(e,k);assert m['changed'] and m['target']==target and m['rival']==7;assert c[7]<e[7] and torch.isclose(c.norm(),e.norm());assert abs(float(c.sum()))<1e-6
    logits[target]=5;e=-logits.softmax(0);e[target]+=1;c,m=concentrate(e,1);assert not m['changed'] and torch.equal(c,e)
    assert torch.equal(concentrate(e,0)[0],e)
