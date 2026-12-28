import torch
from types import SimpleNamespace
from ziwago.research.anchor_focus import anchor_from_tokens,focused_input

def test_anchor_unique_and_symmetric_neighborhood():
    vocab={0:" the",1:" red",2:" cup",3:" near",4:" blue",5:" book",6:".",7:" what",8:" color",9:"?"}
    ids=[0,1,2,3,4,5,6,7,8,2,9]
    q=anchor_from_tokens(ids,vocab.get)
    assert q==dict(anchor=2,positions=(1,2,3),context_end=6)
    assert anchor_from_tokens(ids+[5],vocab.get) is None
    assert anchor_from_tokens(ids[:6],vocab.get) is None

def test_focus_angle_control_same_cosine_and_no_answer_argument():
    vocab={0:" the",1:" red",2:" cup",3:" near",4:" blue",5:" book",6:".",7:" what",8:" color",9:"?"}
    ids=[0,1,2,3,4,5,6,7,8,2,9];g=torch.Generator().manual_seed(7)
    vecs={i:torch.randn(64,generator=g) for i in vocab}
    core=SimpleNamespace(decode_token=vocab.get,get_vec64=vecs.get)
    raw=torch.nn.functional.normalize(torch.randn(64,generator=g),dim=0)
    a,aa=focused_input(core,raw,ids,"focus")
    b,bb=focused_input(core,raw,ids,"angle_sham")
    assert aa["anchor"]==bb["anchor"] and abs(aa["cosine_to_native"]-bb["cosine_to_native"])<1e-6
    assert not torch.equal(a,b)
