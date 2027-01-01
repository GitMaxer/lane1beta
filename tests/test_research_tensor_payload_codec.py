import torch,numpy as np,pytest,hashlib
from tools.probes.deep_research.owner_archive.tensor_payload_codec import choose,decode
from tools.probes.deep_research.owner_archive.tensor_tree_history import TensorTreeHistory,TensorTreeHistoryReader
from ziwago.organism.trainer_handoff import data_sha256
def test_exact_codec_search_including_float_bits_and_bool_padding():
    rng=np.random.default_rng(42)
    for sz in (1,2,4,8):
        for raw in (bytes(rng.integers(0,256,sz*100,dtype=np.uint8)),np.arange(100,dtype=np.dtype(f"<u{sz}")).tobytes(),bytes(sz*100),b""):
            tag,p=choose(raw,sz,search=True)
            assert decode(tag,p,len(raw),sz)==raw
    raw=bytes((i%3)==0 for i in range(101))
    tag,p=choose(raw,1,is_bool=True,search=True)
    assert decode(tag,p,len(raw),1,is_bool=True)==raw
    with pytest.raises(ValueError):decode("packbits",b"\xff",3,1,is_bool=True)
    with pytest.raises(ValueError):decode("shuffle",b"",64,4,max_bytes=63)
    h=TensorTreeHistory(payload_codec_search=True,compress_metadata=True)
    x=torch.arange(1024,dtype=torch.float32);b=x.to(torch.int32)%3==0
    x[0]=-0.;x[1]=float("nan")
    tree={"x":x,"b":b,"alias":x};h.append(tree);blob=h.pack();r=TensorTreeHistoryReader(blob,hashlib.sha256(blob).hexdigest()).frame(0)
    assert data_sha256(r)==data_sha256(tree) and r["x"] is r["alias"]

def test_bounded_tensor_delta_chain_and_backward_restore():
    h=TensorTreeHistory(max_delta_depth=2,compress_metadata=True)
    g=torch.Generator().manual_seed(7);x=torch.randint(0,256,(4096,),dtype=torch.uint8,generator=g);trees=[]
    for i in range(5):
        x=x.clone();x[i]=int(x[i])^17;tree={"x":x};trees.append(tree);h.append(tree)
    assert sum(r["codec"]=="xor_ref" for r in h.records.values())>=2
    assert max(r.get("depth",0) for r in h.records.values())==2
    b=h.pack();d=hashlib.sha256(b).hexdigest();r=TensorTreeHistoryReader(b,d)
    for i in (4,0,2,1,3):assert data_sha256(r.frame(i))==data_sha256(trees[i])
    with pytest.raises(ValueError):TensorTreeHistoryReader(b,d,max_delta_depth=1)
    with pytest.raises(ValueError):TensorTreeHistoryReader(b,d,max_decode_work_bytes=4096).frame(2)
    old=h.pack();h.max_delta_frame_bytes=2
    with pytest.raises(ValueError):h.append({"x":x.clone()})
    assert h.pack()==old
