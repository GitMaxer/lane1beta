import io, struct, zlib
import pytest
import torch
from tools.probes.nightlab_round12_checkpoint_delta import encode, decode, serialized, sha, _HEADER, _MAGIC
from ziwago.organism.trainer_handoff import data_sha256

def archives():
    bits=torch.tensor([0,-2147483648,2143289345,2143289346,-1],dtype=torch.int32)
    tensor=bits.view(torch.float32)
    old=dict(value=tensor,alias=tensor,view=tensor[1:4],extra=torch.ones(3))
    new=dict(value=tensor.clone(),alias=None,view=None,extra=torch.ones(7))
    new["value"].view(torch.int32)[0]=-2147483648
    new["alias"]=new["value"];new["view"]=new["value"][1:4]
    return serialized(old),serialized(new),new

@pytest.mark.parametrize("mode",["key","offset","storage"])
@pytest.mark.parametrize("level",[1,6])
def test_exact_bytes_and_tensor_alias(mode,level):
    a,b,expected=archives(); packet=encode(b,a,mode=mode,level=level)
    out=decode(packet,a)
    assert out==b
    loaded=torch.load(io.BytesIO(out),weights_only=True)
    assert data_sha256(loaded)==data_sha256(expected)
    assert loaded["value"] is loaded["alias"]
    assert loaded["value"].untyped_storage().data_ptr()==loaded["view"].untyped_storage().data_ptr()
    assert loaded["view"].storage_offset()==1

@pytest.mark.parametrize("mode",["offset","storage"])
def test_wrong_parent_rejected_even_same_size(mode):
    a,b,_=archives();packet=encode(b,a,mode=mode)
    wrong=bytes([a[0]^1])+a[1:]
    with pytest.raises(ValueError,match="base"):decode(packet,wrong)

@pytest.mark.parametrize("mode",["key","offset","storage"])
def test_corrupt_truncated_and_trailing(mode):
    a,b,_=archives(); packet=encode(b,a,mode=mode)
    for corrupt in (packet[:-1],packet+b"trailing",packet[:-2]+bytes([packet[-2]^1])+packet[-1:]):
        with pytest.raises(ValueError):decode(corrupt,a)
    badsha=bytearray(packet);badsha[17]^=1
    with pytest.raises(ValueError,match="SHA"):decode(bytes(badsha),a)
    with pytest.raises(ValueError,match="limit"):decode(packet,a,limit=len(b)-1)

def test_bounded_decompression_wrong_size():
    packet=_HEADER.pack(_MAGIC,0,1,sha(b"A"),bytes(32))+zlib.compress(b"A"*100000)
    with pytest.raises(ValueError,match="length"):decode(packet)
