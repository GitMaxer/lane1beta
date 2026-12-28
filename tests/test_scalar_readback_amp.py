"""A scalar transport must not apply the ambient compute autocast policy."""
import struct
import pytest
import torch
from ziwago.core.synapse import _packed_scalar_readbacks

DEVICES=['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable'))]

@pytest.mark.parametrize('device',DEVICES)
@pytest.mark.parametrize('amp_dtype',[torch.float16,torch.bfloat16])
@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16,torch.float32,torch.float64,torch.int64])
def test_exact_scalar_transport_isolated_from_ambient_amp(device,dtype,amp_dtype):
    if device=='cuda' and amp_dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip('CUDA BF16 autocast unsupported by this device')
    values=(torch.tensor([2**54+1,2**54-1],dtype=dtype,device=device) if dtype==torch.int64
            else torch.tensor([-0.,.9999,float('nan')],dtype=dtype,device=device))
    with torch.autocast(device,dtype=amp_dtype):
        expected=[x.item() for x in values]
        got=_packed_scalar_readbacks(*values.unbind())
        assert torch.is_autocast_enabled(device)
    if dtype==torch.int64:assert got==expected
    else:assert [struct.pack('>d',v) for v in got]==[struct.pack('>d',v) for v in expected]
