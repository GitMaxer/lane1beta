"""Lossless logical byte and malformed descriptor checks; no native bank mutation."""
import dataclasses,hashlib,json
import torch
from ziwago.research.cam_packed_episode import PackedTensor
def raw(t):return t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
def sha(t):return hashlib.sha256(raw(t)).hexdigest()
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
cases={
 'f32_signed_zero':torch.tensor([0.,-0.,1.]),
 'f32_nan_payloads':torch.tensor([0x7fc00001,0x7fc00002,-2147483648,0x7f800000],dtype=torch.int32).view(torch.float32),
 'bf16_signed_zero':torch.tensor([0.,-0.,1.],dtype=torch.bfloat16),
 'f16_binary':torch.tensor([0.,1.]*129,dtype=torch.float16),
 'f64_binary':torch.tensor([0.,1.]*65,dtype=torch.float64),
 'i64_binary':torch.tensor([0,1]*65,dtype=torch.int64),
 'bool_odd_length':torch.tensor([True,False]*64+[True]),
 'i16_signed':torch.tensor([-32768,-1,0,32767],dtype=torch.int16),
 'noncontiguous':torch.arange(35,dtype=torch.float32).reshape(5,7).T,
 'scalar':torch.tensor(-0.,dtype=torch.float32),
 'empty_multi_axis':torch.empty((0,5),dtype=torch.bfloat16),
 'uint8_raw':torch.arange(253,dtype=torch.uint8)
}
for name,t in cases.items():
 p=PackedTensor.seal(t);x=p.tensor()
 assert x.dtype==t.dtype and x.shape==t.shape and raw(x)==raw(t)
 emit({'stage':'roundtrip','case':name,'dtype':str(t.dtype),'shape':list(t.shape),'source_stride':list(t.stride()),'decoded_stride':list(x.stride()),
       'bytes':len(raw(t)),'codec':p.codec,'payload_bytes':len(p.payload),'raw_sha256':sha(t),'decoded_sha256':sha(x),'exact':True})
z=PackedTensor.seal(torch.full((1024,),3.125));assert z.codec=='zlib'
bit=PackedTensor.seal(torch.tensor([0,1,1,0,1],dtype=torch.uint8));assert bit.codec=='bits'
plans={
 'unknown_dtype':dataclasses.replace(z,dtype='void'),
 'negative_shape':dataclasses.replace(z,shape=(-1,)),
 'wrong_byte_size':dataclasses.replace(z,raw_nbytes=z.raw_nbytes-1),
 'unknown_codec':dataclasses.replace(z,codec='fake'),
 'truncated_zlib':dataclasses.replace(z,payload=z.payload[:-1]),
 'trailing_zlib':dataclasses.replace(z,payload=z.payload+b'\x00'),
 'bounded_inflate':dataclasses.replace(z,shape=(1,),raw_nbytes=4),
 'truncated_bits':dataclasses.replace(bit,payload=b''),
 'trailing_bits':dataclasses.replace(bit,payload=bit.payload+b'\x00'),
 'raw_shape_length_mismatch':PackedTensor('torch.float32',(2,),'raw',b'\x00'*4,8)
}
for name,p in plans.items():
 try:p.tensor()
 except (ValueError,RuntimeError) as e:emit({'stage':'malformed','case':name,'refused':True,'exception':type(e).__name__,'reason':str(e)})
 else:raise AssertionError(name)
# Legal but noncanonical unused padding bits are immaterial to logical bytes.
dirty=dataclasses.replace(bit,payload=bytes([bit.payload[0] | 0b11100000]))
assert raw(dirty.tensor())==raw(bit.tensor())
emit({'stage':'padding','same_logical_bytes':True,'different_packed_bytes':bit.payload!=dirty.payload})
emit({'stage':'summary','status':'completed','scope':'logical tensor bytes, not strides, external serialization, security or production checkpoint compatibility'})
