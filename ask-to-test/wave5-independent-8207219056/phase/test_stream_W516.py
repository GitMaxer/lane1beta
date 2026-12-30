"""Small detached fixtures only, no owner and no native W matrix allocation."""
import copy,gzip,hashlib,tempfile
from pathlib import Path
import torch
from stream_W516 import Float32Spec,NATIVE_516,_export,_load,export_native_W516
def checksum(t):return hashlib.sha256(t.numpy().tobytes()).hexdigest()
def test():
 assert NATIVE_516.shape==(516,50257) and NATIVE_516.raw_bytes==103730448
 spec=Float32Spec(13,17,4);W=torch.arange(221,dtype=torch.float32).reshape(spec.shape)/17;h=checksum(W)
 with tempfile.TemporaryDirectory(dir=Path(__file__).parent)as d:
  p=Path(d)/'miniw.gz';guard=lambda:None
  ix=_export(p,W,spec,h,guard,disk_floor=0,raw_reserved_bytes=spec.raw_bytes)
  rebuilt=_load(p,ix,spec,h,guard);assert torch.equal(W,rebuilt)and checksum(rebuilt)==h and checksum(W)==h
  assert len(ix['tiles'])==4 and ix['raw_bytes']==spec.raw_bytes and ix['tiles'][-1]['end_row']==13
  try:_export(p,W,spec,h,guard,disk_floor=0,raw_reserved_bytes=spec.raw_bytes);raise AssertionError('overwrite accepted')
  except FileExistsError:pass
  for x in (dict(ix,shape=[12,17]),dict(ix,raw_bytes=ix['raw_bytes']-4),dict(ix,raw_sha256='0'*64)):
   try:_load(p,x,spec,h,guard);raise AssertionError('corrupt exact spec accepted')
   except RuntimeError:pass
  y=copy.deepcopy(ix);y['tiles'][0]['sha256']='0'*64
  try:_load(p,y,spec,h,guard);raise AssertionError('corrupt tile digest accepted')
  except RuntimeError:pass
  # Declared production shape guard is checked before any production-size
  # allocation or artifact creation.
  try:export_native_W516(Path(d)/'bad.gz',W,h,guard,raw_reserved_bytes=NATIVE_516.raw_bytes);raise AssertionError('wrong production width accepted')
  except RuntimeError:pass
  assert not (Path(d)/'bad.gz').exists()
 print('stream W516 code-only fixture PASS: exact tiled roundtrip, metadata/tile SHA refusal, no overwrite, strict production shape/byte cap')
if __name__=='__main__':test()
