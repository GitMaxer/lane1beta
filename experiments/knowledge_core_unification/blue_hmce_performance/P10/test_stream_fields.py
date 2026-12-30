import gzip,json,tempfile,unittest
from pathlib import Path
from stream_fields import *
def fixture(path,stamp,timestamp):
 # Independent small canonical tree with exact scalar values; no torch.
 d={'core':{'language_memory_records':[{'observed_at':timestamp}],'_apical_episode_cache':{'memory_stamp':stamp}},'rng':{'count':1}}
 rows={}
 def f(x,p):
  k=path_str(p)
  if type(x)is dict:
   children=[]
   for a,v in x.items():
    t=['str',a];h=f(v,p+[t]);children.append([t,h])
   h=sha(canon(['dict',sorted(children,key=lambda x:canon(x[0]))]));r=dict(kind='dict',n=len(children),sha=h)
  elif type(x)is list:
   h=sha(canon(['list',[f(v,p+[['index',str(i)]])for i,v in enumerate(x)]]));r=dict(kind='list',n=len(x),sha=h)
  else:
   h=primitive(b's',x.encode()) if type(x)is str else primitive(b'i',str(x).encode());r=dict(kind=type(x).__name__,sha=h,value=x)
  rows[k]=r;return h
 root=f(d,[]);b=canon(dict(raw_owner=sha(b'fixture'),field_merkle=root,n=len(rows),fields=rows));path.write_bytes(gzip.compress(b,mtime=0))
 return dict(file=path.name,raw_sha=sha(b),raw_bytes=len(b),gzip_sha=file_sha(path),gzip_bytes=path.stat().st_size,fields=len(rows),field_merkle=root)
class Tests(unittest.TestCase):
 def test_equal_ignoring_only_exact_time(self):
  with tempfile.TemporaryDirectory()as d:
   a=Path(d)/'a.gz';b=Path(d)/'b.gz';i=fixture(a,7,'timeA');j=fixture(b,7,'timeB');u={};v={};allow=[allowed_path(0)]
   diff=merge_diff(stream_fingerprint(a,i,u,allow),stream_fingerprint(b,j,v,allow),set(allow));self.assertEqual(diff['reviewed_timestamp_differences']['n'],1);self.assertEqual(diff['non_timestamp_differences']['n'],0);self.assertEqual(u['normalized_field_merkle'],v['normalized_field_merkle'])
 def test_memory_stamp_remains_strict(self):
  with tempfile.TemporaryDirectory()as d:
   a=Path(d)/'a.gz';b=Path(d)/'b.gz';i=fixture(a,7,'timeA');j=fixture(b,8,'timeB');u={};v={};allow=[allowed_path(0)]
   diff=merge_diff(stream_fingerprint(a,i,u,allow),stream_fingerprint(b,j,v,allow),set(allow));self.assertEqual(diff['non_timestamp_differences']['n'],1);self.assertNotEqual(u['normalized_field_merkle'],v['normalized_field_merkle'])
 def test_raw_tamper_and_missing_allowed(self):
  with tempfile.TemporaryDirectory()as d:
   a=Path(d)/'a.gz';i=fixture(a,7,'time');w=dict(i,gzip_sha='a'*64)
   with self.assertRaises(RuntimeError):verify_one(a,w)
   with self.assertRaises(RuntimeError):verify_one(a,i,[allowed_path(1)])
 def test_shape_and_float_bits(self):
  self.assertEqual(scalar_sha(dict(kind='float',bits=struct.pack('>d',-0.).hex(),value=-0.)),primitive(b'f',struct.pack('>d',-0.)))
  with self.assertRaises(RuntimeError):scalar_sha(dict(kind='float',bits=struct.pack('>d',-0.).hex(),value=0.))
if __name__=='__main__':unittest.main()
