"""Independent low-memory exact typed-path/Merkle validation of V12c field exports.
Never imports native organism/torch. No raw runtime state reconstruction.
"""
from __future__ import annotations
import base64,codecs,collections,gzip,hashlib,json,math,struct
from pathlib import Path
PREFIX=b'ziwago.trainer-handoff.data.v1\0'
NORMAL='<native UTC observation timestamp normalized for paired training parity only>'
def req(c,m):
 if not c:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(o):return json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def path_str(p):return json.dumps(p,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def digest(s):return isinstance(s,str)and len(s)==64 and all(c in '0123456789abcdef'for c in s)
def file_sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def primitive(tag,raw=b''):
 return sha(PREFIX+tag+struct.pack('>Q',len(raw))+raw)
def scalar_sha(r):
 k=r['kind']
 if k=='NoneType':req(r['value']is None,'null scalar');return primitive(b'n')
 if k=='bool':req(type(r['value'])is bool,'bool scalar');return primitive(b'b',b'1'if r['value']else b'0')
 if k=='int':req(type(r['value'])is int,'int scalar');return primitive(b'i',str(r['value']).encode('ascii'))
 if k=='float':
  b=bytes.fromhex(r['bits']);req(len(b)==8,'exact float bit width')
  if 'value'in r:req(struct.pack('>d',r['value'])==b,'float scalar bits/value')
  return primitive(b'f',b)
 if k=='str'and 'value'in r:return primitive(b's',r['value'].encode())
 if k=='bytes'and 'b64'in r:return primitive(b'y',base64.b64decode(r['b64'],validate=True))
 if k in ('str','bytes'):req(type(r.get('len'))is int and r['len']>0,'hash-only long scalar');return None
 if k=='tensor':req(isinstance(r['dtype'],str)and isinstance(r['shape'],list)and all(type(i)is int and i>=0 for i in r['shape']),'native tensor fingerprint dtype/shape');return None
 raise RuntimeError('unexpected scalar kind '+k)
def token_ok(t):
 if not(isinstance(t,list)and len(t)==2):return False
 k,v=t
 if k=='str':return isinstance(v,str)
 if k=='int':return isinstance(v,str)and str(int(v))==v
 if k=='index':return isinstance(v,str)and str(int(v))==v and int(v)>=0
 if k=='bool':return v in ('True','False')
 if k=='none':return v==''
 if k=='float64':return isinstance(v,str)and len(bytes.fromhex(v))==8
 if k=='bytes':return base64.b64encode(base64.b64decode(v,validate=True)).decode()==v
 if k=='tuple':return isinstance(v,list)and all(token_ok(a)and a[0]!='index'for a in v)
 return False
def display(p):return [z[1]if z[0]=='str'else int(z[1])if z[0]in ('index','int')else z for z in p]
def allowed_path(i):return path_str([['str','core'],['str','language_memory_records'],['index',str(i)],['str','observed_at']])
class Stream:
 def __init__(self,path):
  self.f=gzip.open(path,'rb');self.decoder=codecs.getincrementaldecoder('utf-8')();self.js=json.JSONDecoder();self.buf='';self.pos=0;self.eof=False;self.h=hashlib.sha256();self.n=0
 def close(self):self.f.close()
 def fill(self):
  self.buf=self.buf[self.pos:];self.pos=0;b=self.f.read(1<<20);self.h.update(b);self.n+=len(b)
  if not b:self.eof=True
  self.buf+=self.decoder.decode(b,final=self.eof)
 def peek(self):
  while self.pos>=len(self.buf)and not self.eof:self.fill()
  return self.buf[self.pos]if self.pos<len(self.buf)else ''
 def expect(self,c):
  req(self.peek()==c,'canonical field export punctuation '+c);self.pos+=1
 def value(self):
  self.peek()
  while True:
   try:
    v,end=self.js.raw_decode(self.buf,self.pos)
    # Numbers may be split across chunks; ensure delimiter loaded.
    if end==len(self.buf)and not self.eof:self.fill();continue
    self.pos=end;return v
   except json.JSONDecodeError:
    if self.eof:raise
    self.fill()
 def done(self):req(self.peek()=='','exact export EOF')
def merkle(kind,children,normalized=False):
 if kind=='dict':
  req(all(t[0]!='index'for t,_,_ in children),'dict child typed keys')
  children=sorted(children,key=lambda x:canon(x[0]));req(len({canon(t)for t,_,_ in children})==len(children),'unique dict child keys')
  return sha(canon(['dict',[[t,n if normalized else h]for t,h,n in children]]))
 req(all(t[0]=='index'for t,_,_ in children),'sequence child typed index')
 children=sorted(children,key=lambda x:int(x[0][1]));req([int(t[1])for t,_,_ in children]==list(range(len(children))),'exact sequence indices')
 return sha(canon([kind,[n if normalized else h for _,h,n in children]]))
def stream_fingerprint(path,ix,stats,allowed=()):
 """Canonical sorted paths are postorder: every descendant precedes its parent.
 Only unfinished sibling hashes retained, not 560k dictionaries.
 """
 req(path.name==ix['file'] and path.stat().st_size==ix['gzip_bytes']and file_sha(path)==ix['gzip_sha'],'exact compressed export inventory')
 rd=Stream(path);pending={};seen=set();prev=None;counts=collections.Counter();n=0;root=None;normalized_root=None;top={};timestamp_rows={}
 try:
  rd.expect('{');req(rd.value()=='field_merkle','canonical export field_merkle');rd.expect(':');root_header=rd.value();rd.expect(',');req(rd.value()=='fields','canonical fields map');rd.expect(':');rd.expect('{')
  while rd.peek()!='}':
   k=rd.value();rd.expect(':');r=rd.value();p=json.loads(k)
   req(k==path_str(p)and isinstance(p,list)and all(token_ok(t)for t in p),'exact canonical typed path')
   req(prev is None or prev<k,'strict canonical sorted unique field keys');prev=k;n+=1
   kind=r['kind'];h=r['sha'];req(digest(h),'exact field SHA')
   children=pending.pop(k,[])
   if kind in ('dict','list','tuple'):
    req(r['n']==len(children)and merkle(kind,children)==h,'independent child Merkle '+k);nh=merkle(kind,children,True);counts['containers']+=1
   else:
    req(not children,'leaf has no descendants');a=scalar_sha(r)
    if a is None:counts['digest_only_leaves']+=1
    else:req(a==h,'independent scalar native hash '+k);counts['rehashed_scalar_leaves']+=1
    nh=h
    if k in allowed:
     req(kind=='str'and 'value'in r,'only exact reviewed timestamp leaf');seen.add(k);timestamp_rows[k]=dict(value=r['value'],sha=h);nh=primitive(b's',NORMAL.encode())
   if p:
    pk=path_str(p[:-1]);pending.setdefault(pk,[]).append((p[-1],h,nh))
    if len(p)==1:top[p[0][1]]=dict(kind=kind,merkle=h,normalized_merkle=nh)
   else:root=h;normalized_root=nh
   yield k,r
   if rd.peek()==',':rd.expect(',')
   elif rd.peek()!='}':raise RuntimeError('canonical field map separator')
  rd.expect('}');rd.expect(',');req(rd.value()=='n','canonical count');rd.expect(':');count=rd.value();rd.expect(',');req(rd.value()=='raw_owner','canonical raw owner');rd.expect(':');owner=rd.value();rd.expect('}');rd.done()
  req(not pending and n==count==ix['fields'] and root==root_header==ix['field_merkle'] and rd.n==ix['raw_bytes']and rd.h.hexdigest()==ix['raw_sha'],'actual full field export bytes/count/root')
  req(set(allowed)==seen,'all and only reviewed timestamp leaves observed')
  stats.update(dict(raw_owner=owner,field_merkle=root,normalized_field_merkle=normalized_root,fields=n,counts=dict(counts),top_level=top,timestamps=timestamp_rows,raw_sha=rd.h.hexdigest(),raw_bytes=rd.n,gzip_sha=ix['gzip_sha']))
 finally:rd.close()
def verify_one(path,ix,allowed=()):
 s={}
 for _ in stream_fingerprint(path,ix,s,allowed):pass
 return s
class Acc:
 def __init__(self):self.h=hashlib.sha256();self.n=0;self.examples=[]
 def put(self,row):
  self.h.update(canon(row)+b'\n');self.n+=1
  if len(self.examples)<64:self.examples.append(row)
 def result(self):return dict(n=self.n,sha256=self.h.hexdigest(),examples=self.examples)
def merge_diff(a,b,allowed):
 names=('raw_leaf_or_shape_differences','reviewed_timestamp_differences','non_timestamp_differences','changed_container_ancestors')
 acc={k:Acc()for k in names};aa=next(a,None);bb=next(b,None)
 while aa is not None or bb is not None:
  if bb is None or (aa is not None and aa[0]<bb[0]):k,x=aa;y=None;aa=next(a,None)
  elif aa is None or bb[0]<aa[0]:k,y=bb;x=None;bb=next(b,None)
  else:k,x=aa;_,y=bb;aa=next(a,None);bb=next(b,None)
  if x==y:continue
  p=json.loads(k);r=dict(path=display(p),typed_path=p,a=x,b=y)
  if x is not None and y is not None and x['kind']in ('dict','list','tuple')and y['kind']==x['kind']and x.get('n')==y.get('n'):
   acc['changed_container_ancestors'].put(r);continue
  acc['raw_leaf_or_shape_differences'].put(r)
  target='reviewed_timestamp_differences'if k in allowed and x is not None and y is not None and x['kind']==y['kind']=='str'else'non_timestamp_differences'
  acc[target].put(r)
 return {k:v.result()for k,v in acc.items()}
def compare_files(base_path,base_ix,path,ix,allowed,reported):
 a={};b={};d=merge_diff(stream_fingerprint(base_path,base_ix,a,allowed),stream_fingerprint(path,ix,b,allowed),set(allowed))
 for k,v in d.items():
  expected=Acc()
  for row in reported[k]:expected.put(row)
  req(v['n']==expected.n and v['sha256']==expected.h.hexdigest(),'actual reported field difference exact '+k)
 req(reported['exact_non_timestamp_fields']==(d['non_timestamp_differences']['n']==0),'actual strict leaf equality')
 return dict(base=a,current=b,differences=d,normalized_merkle_equal=a['normalized_field_merkle']==b['normalized_field_merkle'])
