"""Offline typed HDC geometry from pinned actual peer BPE occurrence evidence."""
import base64,hashlib,json,sys,os
from pathlib import Path
import numpy as np
from bpe_input import BPECodec
from shift_equivariant_sequence import SequenceSketch
from osc_recognition import rng,require
PIN='e483c0b4d674f2d5d406db0f5412bef2446db28344c86554f440533956b46ac1'

def source_rows(p,codec):
 raw=p.read_bytes();require(hashlib.sha256(raw).hexdigest()==PIN,'exact Wave6 R9 compact source report');r=json.loads(raw);out={}
 for key,z in r['source_witness'].items():
  pieces=tuple(base64.b64decode(x,validate=True)for x in z['pieces']);text=b''.join(pieces);require(text.startswith(b' '),'actual BPE prefix');ids,verified=codec.tokens(text[1:]);require(verified==pieces,'actual identical BPE byte pieces')
  fields=[];protected=[]
  for f in z['fields']:
   a,b=f['span'];require(text[1+a:1+b]==f['literal'].encode(),'actual typed literal bytes');sites=tuple(f['sites']);require(tuple(ids[i]for i in sites)==tuple(f['ids']),'actual observed protected BPE ids');protected.extend(sites);fields.append((f['role'],f['kind'],tuple(f['ids']),sites))
  require(len(set(protected))==6 and set(protected)==set(z['protected']),'exact protected occurrence inventory');out[key]=dict(ids=ids,fields=tuple(sorted(fields)),protected=frozenset(protected),raw_sha=hashlib.sha256(text[1:]).hexdigest())
 require(len(out)==32 and len(r['source_pairs'])==16,'complete actual source pair panel');return out,r['source_pairs']

def unit(x):return x/max(1e-20,float(np.linalg.norm(x)))
def field_vec(seed,d,fields):
 z=np.zeros(d,dtype=np.complex64)
 for role,kind,ids in fields:
  a=np.exp(1j*rng(seed,'typed-role-facet',[role,kind]).uniform(-np.pi,np.pi,d)).astype(np.complex64)
  for i,t in enumerate(ids):a*=np.exp(1j*rng(seed,'typed-field-BPE',[i,t]).uniform(-np.pi,np.pi,d)).astype(np.complex64)
  z+=a
 return unit(z)
def run(seed,dim,rows,pairs):
 # Complex dimension = half the real coordinate budget. Split evenly for typed channel.
 d=dim//2;k=d//2;vocab=sorted({t for z in rows.values()for t in z['ids']});idx={x:i for i,x in enumerate(vocab)};whole=SequenceSketch(seed,d,len(vocab),1);ctx=SequenceSketch(seed,k,len(vocab),1);vecs={}
 for key,z in rows.items():
  ids=z['ids'];base=[idx[t]for t in ids];drop=[idx[t]for i,t in enumerate(ids)if i not in z['protected']];full=unit(whole.encode(base));erased=unit(whole.encode(drop));c=unit(ctx.encode(drop));typed=[(r,k,t)for r,k,t,_ in z['fields']];rest=[t for i,t in enumerate(ids)if i not in z['protected']][:6];require(len(rest)==6,'cardinality sham support');sham=[];pos=0
  for role,kind,tok in typed:sham.append((role,kind,tuple(rest[pos:pos+len(tok)])));pos+=len(tok)
  require(pos==6,'same cardinality');a=field_vec(seed+1,d-k,typed);b=field_vec(seed+1,d-k,sham);vecs[key]={'full':full,'erased':erased}
  for alpha in(.25,.5):
   name=str(alpha);vecs[key]['typed'+name]=np.concatenate((c*np.sqrt(1-alpha),a*np.sqrt(alpha)));vecs[key]['sham'+name]=np.concatenate((c*np.sqrt(1-alpha),b*np.sqrt(alpha)))
 out=[]
 for name,p in pairs.items():
  a,b=p['base'],p['altered'];out.append(dict(pair=name,kind=p['kind'],split='cal'if p['group']<4 else'held',group=p['group'],distance={m:float(np.linalg.norm(unit(vecs[a][m])-unit(vecs[b][m])))for m in vecs[a]}))
 same=[];keys=sorted(rows)
 for i,a in enumerate(keys):
  for b in keys[i+1:]:
   fa=tuple((role,kind,t)for role,kind,t,_ in rows[a]['fields']);fb=tuple((role,kind,t)for role,kind,t,_ in rows[b]['fields']);
   if fa==fb and rows[a]['raw_sha']!=rows[b]['raw_sha']:same.append(dict(a=a,b=b,distance={m:float(np.linalg.norm(unit(vecs[a][m])-unit(vecs[b][m])))for m in vecs[a]}))
 return dict(seed=seed,dim=dim,pairs=out,same_observed_fields=same)
if __name__=='__main__':
 source=Path(sys.argv[1]);out=Path(sys.argv[2]);codec=BPECodec(Path(os.environ['ORANGE_BPE_ASSETS']));rows,pairs=source_rows(source,codec);res=[run(s,d,rows,pairs)for s in(9381,9383,9387,9389)for d in(64,516,1024)];out.write_text(json.dumps(dict(status='complete',source_sha=PIN,source_count=len(rows),rows=res),indent=2)+'\n')
