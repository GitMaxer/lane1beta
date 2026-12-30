import sys,json,time,lzma,hashlib,base64,collections,math
from pathlib import Path
import numpy as np
from simplex_transport import Atlas,projected
RAW='4cb1e33ed41aadd8de60d481f996e5f0b992cfddc28feb974877a9bddfdbad98'

def tensor(p):
 b=base64.b64decode(p['b64'],validate=True);assert p['dtype']=='float32'and p['shape']==[64]and hashlib.sha256(b).hexdigest()==p['sha256'] and len(b)==256;return np.frombuffer(b,dtype=np.float32).copy()
def cos(a,b):
 a=a.astype(np.float64);b=b.astype(np.float64);return float(np.clip((a@b)/(np.linalg.norm(a)*np.linalg.norm(b)),-1.,1.))
def read(p):
 h=hashlib.sha256();cases={};witness={};rows=[];cnt=collections.Counter();n=0
 def add(z,tag):
  sid=z['source'];i=cnt[sid,tag];cnt[sid,tag]+=1;rows.append((sid,tag,i,tensor(z['input']),tensor(z['delivered'])))
 with lzma.open(p,'rb')as f:
  for line in f:
   h.update(line);n+=1;z=json.loads(line);stage=z['stage']
   if stage=='start':cases={x['key']:{k:x[k]for k in('prompt','split','variant')}for x in z['cases']}
   if z.get('arm')!='source_cue':continue
   if stage=='hmce_begin':witness[z['source']]=z['source_witness']
   if stage=='source_transport':add(z,'teacher')
   if stage=='panel':
    for g in z['geometry']:
     if g['stage']=='hmce_begin':witness[g['source']]=g['source_witness']
     if g['stage']=='source_transport':add(g,z['tag'])
 assert n==4729 and h.hexdigest()==RAW and len(rows)==120
 for sid,w in witness.items():
  a,b=w['span'];assert cases[sid]['prompt'].encode()[a:b].decode()==w['literal'] and w['role']=='observed_color_attribute'
 src=tuple(sorted({w['literal']for sid,w in witness.items()if cases[sid]['split']=='train'}));assert len(src)==4 and all(w['literal']in src for w in witness.values());return cases,witness,src,rows

def run(seed,cases,witness,src,rows):
 atlas=Atlas(seed,64,src);group=collections.defaultdict(list);same=collections.defaultdict(list);normerr=0.;angerr=0.;out=[]
 for sid,tag,i,x,peer in rows:
  key=witness[sid]['literal'];z={'raw':x,'peer':peer,'projected':projected(x,key,seed),'simplex':atlas.transport(x,key),'common':atlas.transport(x,key,True)}
  for mode in ('projected','simplex','common'):
   normerr=max(normerr,abs(float(np.linalg.norm(z[mode].astype(np.float64))/np.linalg.norm(x.astype(np.float64)))-1));angerr=max(angerr,abs(math.acos(cos(x,z[mode]))-.35))
  variant=cases[sid]['variant'];group[tag,variant,i].append((key,sid,z));same[tag,key,i].append((variant,sid,z))
 for (tag,variant,i),g in group.items():
  for j,(k,s,z) in enumerate(g):
   for k2,s2,z2 in g[j+1:]:
    if k==k2:continue
    out.append(dict(kind='cross',tag=tag,variant=variant,ordinal=i,sources=[k,k2],identical_raw=bool(np.array_equal(z['raw'],z2['raw'])),cos={m:cos(z[m],z2[m])for m in z}))
 for (tag,k,i),g in same.items():
  for j,(v,s,z) in enumerate(g):
   for v2,s2,z2 in g[j+1:]:
    if v!=v2:out.append(dict(kind='same_source_variant',tag=tag,variants=[v,v2],ordinal=i,sources=[k,k],identical_raw=bool(np.array_equal(z['raw'],z2['raw'])),cos={m:cos(z[m],z2[m])for m in z}))
 return dict(seed=seed,norm_error_max=normerr,angle_error_max=angerr,rows=out)
if __name__=='__main__':
 p=Path(sys.argv[1]);q=Path(sys.argv[2]);c,w,s,r=read(p);out=[run(seed,c,w,s,r)for seed in(9521,9523,9527,9529)];q.write_text(json.dumps(dict(status='complete',raw_sha=RAW,actual_rows=len(r),sources=s,rows=out),indent=2)+'\n')
