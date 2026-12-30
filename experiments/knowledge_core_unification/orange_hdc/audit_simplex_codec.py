import json,sys,lzma,hashlib,collections,math
from pathlib import Path
import numpy as np
import torch
import source_codec as codec
from simplex_transport import Atlas,projected
PEER='4fd71c5eb2d4021d8ab505298b01757a4321da85bd91fb7a3bb66cf7885cfc48'
RAWS={4013:'4cb1e33ed41aadd8de60d481f996e5f0b992cfddc28feb974877a9bddfdbad98',4019:'1c662c13c7d0508c88ee6309fe25db5f9a35bb23e763f9bad44471112e2062a6'}

def read(p,seed):
 h=hashlib.sha256();cases={};witness={};rows=[];cnt=collections.Counter();n=0
 def observe(z):
  sid=z['source'];c=cases[sid];witness[sid]=codec.witness(sid,c['prompt'],c['prompt_ids'],z['raw_sha'],z['source_witness']);assert witness[sid].role==codec.ROLE
 def add(z,tag):
  sid=z['source'];i=cnt[sid,tag];cnt[sid,tag]+=1;rows.append((sid,tag,i,codec.source_packet(z['input']),codec.source_packet(z['delivered'])))
 with lzma.open(p,'rb')as f:
  for line in f:
   h.update(line);n+=1;z=json.loads(line);stage=z['stage']
   if stage=='start':cases={x['key']:{k:x[k]for k in('prompt','prompt_ids','split','variant')}for x in z['cases']}
   if z.get('arm')!='source_cue':continue
   if stage=='hmce_begin':observe(z)
   if stage=='source_transport':add(z,'teacher')
   if stage=='panel':
    for g in z['geometry']:
     if g['stage']=='hmce_begin':observe(g)
     if g['stage']=='source_transport':add(g,z['tag'])
 assert n==4729 and h.hexdigest()==RAWS[seed]and len(rows)==120;src=tuple(sorted({w.literal for sid,w in witness.items()if cases[sid]['split']=='train'}));assert len(src)==4 and all(w.literal in src for w in witness.values());return cases,witness,src,rows

def run(seed,atlas_seed,theta,cases,witness,src,rows):
 a=Atlas(atlas_seed,64,src,theta);g=collections.defaultdict(list);stats=collections.defaultdict(lambda:dict(n=0,base_token_alias=0,base_raster_alias=0,angle_sum=0.,max_norm_error=0.));raw={};out=[]
 for sid,tag,i,x,peer in rows:
  source=witness[sid].literal;xx=x.numpy();q={'raw':x,'projected':torch.from_numpy(projected(xx,source,atlas_seed,theta)),'simplex':torch.from_numpy(a.transport(xx,source)),'common':torch.from_numpy(a.transport(xx,source,True))}
  if theta==.35:q['peer']=peer
  enc={k:codec.encode(z)for k,z in q.items()};base=enc['raw'];
  for k,o in enc.items():
   if k=='raw':continue
   s=stats[k,tag];s['n']+=1;s['base_token_alias']+=base.token_sha==o.token_sha;s['base_raster_alias']+=base.raster_sha==o.raster_sha;s['angle_sum']+=codec.angle(base.token,o.token);s['max_norm_error']=max(s['max_norm_error'],abs(float(q[k].double().norm()/x.double().norm())-1))
  g[tag,cases[sid]['variant'],i].append((source,sid,q,enc))
 for (tag,variant,i),z in g.items():
  for j,(s,sid,q,enc)in enumerate(z):
   for s2,sid2,q2,enc2 in z[j+1:]:
    if s==s2:continue
    alias=enc['raw'].input_sha==enc2['raw'].input_sha;out.append(dict(tag=tag,variant=variant,ordinal=i,sources=[s,s2],identical_raw=alias,token_cos={k:codec.cos(enc[k].token,enc2[k].token)for k in enc},token_equal={k:enc[k].token_sha==enc2[k].token_sha for k in enc},raw_cos={k:codec.cos(q[k],q2[k])for k in q}))
 return dict(native_seed=seed,atlas_seed=atlas_seed,theta=theta,movement=[dict(mode=k[0],tag=k[1],**v)for k,v in sorted(stats.items())],pairs=out)
if __name__=='__main__':
 assert hashlib.sha256(Path(codec.__file__).read_bytes()).hexdigest()==PEER;codec.check_source(Path.cwd());out=[];p=Path(sys.argv[1]);
 for seed,arg in zip((4013,4019),sys.argv[2:],strict=True):
  c,w,s,r=read(Path(arg),seed)
  for atlas in(9521,9523,9527,9529):
   for theta in(.01,.05,.125,.35):out.append(run(seed,atlas,theta,c,w,s,r));print(seed,atlas,theta,flush=True)
  p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
