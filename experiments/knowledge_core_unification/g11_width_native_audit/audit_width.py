"""Read-only G11 4057 raw-width receipt audit. No owner, model fit or source reconstruction.
Streams exact donor gzip parts; retains only compact validated first-position features.
"""
from __future__ import annotations
import argparse,base64,collections,gzip,hashlib,io,json,math
from pathlib import Path
import numpy as np

PIN={256:'c1008f8788cd5ccac2d89f729309329dd374412837cbb1e5e31eb1f9fd4af89b',512:'ed84948327ddd503b1a27f33a8c254bfa216de2d4e42467283e6ee01d2029574'}
BLOCKS={'afferent':(0,64),'history':(64,128),'binding':(128,384),'population':(384,512),'rates':(512,516)}
ARMS=('stock','key_only','source_cue','common_cue_sham')
def require(v,msg):
 if not v:raise ValueError(msg)
class Parts(io.RawIOBase):
 def __init__(self,paths):self.paths=iter(paths);self.f=None
 def readable(self):return True
 def readinto(self,b):
  while True:
   if self.f is None:
    try:self.f=next(self.paths).open('rb')
    except StopIteration:return 0
   n=self.f.readinto(b)
   if n:return n
   self.f.close();self.f=None
 def close(self):
  if self.f:self.f.close();self.f=None
  super().close()
def sha_file(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  while b:=f.read(1<<20):h.update(b)
 return h.hexdigest()
def manifest(root):
 m=next(root.glob('RAW-PARTS*.sha256')); rows=[]
 for l in m.read_text().splitlines():
  sha,name=l.split();p=root/name;require(p.parent==root and p.is_file(),'part path');require(sha_file(p)==sha,'compressed part SHA');rows.append(p)
 require(len(rows)==3 and len(set(rows))==3,'three unique parts');return rows
def tensor(x,dtype=None,shape=None):
 require(type(x)is dict and type(x['shape'])is list and x['dtype'] in ('float32','int64'),'native shape/dtype');require(all(type(i)is int and i>=0 for i in x['shape']),'native dimensions');require(dtype is None or x['dtype']==dtype,'dtype');require(shape is None or x['shape']==list(shape),'shape');b=base64.b64decode(x['b64'],validate=True);require(hashlib.sha256(b).hexdigest()==x['sha256'],'tensor SHA');a=np.frombuffer(b,dtype=np.dtype(x['dtype']));require(a.size==math.prod(x['shape']),'tensor length');a=a.reshape(x['shape']);require(np.isfinite(a).all(),'finite');return a
def rate_profile(frames,width):
 require(bool(frames),'actual dwell');M=[]
 for f in frames:
  m=tensor(f['mesh'],'float32',(1,width))[0].astype(np.float64);src=tensor(f['final'],'int64',(1,width))[0];require(np.all((src>=-2)&(src<4)),'final source domain');M.append(m if (src>=0).any() else np.zeros(width))
 M=np.stack(M);n=len(M);return np.array([np.abs(M[(i*n)//4:((i+1)*n+3)//4].mean(0)).mean()*.25 for i in range(4)])
def verify_rank(r):
 if not r['eventful']:return False
 b=base64.b64decode(r['score_f32_b64'],validate=True);require(hashlib.sha256(b).hexdigest()==r['score_f32_sha256'],'score SHA');a=np.frombuffer(b,dtype='<f4');require(a.size==50257 and np.isfinite(a).all(),'full score domain');require(int(np.argmax(a))==r['winner'],'winner from raw score');return True
def parse(root,width):
 h=hashlib.sha256();count=0;native_scores=0;panels={};start=terminal=None;writes={};rate_error=0.;source_count=0
 with io.BufferedReader(Parts(manifest(root))) as buf,gzip.GzipFile(fileobj=buf)as stream:
  for line in stream:
   h.update(line);count+=1;x=json.loads(line);stage=x['stage']
   if stage=='start':require(start is None,'one start');start=x
   elif stage=='terminal':require(terminal is None,'one terminal');terminal=x
   elif stage=='ca3_write':
    k=(x['arm'],x['wave'],x['lesson']);require(k not in writes,'unique write');tensor(x['q'],'float32',(64,));tensor(x['sdr_after'],'float32',(2048,));tensor(x['pole_after'],'float32',(64,));writes[k]=tuple(x[f]['sha256']for f in ('q','sdr_after','pole_after'))+(x['selected'],)
   elif stage=='panel':
    native_scores+=sum(verify_rank(r)for r in x['ranks'])
    if x['tag'] not in ('pre','post'):continue
    key=(x['arm'],x['tag'],x['key']);require(key not in panels and x['arm']in ARMS,'known panels unique');r=x['ranks'][0];require(r['eventful'],'known first physical event gate')
    ev=x['events'];d=[e for e in ev if e['stage']=='decoder_component'and e['pos']==0];require(len(d)==1,'one actual first decode');d=d[0];receipt=[q for q in x['receipts']if q['position']==0];require(len(receipt)==1 and receipt[0]['eventful'],'actual first decision receipt');receipt=receipt[0];physical=[e for e in ev if e['stage']=='physical'and e['position']==0 and not e['prep']and e['tick']<=d['tick']];require([e['tick']for e in physical]==receipt['physical_frame_ticks'],'actual first physical tick inventory');frames=[e for e in physical if e['tick']in receipt['frame_ticks']];require([e['tick']for e in frames]==receipt['frame_ticks'] and frames and frames[-1]['tick']==d['tick'],'actual decoder-visible clock');require(all(y['tick']>z['tick']for z,y in zip(frames,frames[1:])),'increasing dwell')
    require(start is not None,'start before panel');require(x['tag']!='pre' or (x['W_after']==start['W'] and x['owner_after']==start['owner']),'pristine exact W and owner receipt');tensor(d['presented'],'float32',(64,));read=tensor(d['read'],'float32',(516,)).astype(np.float64);rate=rate_profile(frames,width);err=float(np.max(np.abs(read[512:]-rate)));rate_error=max(rate_error,err);require(err<=5e-8,'physical rate reproduction');
    phys=[]
    for e in frames:
     tensor(e['input'],'float32',(64,));tensor(e['router'],'float32',(1,64));sp=tensor(e['spikes'],'float32',(4,1,width));fs=tensor(e['final'],'int64',(1,width));me=tensor(e['mesh'],'float32',(1,width));weights=tensor(e['weights'],'float32',(4,));phys.append(dict(input=e['input']['sha256'],router=e['router']['sha256'],active=tuple(e['active']),weights=weights.astype(float),spike=(sp>0).mean(axis=(1,2)),final=np.array([(fs==z).mean()for z in range(4)]),mesh_mean=float(np.abs(me).mean()),tick=e['tick']))
    panels[key]=dict(read=read,winner=r['winner'],expected=x['expected'],exact=x['exact'],score_sha=r['score_f32_sha256'],presented=d['presented']['sha256'],frames=phys,frames_total=sum(e['stage']=='physical'for e in ev),recovery_frames=len(physical)-len(frames),rate_error=err)
  require(h.hexdigest()==PIN[width],'uncompressed raw SHA');require(count==5005 and start and terminal and terminal['status']=='COMPLETE','complete actual archive');require(start['seed']==4057,'pinned source seed');require(len(panels)==256 and len(writes)==288,'complete paired inventory')
 return dict(width=width,raw_sha=h.hexdigest(),rows=count,start=start,W=start['W'],panels=panels,writes=writes,native_scores=native_scores,rate_error=rate_error)
def l2(a,b):return float(np.linalg.norm(a-b))
def stat(x):return {'n':len(x),'min':min(x),'median':float(np.median(x)),'max':max(x)} if x else {'n':0}
def compare(a,b):
 require(a['width']==256 and b['width']==512 and a['W']==b['W'],'same pristine W');require(a['start']['cases']==b['start']['cases'] and a['start']['source_witnesses']==b['start']['source_witnesses'],'same source/teacher inventory');require(set(a['panels'])==set(b['panels'])and set(a['writes'])==set(b['writes']),'paired inventory');out={}
 for arm in ARMS:
  for tag in ('pre','post'):
   keys=[k for k in a['panels']if k[:2]==(arm,tag)];p=[(a['panels'][k],b['panels'][k])for k in keys];require(len(p)==32,'fixed known inventory');require(all(x['expected']==y['expected']for x,y in p),'same target');f=[(x['frames'][-i],y['frames'][-i])for x,y in p for i in range(1,min(len(x['frames']),len(y['frames']))+1)];d={name:[l2(x['read'][lo:hi],y['read'][lo:hi])for x,y in p]for name,(lo,hi)in BLOCKS.items()};sums={n:sum(v*v for v in q)for n,q in d.items()};den=sum(sums.values());out[arm+'/'+tag]=dict(n=32,read_equal=sum(np.array_equal(x['read'],y['read'])for x,y in p),score_equal=sum(x['score_sha']==y['score_sha']for x,y in p),winner_equal=sum(x['winner']==y['winner']for x,y in p),presented_equal=sum(x['presented']==y['presented']for x,y in p),exact_base=sum(x['exact']for x,y in p),exact_scale=sum(y['exact']for x,y in p),frames_base=sum(x['frames_total']for x,y in p),frames_scale=sum(y['frames_total']for x,y in p),predecision_recovery_frames_base=sum(x['recovery_frames']for x,y in p),predecision_recovery_frames_scale=sum(y['recovery_frames']for x,y in p),aligned_from_dwell_end=len(f),input_equal=sum(x['input']==y['input']for x,y in f),router_equal=sum(x['router']==y['router']for x,y in f),active_order_equal=sum(x['active']==y['active']for x,y in f),active_set_equal=sum(set(x['active'])==set(y['active'])for x,y in f),gate_L1=stat([float(np.abs(x['weights']-y['weights']).sum())for x,y in f]),spike_fraction_L1=stat([float(np.abs(x['spike']-y['spike']).sum())for x,y in f]),final_fraction_L1=stat([float(np.abs(x['final']-y['final']).sum())for x,y in f]),mesh_mean_abs_delta=stat([abs(x['mesh_mean']-y['mesh_mean'])for x,y in f]),block_L2={n:stat(q)for n,q in d.items()},block_sq_distance_fraction={n:v/den if den else 0 for n,v in sums.items()})
 return dict(scope='exact committed raw read-only cross-width first-position audit; no owner, no new training, end-aligned physical dwell not asserted same clock; no counterfactual W or E/T',source_seed=4057,raws=[a['raw_sha'],b['raw_sha']],complete_rows=[a['rows'],b['rows']],actual_full_score_verified=[a['native_scores'],b['native_scores']],initial_W_sha=a['W'],exact_ca3_write_pairs=sum(a['writes'][k]==b['writes'][k]for k in a['writes']),rates_max_error=[a['rate_error'],b['rate_error']],blocks=BLOCKS,panels=out)
def main():
 p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('scale',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();result=compare(parse(a.base,256),parse(a.scale,512));a.out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n');print(result['raws'],result['actual_full_score_verified'],result['exact_ca3_write_pairs'],result['rates_max_error'])
if __name__=='__main__':main()
