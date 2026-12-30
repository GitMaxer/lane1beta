"""Actual native pre-CA3 query calibration; no learned output labels used."""
import argparse,base64,hashlib,json,math,random,re,resource,time
from pathlib import Path
import numpy as np
import run_native as rn, native_adapter as na, source_panel as sp
GRID=(0.,.0625,.125,.25,.35,.5,.75);TH=.985;SEED=3407
def req(v,m):
 if not v:raise RuntimeError(m)
def unpack(r):
 b=base64.b64decode(r['b64'],validate=True);a=np.frombuffer(b,dtype=r['dtype']);req(a.shape==(64,)and np.isfinite(a).all()and hashlib.sha256(b).hexdigest()==r['sha256'],'exact raw query bytes');return a
def cos(x,y):
 n=float(np.linalg.norm(x)*np.linalg.norm(y));return float(x@y/n)if n else 0.
def calibrators():
 out=[]
 for s in sp.sources('A'):
  if s.split!='train':continue
  # Different source observations with changed actual measured mass, no response field.
  raw=re.sub(rb'mass ([0-9]+)',lambda m:b'mass '+str(int(m.group(1))+1).encode(),s.raw)
  req(raw!=s.raw and sp.parse(raw)is not None,'actual distinct literal cal source')
  out.append(sp.Source('angle-'+s.source_id,0,raw,'cal','A',s.template))
 req(len(out)==16,'angle calibration source inventory')
 return out
def key(s):
 k=s.source_id.removeprefix('angle-');parts=k.split('-')
 # Source inventory only: phase, split, pair, orientation, requested marker, template.
 req(len(parts)==6,'exact pair inventory');return tuple(parts[:5]),parts[5]
def pairs(ss):
 swap=[];same=[]
 for i,s in enumerate(ss):
  k,t=key(s)
  for v in ss[i+1:]:
   q,u=key(v)
   if k[:4]==q[:4] and k[4]!=q[4] and t==u:swap.append((s.source_id,v.source_id))
   if k==q and t!=u:same.append((s.source_id,v.source_id))
 return swap,same
def measure(X,ss):
 swap,same=pairs(ss);sc=[cos(X[a].astype(float),X[b].astype(float))for a,b in swap];pc=[cos(X[a].astype(float),X[b].astype(float))for a,b in same]
 return dict(role_pairs=len(sc),separated=sum(v<TH for v in sc),same_pairs=len(pc),preserved=sum(v>=TH for v in pc),role_cos=sc,same_cos=pc,role_pair_ids=swap,same_pair_ids=same)
def transform(q,d,angle,mode):
 if angle==0:return q.copy()
 old=na.ANGLE;na.ANGLE=angle
 try:return na.transport(q,d,mode)[0]
 finally:na.ANGLE=old
def summarize(raw,atlas,ss,theta,mode):
 out={}
 for s in ss:
  q=raw[s.source_id]
  if theta==0:out[s.source_id]=q.copy();continue
  d,_=na.direction(atlas,s,'adaptive');out[s.source_id]=transform(q,d,theta,mode)
 return measure(out,ss)
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve())
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():req(time.monotonic()-start<1200 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  atlas,fit=na.make_atlas('A',seed=SEED)
  cal=calibrators();ah=[s for s in sp.sources('A')if s.split=='heldout'];bs=list(sp.sources('B'))
  ss=cal+ah+bs;req(len(ss)==48 and len({s.raw for s in ss})==48,'disjoint raw sources')
  rows=rn.freeze(core,ss);owner=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector)
  with a.out.open('x')as file:
   def emit(r):
    file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,owner=owner,W=w,fit=fit,grid=GRID,sources=[dict(key=s.source_id,raw=s.prompt,raw_sha=s.digest,split=s.split,phase=s.phase,template=s.template)for s in ss]))
   panels=rn.panel(core,rows,ids,nr,observe,GenerationCase,score_raw,'angle-stock','stock',atlas,ss,emit,guard)
   raw={}
   for k,z in panels.items():
    ee=[e for e in z['geometry']if e['stage']=='hmce_cleanup'and e['ordinal']==1];req(len(ee)==1,'first actual cleanup')
    raw[k]=unpack(ee[0]['raw'])
   sm={str(t):summarize(raw,atlas,cal,t,'adaptive')for t in GRID};sh={str(t):summarize(raw,atlas,cal,t,'sham')for t in GRID}
   base=sm['0.0'];eligible=[t for t in GRID if t>0 and sm[str(t)]['separated']>base['separated'] and sm[str(t)]['preserved']>=base['preserved']]
   selected=min(eligible,key=lambda t:(-(sm[str(t)]['separated']/max(1,sm[str(t)]['role_pairs'])+sm[str(t)]['preserved']/max(1,sm[str(t)]['same_pairs'])),t)) if eligible else 0.
   emit(dict(stage='calibration',selected=selected,status='qualified'if eligible else'abstain',adaptive=sm,sham=sh,threshold=TH))
   for name,set_ in [('held-A',ah),('new-B',bs)]:
    emit(dict(stage='detached_eval',split=name,stock=summarize(raw,atlas,set_,0,'adaptive'),fixed=summarize(raw,atlas,set_,.35,'adaptive'),fixed_sham=summarize(raw,atlas,set_,.35,'sham'),selected=summarize(raw,atlas,set_,selected,'adaptive'),selected_sham=summarize(raw,atlas,set_,selected,'sham')))
   # Actual native read confirmation on held A8, B8 source-held pairs, no train.
   heldids={x.source_id for x in ah+ [s for s in bs if s.split=='heldout']}
   hr=[r for r in rows if r['key']in heldids]
   for theta in sorted(set([.35]+([selected]if selected>0 else []))):
    for mode in ('adaptive','sham'):
     na.ANGLE=theta
     rn.panel(core,hr,ids,nr,observe,GenerationCase,score_raw,f'angle-{theta}-{mode}',mode,atlas,ss,emit,guard)
     req(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==w,'exact pristine owner preserved')
   emit(dict(stage='terminal',status='COMPLETE',train_ticks=0,owner=nr.digest(core),selected=selected,wall=time.monotonic()-start))
 finally:core.close()
if __name__=='__main__':main()
