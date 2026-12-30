"""Independent route replay and static prior-read displacement attribution for R3."""
import argparse,json,math,hashlib,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import local_history as r3

def require(c,m):
 if not c:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()

def summary(xs):
 if not xs:return {'n':0}
 a=np.asarray(xs);return {'n':len(a),'sum':float(a.sum()),'mean':float(a.mean()),'median':float(np.median(a))}

def audit_run(path,result,rows,routes,X,slices):
 a=np.load(path,allow_pickle=False);require(sha(path.read_bytes())==result['receipt_file_sha'],'R3 archive digest');source=a['source_index'];refs=a['causal_reference_step_source'];masks=a['shared_block_masks'];actual=a['actual_applied_norm'];angles=a['local_and_sham_angles'];norms=a['all_update_direction_norms'];labels=a['teacher_label'];hist={};groups=defaultdict(list);max_replay_error=0.;seed=result['seed'];ci=r3.ARMS.index('context_local');cs=r3.ARMS.index('context_angle_sham');ri=r3.ROLE;rn=r3.ARMS.index('role_norm_sham');rs=r3.ARMS.index('role_angle_sham');fi=r3.ARMS.index('fixed_role_local')
 for step,i in enumerate(source):
  i=int(i);require(rows[i]['split']=='fit','actual R3 FIT source');key=routes[i];ro,kind,co=r3.history_reference(hist,key);require(kind==a['role_ref_kind'][step],'role reference kind replay')
  for n,ref in enumerate((ro,co)):
   want=(-1,-1)if ref is None else ref;require(tuple(refs[step,n])==want,'reference step/source exact replay')
   if ref is not None:require(ref[0]<step and source[ref[0]]==ref[1] and rows[ref[1]]['split']=='fit','reference truly earlier FIT writer')
  xx=X[:,i,:];z=None if ro is None else X[ri,ro[1],:];y,mask=r3.local_direction(xx[ri],z,slices);require(mask==masks[step,0],'role local mask replay')
  ys=r3.angle_sham(xx[ri],y,seed,rows[i]['source_id'],step,'role');yn=xx[ri]*(np.linalg.norm(y)/np.linalg.norm(xx[ri]));
  zf=None if ro is None else X[fi,ro[1],:];yf,m=r3.local_direction(xx[fi],zf,slices);require(m==masks[step,1],'fixed local mask replay')
  zc=None if co is None else X[ci,co[1],:];yc,m=r3.local_direction(xx[ci],zc,slices);require(m==masks[step,2],'context local mask replay');ycs=r3.angle_sham(xx[ci],yc,seed,rows[i]['source_id'],step,'context')
  check_angle=np.array([r3.geom_angle(xx[ri],y),r3.geom_angle(xx[ri],ys),r3.geom_angle(xx[ci],yc),r3.geom_angle(xx[ci],ycs)]);max_replay_error=max(max_replay_error,float(np.max(abs(check_angle-angles[step]))))
  for arm,direction in ((ri,y),(rn,yn),(rs,ys),(fi,yf),(ci,yc),(cs,ycs)):
   max_replay_error=max(max_replay_error,abs(float(np.linalg.norm(direction))-float(norms[step,arm])))
  for ref,z0,candidates,policy in ((ro,z,((ri,y),(rn,yn),(rs,ys)),'role'),(co,zc,((ci,yc),(cs,ycs)),'context')):
   if ref is None:continue
   conflict='different_label'if labels[ref[0]]!=labels[step]else'same_label'
   for arm,direction in candidates:
    n=float(np.linalg.norm(direction));displacement=float(abs(z0@direction/n)*actual[step,arm])if n>1e-14 else 0.
    groups[(policy,'all',r3.ARMS[arm])].append(displacement);groups[(policy,conflict,r3.ARMS[arm])].append(displacement)
  hist[key]=(step,i)
 require(max_replay_error<=1e-12,'exact routing replay from actual source receipts')
 return {'route_replay_max_error':max_replay_error,'static_prior_read_displacement':{'/'.join(k):summary(v)for k,v in sorted(groups.items())},'geometry_hashes':{key:sha(a[key].tobytes())for key in ('source_index','causal_reference_step_source','role_ref_kind','shared_block_masks','local_and_sham_angles','all_update_direction_norms')}}

def main():
 p=argparse.ArgumentParser();p.add_argument('--r1',type=Path,nargs='+',required=True);p.add_argument('--r3',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();sources={}
 for root in a.r1:
  for rec in json.loads((root/'index.json').read_text())['worlds']:sources[f"{rec['seed']}-{rec['family']}"]=(root/rec['report']).parent
 results=[];t0=time.perf_counter()
 for root in a.r3:
  for item in json.loads((root/'index.json').read_text())['worlds']:
   index=root/item['path'];require(sha(index.read_bytes())==item['sha'],'R3 index digest');m=json.load(index.open());world=f"{m['seed']}-{m['family']}";report,rows,routes,X,perm,sgn,slices=r3.load_world(sources[world]);route_by_order={}
   for r in m['results']:
    rp=index.parent/r['path'];require(sha(rp.read_bytes())==r['sha'],'R3 report digest');d=json.load(rp.open());z=audit_run(rp.with_suffix('.npz'),d,rows,routes,X,slices);z.update(seed=m['seed'],family=m['family'],task=d['task'],order=d['order']);key=d['order'];h=z['geometry_hashes'];require(key not in route_by_order or route_by_order[key]==h,'teacher-label independence of actual route');route_by_order[key]=h;results.append(z)
   print(world,'route-label invariance exact',flush=True)
 a.out.write_text(json.dumps({'scope':'DETACHED static prior-read displacement, not held behavior','runs':len(results),'wall_s':time.perf_counter()-t0,'results':results},indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
