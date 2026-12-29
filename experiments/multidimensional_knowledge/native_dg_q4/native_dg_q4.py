#!/usr/bin/env python3
"""Q4 read-only native DG component: fresh entangled variable-support sensory worlds, no owner/training."""
import argparse,base64,collections,gzip,hashlib,itertools,json,math,os,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
REF="4aa429014f4a06ddc96b5140081389e98d477b6b"
RUNTIME="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"
PINS={
"ziwago/memory/hippocampus.py":"9060a939a546543c93a003db1d8f7f36d62513adcb98dcffcb9a904fb019055a",
"ziwago/config.py":"11407efc99cc01fb10a0f60cc7161448e99be9c5774f52a567de59c075bbda15",
"ziwago/core/sdr.py":"d34cfa74c7dd890925ec986fa1062536d20560cd510e5dbaf93abba725b3707b",
"ziwago/__init__.py":"dc5e22ba3a8e6783c1f9ee8fe83ad80275394f0dda1deec3aeeea5ad103bcd0a",
"ziwago/memory/__init__.py":"99ad8dd8cf56abb7f6e377d1c9174e5c5cd1627b42dbbd408692fec2b2e8f5c8",
"pyproject.toml":"cd0eebb92fb4978bd5ba334ee95ce02fb42a1d9441edd462d464eb3359c25553"}
SEEDS=(2711,2713,2719)
WORLDS=("structured","entangled")
METHODS=("observed","ridge_threshold","ridge_guard","sparse_threshold","nearest_template","shuffled_threshold")
ROUTES=("grid","direct_matched")
KINDS=("clean","drop1","replace1","insert1","drop2","B_loss")
TENSORS=("w_in_ec","grid_freq","grid_phase","w_ec_dg","dg_thresh","dg_usage","w_dg_ca3")
BUDGET=420.;RSS_CAP=1258291;GPU_CAP=512*1024**2;FLOOR=1572864;STREAM_CAP=512*1024**2
def require(v,m):
 if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(x).hexdigest()
def sha_file(p):
 h=hashlib.sha256()
 with Path(p).open("rb")as f:
  for z in iter(lambda:f.read(1<<20),b""):h.update(z)
 return h.hexdigest()
def digest_json(x):return sha(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
def available():
 with open("/proc/meminfo")as f:return int(next(x for x in f if x.startswith("MemAvailable:")).split()[1])
def support_indices(x):
 a=np.asarray(x);require(a.shape==(256,)and np.all((a==0)|(a==1)),"actual DG domain")
 s=tuple(map(int,np.flatnonzero(a)));require(len(s)==5,"exact five DG winners");return s
def ids(x):
 require(x.shape==(64,)and np.all((x==0)|(x==1)),"actual binary sensory observation")
 return tuple(map(int,np.flatnonzero(x)))
def vec(s):
 x=np.zeros(64,np.float32);x[list(s)]=1
 require(len(s)>0 and len(s)<=64,"nonempty sensory support")
 return x
def digest_seed(*s):
 return int.from_bytes(hashlib.sha256(repr(s).encode()).digest()[:8],"little")
def make_world(seed,world):
 rng=np.random.default_rng(digest_seed(seed,world,"source"));perm=rng.permutation(64)
 if world=="structured":
  A=[(i,10+i)for i in range(10)];B=[(20+i,)for i in range(10)]
  C=[(30+2*c,)+( (31+2*c,)if c%2 else ()) for c in range(4)]
 else:
  A=[(i,8+i)for i in range(8)]+[(24,25),(26,27)]
  # Independently mixed overlapping observed feature pool, varying no fixed private B pair.
  B=[(16+i,8+int(rng.integers(8)))if rng.random()<.7 else(16+i,)for i in range(8)]+[(28,),(29,)]
  C=[(30+2*c,)+( (31+2*c,)if rng.random()<.65 else ())for c in range(4)]
 def code(i):
  a,b,c=i;aux=()if world=="structured"else(38+(a+b+c)%6,)
  return tuple(sorted(set(int(perm[j])for j in A[a]+B[b]+C[c]+aux)))
 def blong(i):
  a,b,c=i;aux=()if world=="structured"else(38+(a+b+c)%6,)
  return tuple(sorted(set(int(perm[j])for j in B[b])-set(int(perm[j])for j in A[a]+C[c]+aux)))
 return code,blong,{"permutation":perm.tolist(),"A":A,"B":B,"C":C,"noise_train":perm[44:50].tolist(),"noise_eval":perm[50:57].tolist(),"noise_cal":perm[57:64].tolist()}
def panels():
 tr=[(a,(a+o)%8,c)for o in range(4)for a in range(8)for c in(0,1)]
 known=[(a,a,a%2)for a in range(8)]
 held=[(a,(a+o)%8,c)for o in(4,5)for a in range(8)for c in(0,1)]
 new_context=[(a,(a+4)%8,2+a%2)for a in range(8)]
 novel=[(8+a%2,a,a%2)for a in range(8)]+[(a,8+a%2,(a+1)%2)for a in range(8)]
 cal=[(a,(a+o)%8,c)for o in(6,7)for a in range(8)for c in(0,1)]
 require(len(set(tr))==64 and len(set(held))==32 and len(set(novel))==16,"fixed panels")
 require(not set(tr)&set(held+new_context+novel+cal),"independent identity-context partition")
 return tr,{"known":known,"held":held,"new_context":new_context,"novel":novel},cal
def observation(seed,world,i,kind,split,code,blong,geometry):
 y=code(i);s=set(y);rng=np.random.default_rng(digest_seed(seed,world,split,i,kind,"corrupt"))
 if kind=="B_loss":s-=set(blong(i))
 elif kind in ("drop1","drop2","replace1"):
  n=2 if kind=="drop2"else 1;s-=set(map(int,rng.choice(sorted(s),size=n,replace=False)))
 if kind in ("insert1","replace1"):s.add(int(rng.choice(geometry["noise_"+split])))
 require(len(s)>0,"no empty source")
 return vec(tuple(sorted(s)))
def fit(pairs):
 X=np.asarray([x for x,y in pairs],np.float64);Y=np.asarray([y for x,y in pairs],np.float64);Z=np.c_[X,np.ones(len(X))]
 W=np.linalg.solve(Z.T@Z+np.eye(65),Z.T@Y)
 denom=X.sum(0);count=X.T@Y;P=np.divide(count,denom[:,None],out=np.zeros_like(count),where=denom[:,None]>0)
 # Input evidence counts include corruption; clean support witness separate.
 yn=Y.sum(0)
 require(np.isfinite(W).all()and np.isfinite(P).all(),"finite fit")
 return W,P,denom,yn
def correction(f,x,method,templates):
 if method=="observed":return x.copy(),"observed",float(x.sum()),0
 if method=="nearest_template":
  ds=np.asarray([np.abs(x-y).sum()for y in templates]);ix=np.flatnonzero(ds==ds.min())
  return (templates[int(ix[0])].copy(),"template_copy",float(templates[int(ix[0])].sum()),0)if len(ix)==1 else(x.copy(),"ambiguous_template_abstain",float(x.sum()),0)
 W,P,denom,yn=f;active=ids(x);unknown=sum(yn[i]==0 and denom[i]==0 for i in active)
 if method=="sparse_threshold":
  good=[i for i in active if denom[i]>0];scores=P[good].mean(0)if good else np.zeros(64)
 else:scores=np.r_[x,1.]@W
 require(np.isfinite(scores).all(),"actual finite scores")
 # Variable cardinality; no target K, no forced ranking, stable threshold band.
 eligible=(scores>.55);near=np.any((scores>=.45)&(scores<=.55));pred_count=float(np.clip(scores,0,1).sum())
 if method=="ridge_guard"and unknown:return x.copy(),"OOV_abstain",pred_count,unknown
 if near:return x.copy(),"boundary_abstain",pred_count,unknown
 if not eligible.any():return x.copy(),"empty_abstain",pred_count,unknown
 if method=="ridge_guard"and abs(pred_count-int(eligible.sum()))>.75:return x.copy(),"cardinality_abstain",pred_count,unknown
 return eligible.astype(np.float32),"corrected",pred_count,unknown
def nearest(x,book):
 sx=set(ids(x));r=sorted((len(sx^set(v))/max(1,len(sx|set(v))),k)for k,v in book.items())
 if abs(r[0][0]-r[1][0])<1e-12:return None,0.
 return r[0][1],(1-r[0][0])*(r[1][0]-r[0][0])
def k(i):return ":".join(map(str,i))
def corpus(seed,world):
 code,blong,g=make_world(seed,world);tr,groups,cal=panels();clean={i:vec(code(i))for i in tr};templates=list(clean.values())
 pairs=[(observation(seed,world,i,z,"train",code,blong,g),clean[i])for i in tr for z in KINDS]
 neg=[(x,pairs[((j//len(KINDS)+1)*len(KINDS))%len(pairs)][1])for j,(x,y)in enumerate(pairs)]
 fittrue=fit(pairs);fitneg=fit(neg);book={k(i):code(i)for i in tr}
 def corr(x,m):return correction(fitneg if m=="shuffled_threshold"else fittrue,x,m,templates)
 calibration={}
 for m in METHODS:
  vals=[nearest(corr(observation(seed,world,i,z,"cal",code,blong,g),m)[0],book)[1]for i in cal for z in KINDS[1:]]
  calibration[m]=float(np.sort(vals)[math.ceil(.9*(len(vals)+1))-1])
 return code,blong,g,tr,groups,cal,pairs,fittrue,fitneg,book,corr,calibration
def selftest():
 rep=[]
 for seed in SEEDS:
  for world in WORLDS:
   code,blong,g,tr,groups,cal,pairs,f,neg,book,corr,thr=corpus(seed,world)
   require(len(pairs)==384 and len(groups["held"])==32,"fixed inventory")
   trainraw={ids(x)for x,y in pairs};traininsert={ids(x)for j,(x,y)in enumerate(pairs)if KINDS[j%len(KINDS)]in("insert1","replace1")}
   testinsert={ids(observation(seed,world,i,z,"eval",code,blong,g))for group in groups.values()for i in group for z in("insert1","replace1")}
   require(not traininsert&testinsert,"disjoint insertion corruption bytes")
   card={len(code(i))for i in tr+sum(groups.values(),[])};require(len(card)>1,"variable raw cardinality")
   for m in METHODS:
    x=observation(seed,world,groups["novel"][0],"clean","eval",code,blong,g);z,why,pn,unk=corr(x,m);require(len(ids(z))>0,"finite variable output")
   # Novel observed private bits are outside train-supported source and nuisance geometry.
   x=vec(code(groups["novel"][0]));z,why,_,unk=corr(x,"ridge_guard");require(unk>0 and why=="OOV_abstain"and np.array_equal(x,z),"unknown preservation")
   rep.append([seed,world,sorted(card),len(trainraw),len(testinsert)])
 # Exact score boundary abstains without choosing a winner.
 W=np.zeros((65,64));P=np.zeros((64,64));d=np.ones(64);W[-1,0]=.5;x=vec((1,2))
 require(correction((W,P,d,d),x,"ridge_threshold",[x])[1]=="boundary_abstain","tie no forced choice")
 return {"selftest":"PASS","worlds":rep,"native_executed":False}
def source_check(repo):
 require(repo.is_dir(),"source directory")
 for p,want in PINS.items():
  require((repo/p).is_file()and sha((repo/p).read_bytes())==want,"source mismatch "+p)
 git=None
 if (repo/".git").exists():
  git=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True,timeout=10).strip()
  require(git==REF,"actual git commit mismatch")
  require(not subprocess.check_output(["git","-C",str(repo),"status","--porcelain","--untracked-files=no"],text=True,timeout=10).strip(),"tracked source changed")
 sys.path.insert(0,str(repo))
 import torch
 torch.set_default_dtype(torch.float32);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 import ziwago
 from ziwago.config import HippocampusCfg
 from ziwago.memory import hippocampus
 from ziwago.organism.trainer_handoff import runtime_source_sha256
 require(Path(ziwago.__file__).resolve()==(repo/"ziwago/__init__.py").resolve(),"package path")
 require(Path(hippocampus.__file__).resolve()==(repo/"ziwago/memory/hippocampus.py").resolve(),"native source module path")
 require(runtime_source_sha256()==RUNTIME,"complete actual runtime aggregate")
 cfg=HippocampusCfg();require((cfg.n_ec,cfg.n_dg,cfg.n_ca3,cfg.dg_sparsity)==(64,256,128,.02),"native configuration")
 return torch,hippocampus.Hippocampus,HippocampusCfg,{"reference_commit":REF,"observed_git_commit":git,"runtime":RUNTIME,"file_sha256":PINS}
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--selftest",action="store_true");ap.add_argument("--verify-only",action="store_true");ap.add_argument("--repo",type=Path);ap.add_argument("--out",type=Path);ap.add_argument("--devices",choices=("cpu","cpu,cuda"),default="cpu");a=ap.parse_args()
 print(json.dumps(selftest(),sort_keys=True),flush=True)
 if a.selftest:require(not a.verify_only and a.repo is None and a.out is None,"separate selftest");return
 require(a.repo is not None,"exact source required");start=time.monotonic();torch,H,C,source=source_check(a.repo.resolve())
 torch.set_float32_matmul_precision("highest");torch.backends.cuda.matmul.allow_tf32=False;devices=a.devices.split(",");require("cuda"not in devices or torch.cuda.is_available(),"requested CUDA absent")
 meta={"source":source,"seeds":SEEDS,"worlds":WORLDS,"methods":METHODS,"routes":ROUTES,"corruptions":KINDS,"variable_raw_cardinality":True,"no_parameter_selection":True,"torch":torch.__version__,"numpy":np.__version__,"devices":devices,"tf32_actual":torch.backends.cuda.matmul.allow_tf32}
 if "cuda"in devices:meta["cuda_name"]=torch.cuda.get_device_name(0)
 print(json.dumps(meta,sort_keys=True),flush=True)
 if a.verify_only:require(a.out is None,"no output verify-only");return
 require(a.out is not None and not a.out.exists()and available()>=5033165,"unique output/start memory");a.out.mkdir()
 minavail=available();rows=0;written=0;summary=[];cpu_records={}
 def guard(device):
  nonlocal minavail
  minavail=min(minavail,available());require(time.monotonic()-start<BUDGET,"wall cap")
  require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=RSS_CAP and minavail>=FLOOR,"CPU memory cap")
  if device=="cuda":require(torch.cuda.max_memory_allocated()<=GPU_CAP,"GPU cap")
 def packed(t):
  require(bool(torch.isfinite(t).all()),"finite actual tensor");v=t.detach().cpu().contiguous();b=v.numpy().tobytes()
  return {"shape":list(v.shape),"dtype":str(v.dtype),"sha256":sha(b),"b64":base64.b64encode(b).decode()}
 def pin(h):
  return {"tensors":{name:sha(v.detach().cpu().contiguous().numpy().tobytes())for name,v in sorted(vars(h).items())if isinstance(v,torch.Tensor)},"rng":sha(h._rng.get_state().numpy().tobytes()),"tick":h.tick_n,"n_stored":h.n_stored,"episodes":len(h.episodes),"prev":h._prev_ca3_act is None,"sleep_cycles":h.sleep_cycles}
 def cap(h,device,x,route,ref_norm=None):
  guard(device);raw=torch.from_numpy(x).reshape(1,64).to(device)
  with torch.no_grad():
   grid=h.encode_ec(raw,ach=1.)*.8;rms=raw.pow(2).mean(-1,keepdim=True).sqrt().clamp(min=1e-6);pre=(raw/rms)@h.w_in_ec.t()
   require(torch.equal(grid,torch.cos(h.grid_freq*pre+h.grid_phase)*.8),"actual grid parity")
   norm=grid.norm()if ref_norm is None else ref_norm;ec=grid if route=="grid"else raw
   if route!="grid"or ref_norm is not None:ec=ec*(norm/ec.norm())
   require(abs(float(ec.norm()-norm))<=1e-5,"matched observed EC energy")
   dg=h.dg_code(ec,track_usage=False);drive=ec@h.w_ec_dg.t()-h.dg_thresh.unsqueeze(0)
   ix=drive.topk(5,dim=1).indices;mirror=torch.zeros_like(drive);mirror.scatter_(1,ix,1.)
   require(torch.equal(dg,mirror),"actual DG mirror");s=support_indices(dg.detach().cpu().numpy()[0])
   vv,ii=dg.topk(5,dim=-1);out=h.dg_to_ca3_sparse(dg);require(torch.equal(out,(h.w_dg_ca3[:,ii]*vv.unsqueeze(0)).sum(dim=-1).movedim(0,-1)),"actual projection mirror")
   a6=drive.topk(6,dim=1).values;margin=float(a6[0,4]-a6[0,5])
  return {"raw":packed(raw),"actual_grid":packed(grid),"ec":packed(ec),"drive":packed(drive),"dg":s,"projection":packed(out),"margin5_6":margin,"reference_ec_norm":float(norm)},out.detach().cpu().numpy().copy(),norm
 with gzip.open(a.out/"actual.jsonl.gz","xt",compresslevel=3,encoding="utf-8")as f:
  def emit(r):
   nonlocal rows,written
   l=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";written+=len(l.encode());require(written<=STREAM_CAP,"raw storage cap");f.write(l);rows+=1
  try:
   emit({"stage":"start","meta":meta})
   for seed in SEEDS:
    cpu_initial=None
    for world in WORLDS:
     code,blong,g,tr,groups,cal,pairs,fittrue,fitneg,book,corr,calibration=corpus(seed,world);trainraw={ids(x)for x,y in pairs}
     fp=sha(b"".join(x.tobytes()+y.tobytes()for x,y in pairs)+b"".join(z.tobytes()for z in fittrue+fitneg))
     emit({"stage":"fit","seed":seed,"world":world,"geometry":g,"fit_sha":fp,"train_pairs":[[ids(x),ids(y)]for x,y in pairs],"calibration":calibration,"panel_sha":digest_json(groups)})
     # Corrections precomputed from observation only, never clean eval target or native result.
     cache={}
     for group,ii in groups.items():
      for i in ii:
       for kind in KINDS:
        x=observation(seed,world,i,kind,"eval",code,blong,g)
        for method in METHODS:cache[i,kind,method]=corr(x,method)
     for device in devices:
      guard(device);h=H(C(),seed=seed);init=pin(h)
      if cpu_initial is None:cpu_initial=init
      else:require(cpu_initial==init,"fresh exact CPU component across route/world")
      if device=="cuda":
       torch.cuda.reset_peak_memory_stats()
       for name in TENSORS:setattr(h,name,getattr(h,name).to(device))
       require(pin(h)==init,"exact initial transfer")
      before=pin(h);counts=collections.defaultdict(lambda:[0]*13);rawconf=collections.defaultdict(set);cleanalias=collections.defaultdict(set);parity=collections.Counter();maxdiff=0.;reasons=collections.Counter()
      def observe(x,route,i,kind,method,norm):
       nonlocal maxdiff
       r,p,gn=cap(h,device,x,route,norm);key=(seed,world,route,k(i),kind,method)
       if device=="cpu":cpu_records[key]=(tuple(r["dg"]),p)
       else:
        z,prior=cpu_records.pop(key);parity["n"]+=1;parity["same"]+=int(z==tuple(r["dg"]));maxdiff=max(maxdiff,float(np.max(np.abs(p-prior))))
       return r,p,gn
      for group,ii in groups.items():
       for i in ii:
        y=vec(code(i));tar={}
        for route in ROUTES:
         r,p,gn=observe(y,route,i,"target","target",None);tar[route]=(r,p);cleanalias[route,tuple(r["dg"])].add(k(i));emit({"stage":"target","seed":seed,"world":world,"device":device,"route":route,"id":k(i),"group":group,"actual":r})
        for kind in KINDS:
         x=observation(seed,world,i,kind,"eval",code,blong,g);obs=ids(x);overlap=obs in trainraw
         if group!="known":rawconf[obs].add(ids(y))
         for route in ROUTES:
          norm=None;clean_rec,clean_p=tar[route]
          for method in METHODS:
           z,why,pred_count,unk=cache[i,kind,method];r,p,gn=observe(z,route,i,kind,method,norm)
           if method=="observed":norm=gn
           rawexact=np.array_equal(z,y);dgexact=tuple(r["dg"])==tuple(clean_rec["dg"])
           if dgexact:require(np.array_equal(p,clean_p),"equal actual DG projection")
           win,conf=nearest(z,book);accept=win is not None and conf>calibration[method]
           v=counts[group,kind,route,method];vv=[1,int(rawexact),int(dgexact),len(set(ids(z))&set(ids(y))),int(accept and win==k(i)),int(accept and group!="known"),int(why.endswith("abstain")),int(overlap),int(rawexact and not overlap),len(set(ids(y))-set(ids(z))),len(set(ids(z))-set(ids(y))),len(ids(z)),int(rawexact and dgexact and not overlap)]
           for j,t in enumerate(vv):v[j]+=t
           reasons[group,kind,method,why]+=1
           emit({"stage":"eval","seed":seed,"world":world,"device":device,"route":route,"id":k(i),"group":group,"kind":kind,"method":method,"observed_raw":obs,"train_raw_overlap":overlap,"actual":r,"raw_exact":rawexact,"dg_exact":dgexact,"projection_l2":float(np.linalg.norm(p-clean_p)),"reason":why,"estimated_count":pred_count,"unknown_cells":int(unk),"identity":{"winner":win,"confidence":conf,"accept":accept}})
      require(pin(h)==before,"read-only direct component state changed")
      signals={}
      for route in ROUTES:
       for method in("ridge_threshold","ridge_guard"):
        def total(group,method,field,kinds):return sum(counts[group,z,route,method][field]for z in kinds)
        eligible=KINDS[1:];held=total("held",method,2,eligible);base=total("held","observed",2,eligible);neg=total("held","shuffled_threshold",2,eligible);copy=total("held","nearest_template",2,eligible)
        clean_ok=all(total(g,method,1,("clean",))==total(g,method,0,("clean",))and total(g,method,2,("clean",))==total(g,method,0,("clean",))for g in groups)
        false_ok=all(total(g,method,5,eligible)<=total(g,"observed",5,eligible)for g in groups if g!="known")
        raw_new=total("held",method,8,eligible);joint_new=total("held",method,12,eligible);raw_controls=max(total("held",m,8,eligible)for m in("observed","shuffled_threshold","nearest_template"));known_ok=total("known",method,4,eligible)>=total("known","observed",4,eligible);gate=raw_new>raw_controls and joint_new>0 and held>max(base,neg,copy)and clean_ok and false_ok and known_ok
        signals[route+"|"+method]={"held_raw_exact_disjoint":raw_new,"held_raw_dg_joint_exact_disjoint":joint_new,"held_raw_control_max":raw_controls,"known_source_accepts_no_worse":known_ok,"held_dg_exact":held,"observed":base,"shuffled":neg,"template_copy":copy,"clean_all_groups_preserved":clean_ok,"false_source_accepts_no_worse":false_ok,"gate":"PASS"if gate else"NOT_ACCEPTED"}
      res={"stage":"terminal_component","seed":seed,"world":world,"device":device,"component_exact":True,"fit_sha":fp,"counts":{"|".join(z):v for z,v in counts.items()},"reasons":{"|".join(z):v for z,v in reasons.items()},"unknown_raw_conflicts":sum(len(v)>1 for v in rawconf.values()),"clean_dg_alias_groups":{route:sum(len(v)>1 for (q,s),v in cleanalias.items()if q==route)for route in ROUTES},"paired_cpu":dict(parity),"max_projection_abs":maxdiff,"detached_signal":signals};emit(res);summary.append(res);del h
      if device=="cuda":torch.cuda.synchronize();torch.cuda.empty_cache()
     if "cuda"in devices:require(not cpu_records,"complete paired actual receipts")
     else:cpu_records.clear()
   require(len(summary)==len(SEEDS)*len(WORLDS)*len(devices),"complete component inventory")
   emit({"stage":"terminal","status":"PASS","components":len(summary),"rows_before_terminal":rows,"wall_seconds":time.monotonic()-start,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"min_available_kib":minavail})
  except BaseException as e:
   emit({"stage":"terminal","status":"FAIL","error_type":type(e).__name__,"error":str(e),"rows_before_terminal":rows});raise
 (a.out/"summary.json").write_text(json.dumps({"meta":meta,"components":summary,"raw_sha256":sha_file(a.out/"actual.jsonl.gz")},sort_keys=True,allow_nan=False))
 print(json.dumps({"status":"PASS","rows":rows,"raw_sha256":sha_file(a.out/"actual.jsonl.gz")},sort_keys=True),flush=True)
if __name__=="__main__":main()
