#!/usr/bin/env python3
"""Q3 read-only native DG component: observed sensory denoising before native encoding; no owner/training."""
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
SEEDS=(2683,2687,2689,2693)
METHODS=("observed","sparse","ridge","nearest_template","shuffled")
ROUTES=("grid","direct_matched")
KINDS=("clean","c0","c1","c2","c3","c4")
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
def partitions():
 train=[(a,(a+o)%8)for o in range(4)for a in range(8)]
 held=[(a,(a+o)%8)for o in(4,5)for a in range(8)]
 cal=[(a,(a+o)%8)for o in(6,7)for a in range(8)]
 require(len(set(train+held+cal))==64,"fixed source identity split")
 return train,held,cal
def raw_support(i,ctx):
 a,b=i
 # Context is an observed independent nuisance, not assigned from identity.
 return (24+ctx,28+ctx,a,8+a,16+b)
def raw_stim(i,ctx,kind,split):
 p=raw_support(i,ctx);x=np.zeros(64,np.float32);x[list(p)]=1.
 if kind!="clean":
  j=int(kind[1:]);base={"train":32,"eval":42,"cal":52}[split]
  x[p[j]]=0.;x[base+j]=1.
 require(np.count_nonzero(x)==5,"known fixture exact five sensory cells")
 return x
def ids(x):
 require(x.shape==(64,) and np.all((x==0)|(x==1)),"actual raw binary domain")
 return tuple(map(int,np.flatnonzero(x)))
def fit(pairs):
 require(len(pairs)>0,"observed pairs required")
 X=np.array([x for x,y in pairs],np.float64);Y=np.array([y for x,y in pairs],np.float64)
 count=X.T@Y;n=X.sum(0);p=np.divide(count,n[:,None],out=np.zeros_like(count),where=n[:,None]>0)
 # raw sparse support conditional, 8 most reliable observed cooccurrences per row; ties stable.
 sparse=np.zeros_like(p)
 for i in np.flatnonzero(n):
  ix=np.argsort(-p[i],kind="stable")[:8];sparse[i,ix]=p[i,ix]
 Z=np.column_stack([X,np.ones(len(X))]);ridge=np.linalg.solve(Z.T@Z+np.eye(65),Z.T@Y)
 require(np.isfinite(ridge).all(),"finite fitted sensory law")
 return sparse,n,ridge
def predict(model,x,method,templates):
 if method=="observed":return x.copy()
 if method=="nearest_template":
  ds=np.array([np.sum(np.abs(x-t))for t in templates])
  # Explicit copying baseline; conservative tie abstention.
  ix=np.flatnonzero(ds==ds.min());return templates[int(ix[0])].copy()if len(ix)==1 else x.copy()
 p,n,ridge=model
 if method in ("sparse","shuffled"):
  score=np.zeros(64,np.float64)
  for i in ids(x):
   if not n[i]:score[i]+=.5;continue
   score[i]+=p[i,i];score+=.25*p[i];score[i]-=.25*p[i,i]
 elif method=="ridge":score=np.r_[x,1.]@ridge
 else:raise ValueError(method)
 require(np.isfinite(score).all(),"finite prediction")
 y=np.zeros(64,np.float32);y[np.argsort(-score,kind="stable")[:5]]=1.
 return y
def nearest(x,book):
 sx=set(ids(x));r=sorted((len(sx^set(ids(v))),k)for k,v in book.items())
 if r[0][0]==r[1][0]:return None,0.
 return r[0][1],(1-r[0][0]/10.)*((r[1][0]-r[0][0])/10.)
def selftest():
 train,held,cal=partitions()
 tr={(i,c,k):raw_stim(i,c,k,"train")for i in train for c in(0,1,2,3)for k in KINDS}
 ev=[raw_stim(i,c,k,"eval")for i in train+held for c in(0,1,2,3)for k in KINDS[1:]]
 ca=[raw_stim(i,c,k,"cal")for i in cal for c in(0,1,2,3)for k in("c2","c3","c4")]
 h=lambda v:{sha(x.tobytes())for x in v}
 require(not h(tr.values())&h(ev)and not h(tr.values())&h(ca)and not h(ev)&h(ca),"disjoint observed corrupted raw bytes")
 pairs=[(x,tr[i,c,"clean"])for (i,c,k),x in tr.items()]
 m=fit(pairs);templates=[tr[i,c,"clean"]for i in train for c in(0,1,2,3)]
 for method in METHODS:
  for x in ev[:8]:require(len(ids(predict(m,x,method,templates)))==5,"finite exact cardinality")
 require(nearest(templates[0],{"x":templates[0],"y":templates[0]})==(None,0.),"ambiguous identity abstains")
 # B-only corruption yields actual indistinguishable cues for different targets.
 x=raw_stim(held[0],0,"c4","eval");require(any(np.array_equal(x,raw_stim(j,0,"c4","eval"))and j!=held[0]for j in held),"nonredundant B-loss collision")
 return {"selftest":"PASS","native_executed":False,"train_pairs":len(pairs),"held_queries":len(held)*4*5,"cal_queries":len(ca),"disjoint_raw":True}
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
 torch.set_float32_matmul_precision("highest");torch.backends.cuda.matmul.allow_tf32=False
 devices=a.devices.split(",");require("cuda"not in devices or torch.cuda.is_available(),"requested CUDA absent")
 meta={"source":source,"seeds":SEEDS,"methods":METHODS,"routes":ROUTES,"contexts":[0,1,2,3],"known_raw_sparsity":5,"no_parameter_selection":True,"torch":torch.__version__,"numpy":np.__version__,"devices":devices,"tf32_actual":torch.backends.cuda.matmul.allow_tf32}
 if "cuda"in devices:meta["cuda_name"]=torch.cuda.get_device_name(0)
 print(json.dumps(meta,sort_keys=True),flush=True)
 if a.verify_only:require(a.out is None,"no output verify-only");return
 require(a.out is not None and not a.out.exists()and available()>=5033165,"unique output/start memory");a.out.mkdir()
 train,held,cal=partitions();train_clean={(i,c):raw_stim(i,c,"clean","train")for i in train for c in range(4)}
 pairs=[(raw_stim(i,c,k,"train"),y)for (i,c),y in train_clean.items()for k in KINDS]
 neg=[(x,pairs[((j//6+1)*6)%len(pairs)][1])for j,(x,y)in enumerate(pairs)]
 model=fit(pairs);shuffled=fit(neg);templates=list(train_clean.values())
 # Hash exact raw training inputs/observed targets and fit. Held targets not available to model.
 fit_pin=sha(b"".join(x.tobytes()+y.tobytes()for x,y in pairs)+b"".join(z.tobytes()for z in model+shuffled))
 book={str(i)+":"+str(c):v for (i,c),v in train_clean.items()}
 def k(i,c):return str(i)+":"+str(c)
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
  guard(device)
  raw=torch.from_numpy(x).reshape(1,64).to(device)
  with torch.no_grad():
   grid=h.encode_ec(raw,ach=1.)*.8
   rms=raw.pow(2).mean(-1,keepdim=True).sqrt().clamp(min=1e-6);pre=(raw/rms)@h.w_in_ec.t()
   require(torch.equal(grid,torch.cos(h.grid_freq*pre+h.grid_phase)*.8),"actual grid parity")
   norm=grid.norm()if ref_norm is None else ref_norm
   ec=grid if route=="grid" else raw
   if route!="grid"or ref_norm is not None:ec=ec*(norm/ec.norm())
   require(abs(float(ec.norm()-norm))<=1e-5,"matched baseline EC energy")
   dg=h.dg_code(ec,track_usage=False);drive=ec@h.w_ec_dg.t()-h.dg_thresh.unsqueeze(0)
   ix=drive.topk(5,dim=1).indices;mirror=torch.zeros_like(drive);mirror.scatter_(1,ix,1.)
   require(torch.equal(dg,mirror),"native DG mirror");s=support_indices(dg.detach().cpu().numpy()[0])
   vv,ii=dg.topk(5,dim=-1);out=h.dg_to_ca3_sparse(dg);require(torch.equal(out,(h.w_dg_ca3[:,ii]*vv.unsqueeze(0)).sum(dim=-1).movedim(0,-1)),"native projection mirror")
   a6=drive.topk(6,dim=1).values;margin=float(a6[0,4]-a6[0,5])
  return {"raw":packed(raw),"actual_grid":packed(grid),"ec":packed(ec),"drive":packed(drive),"dg":s,"projection":packed(out),"margin5_6":margin,"reference_ec_norm":float(norm)},out.detach().cpu().numpy().copy(),norm
 correction_cache={}
 def corr(x,method):
  key=(x.tobytes(),method)
  if key not in correction_cache:correction_cache[key]=predict(shuffled if method=="shuffled"else model,x,method,templates)
  return correction_cache[key].copy()
 # Unknown identity calibration only raw train-book, not DG targets; record all route-independent decisions.
 calibration={}
 for method in METHODS:
  v=[nearest(corr(raw_stim(i,c,z,"cal"),method),book)[1]for i in cal for c in range(4)for z in("c2","c3","c4")]
  calibration[method]=float(np.sort(v)[math.ceil(.9*(len(v)+1))-1])
 with gzip.open(a.out/"actual.jsonl.gz","xt",compresslevel=3,encoding="utf-8")as f:
  def emit(r):
   nonlocal rows,written
   l=json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";written+=len(l.encode());require(written<=STREAM_CAP,"raw storage cap");f.write(l);rows+=1
  try:
   emit({"stage":"start","meta":meta,"fit_sha":fit_pin,"train_raw_pairs":[[ids(x),ids(y)]for x,y in pairs],"calibration":calibration})
   for seed in SEEDS:
    cpu_initial=None
    for device in devices:
     guard(device);h=H(C(),seed=seed);init=pin(h)
     if cpu_initial is None:cpu_initial=init
     else:require(cpu_initial==init,"fresh exact CPU component")
     if device=="cuda":
      torch.cuda.reset_peak_memory_stats()
      for name in TENSORS:setattr(h,name,getattr(h,name).to(device))
      require(pin(h)==init,"exact initial transfer")
     before=pin(h);counts=collections.defaultdict(lambda:[0]*9);aliases=collections.defaultdict(set);cleanalias=collections.defaultdict(set);parity=collections.Counter();maxdiff=0.
     def observe(x,route,i,c,kind,method,norm):
      nonlocal maxdiff
      rec,out,gn=cap(h,device,x,route,norm);key=(seed,route,k(i,c),kind,method)
      if device=="cpu":cpu_records[key]=(tuple(rec["dg"]),out)
      else:
       s,p=cpu_records.pop(key);parity["n"]+=1;parity["same"]+=int(s==tuple(rec["dg"]));maxdiff=max(maxdiff,float(np.max(np.abs(p-out))))
      return rec,out,gn
     for i in train+held:
      group="train"if i in train else"held"
      for c in range(4):
       y=raw_stim(i,c,"clean","eval")
       target={}
       for route in ROUTES:
        r,p,gn=observe(y,route,i,c,"target","target",None);target[route]=(r,p)
        cleanalias[route,tuple(r["dg"])].add(k(i,c));emit({"stage":"target","seed":seed,"device":device,"route":route,"id":k(i,c),"group":group,"actual":r})
       for kind in KINDS:
        x=raw_stim(i,c,kind,"eval")
        if group=="held":aliases[ids(x)].add(ids(y))
        for route in ROUTES:
         norm=None;clean_rec,clean_p=target[route]
         for method in METHODS:
          z=corr(x,method);r,p,gn=observe(z,route,i,c,kind,method,norm)
          if method=="observed":norm=gn
          raw_exact=np.array_equal(z,y);dg_exact=tuple(r["dg"])==tuple(clean_rec["dg"])
          if dg_exact:require(np.array_equal(p,clean_p),"equal actual DG projection")
          win,conf=nearest(z,book);accept=win is not None and conf>calibration[method]
          v=counts[group,kind,route,method];v[0]+=1;v[1]+=int(raw_exact);v[2]+=int(dg_exact);v[3]+=len(set(r["dg"])&set(clean_rec["dg"]));v[4]+=int(accept and win==k(i,c));v[5]+=int(accept and group=="held");v[6]+=int(kind=="clean"and raw_exact);v[7]+=int(kind=="clean"and dg_exact);v[8]+=int(raw_exact and not accept and group=="held")
          emit({"stage":"eval","seed":seed,"device":device,"route":route,"id":k(i,c),"group":group,"kind":kind,"method":method,"observed_raw":ids(x),"actual":r,"raw_exact":raw_exact,"dg_exact":dg_exact,"projection_l2":float(np.linalg.norm(p-clean_p)),"identity":{"winner":win,"confidence":conf,"accept":accept}})
     require(pin(h)==before,"read-only direct component state changed")
     signals={}
     for route in ROUTES:
      def total(group,method,field,kinds):return sum(counts[group,z,route,method][field]for z in kinds)
      for method in ("sparse","ridge"):
       exact=total("held",method,2,KINDS[1:]);raw=total("held",method,1,KINDS[1:])
       baseline=total("held","observed",2,KINDS[1:]);negbase=total("held","shuffled",2,KINDS[1:]);copybase=total("held","nearest_template",2,KINDS[1:])
       clean_ok=all(total(g,method,1,("clean",))==total(g,method,0,("clean",))and total(g,method,2,("clean",))==total(g,method,0,("clean",))for g in ("train","held"))
       unknown_ok=total("held",method,5,KINDS[1:])<=total("held","observed",5,KINDS[1:])
       signals[route+"|"+method]={"held_raw_exact":raw,"held_dg_exact":exact,"direct":baseline,"shuffled":negbase,"template_copy":copybase,"clean_preserved":clean_ok,"unknown_no_worse":unknown_ok,"gate":"PASS"if raw>0 and exact>max(baseline,negbase,copybase)and clean_ok and unknown_ok else"NOT_ACCEPTED"}
     r={"stage":"terminal_component","seed":seed,"device":device,"component_exact":True,"counts":{"|".join(z):v for z,v in counts.items()},"held_raw_conflicts":sum(len(v)>1 for v in aliases.values()),"clean_dg_alias_groups":{route:sum(len(v)>1 for (q,s),v in cleanalias.items()if q==route)for route in ROUTES},"paired_cpu":dict(parity),"max_projection_abs":maxdiff,"detached_signal":signals};emit(r);summary.append(r);del h
     if device=="cuda":torch.cuda.synchronize();torch.cuda.empty_cache()
    if "cuda"in devices:require(not cpu_records,"complete paired actual receipts")
    else:cpu_records.clear()
   require(len(summary)==len(SEEDS)*len(devices),"complete component inventory")
   emit({"stage":"terminal","status":"PASS","components":len(summary),"rows_before_terminal":rows,"wall_seconds":time.monotonic()-start,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"min_available_kib":minavail})
  except BaseException as e:
   emit({"stage":"terminal","status":"FAIL","error_type":type(e).__name__,"error":str(e),"rows_before_terminal":rows});raise
 (a.out/"summary.json").write_text(json.dumps({"meta":meta,"fit_sha":fit_pin,"components":summary,"raw_sha256":sha_file(a.out/"actual.jsonl.gz")},sort_keys=True,allow_nan=False))
 print(json.dumps({"status":"PASS","rows":rows,"raw_sha256":sha_file(a.out/"actual.jsonl.gz")},sort_keys=True),flush=True)
if __name__=="__main__":main()
