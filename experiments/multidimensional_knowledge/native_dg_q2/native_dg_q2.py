#!/usr/bin/env python3
"""Q2 read-only native DG component: controlled EC geometry alternatives, no owner/training."""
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
DIAGNOSTIC=(2551,2557,2579);CONFIRMATORY=(2657,2659,2663,2671);SEEDS=DIAGNOSTIC+CONFIRMATORY
MIX={"a000":0.,"a0125":.125,"a025":.25,"a050":.5,"a075":.75,"a100":1.}
MODES=tuple(MIX)+("orth_a050","orth_a100","freq025","raw_unscaled")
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
def stimulus_ids():
 train=[(a,(a+o)%8)for o in range(4)for a in range(8)]
 held=[(a,(a+o)%8)for o in(4,5)for a in range(8)]
 cal=[(a,(a+o)%8)for o in(6,7)for a in range(8)]
 require(len(set(train+held+cal))==64,"fixed identity partition")
 return train,held,cal
def raw_support(i):
 a,b=i;return(24+a%4,28+a%4,a,8+a,16+b)
def raw_stim(i,kind,stage):
 p=raw_support(i);x=np.zeros(64,np.float32)
 if kind=="clean":x[list(p)]=1.
 else:
  j=int(kind[1:]);require(0<=j<5,"fixed corruption index")
  base={"train":32,"eval":42,"cal":52}[stage]
  x[list(p)]=1.;x[p[j]]=0.;x[base+j]=1.
 require(np.count_nonzero(x)==5,"five observed raw sensory cells")
 return x
def fit_sparse(pairs):
 cnt=np.zeros((256,256),np.int32);den=np.zeros(256,np.int32)
 for x,y in pairs:
  require(len(x)==len(y)==5 and len(set(x))==len(set(y))==5 and all(0<=i<256 for i in x+y),"observed DG pair")
  den[list(x)]+=1;cnt[np.ix_(x,y)]+=1
 rows={}
 for i in np.flatnonzero(den):
  prob=cnt[i].astype(np.float32)/den[i];order=np.argsort(-prob,kind="stable")[:8]
  rows[int(i)]=(tuple(map(int,order[prob[order]>0])),tuple(map(float,prob[order][prob[order]>0])),float(prob[i]))
 require(sum(len(x[0])for x in rows.values())<=2048,"bounded sparse table")
 return rows
def predict(rows,s):
 score=np.zeros(256,np.float32)
 for i in s:
  if i not in rows:score[i]+=np.float32(.5);continue
  ids,v,selfp=rows[i];score[i]+=np.float32(selfp)
  for j,w in zip(ids,v):
   if j!=i:score[j]+=np.float32(.25)*np.float32(w)
 return tuple(sorted(map(int,np.argsort(-score,kind="stable")[:5])))
def nearest(s,book):
 if len(book)<2:return None,0.
 ss=set(s);rank=sorted((len(ss^set(v)),k)for k,v in book.items());a,b=rank[:2]
 if a[0]==b[0]:return None,0.
 return a[1],(1-a[0]/10.)*((b[0]-a[0])/10.)
def threshold(vals):
 require(len(vals)==32,"fixed calibration inventory")
 k=math.ceil(.9*(len(vals)+1));return float(np.sort(vals)[k-1])
def selftest():
 train,held,cal=stimulus_ids()
 tr={sha(raw_stim(i,k,"train").tobytes())for i in train for k in("clean","c0","c1","c2","c3","c4")}
 ev={sha(raw_stim(i,k,"eval").tobytes())for i in train+held for k in("c0","c1","c2","c3","c4")}
 ca={sha(raw_stim(i,k,"cal").tobytes())for i in cal for k in("c2","c3")}
 require(not tr&ev and not tr&ca and not ev&ca,"independent actual raw input sets")
 require(len(tr)>32 and len(ev)>32 and len(ca)==32,"raw inventory availability")
 require(not set(train)&set(held)and not set(train)&set(cal),"identity not resident/fit")
 # Synthetic detached fixture only, no native DG result claimed.
 table=fit_sparse([((0,1,2,3,9),(0,1,2,3,4)),((0,1,2,3,10),(0,1,2,3,4))]*4)
 require(predict(table,(0,1,2,3,11))==(0,1,2,3,4),"conditional sparse fixture")
 require(nearest((0,1,2,3,4),{"a":(0,1,2,3,4),"b":(0,1,2,3,4)})==(None,0.),"ambiguous source must abstain")
 require(threshold(list(range(32)))==29.,"fixed rank calibration")
 require(len(MODES)==10 and len(set(SEEDS))==7 and not set(DIAGNOSTIC)&set(CONFIRMATORY),"fixed Q2 mode/cohort inventory")
 r=np.arange(1,65,dtype=np.float64);g=np.cos(r);gn=np.linalg.norm(g);z=r*(gn/np.linalg.norm(r))
 for alpha in MIX.values():
  x=(1-alpha)*g+alpha*z;x*=gn/np.linalg.norm(x);require(abs(np.linalg.norm(x)-gn)<1e-12,"Q2 matched energy fixture")
 p=np.random.default_rng(19001).permutation(64);sign=np.random.default_rng(19002).choice((-1.,1.),64);require(abs(np.linalg.norm(z[p]*sign)-gn)<1e-12,"Q2 orthogonal fixture")
 return {"selftest":"PASS","q2_modes":MODES,"train_raw_unique":len(tr),"eval_raw_unique":len(ev),"cal_raw_unique":len(ca),"native_executed":False}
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
 if a.selftest:
  require(not a.verify_only and a.repo is None and a.out is None,"selftest separate");return
 require(a.repo is not None,"exact source required");start=time.monotonic();repo=a.repo.resolve()
 torch,Hippocampus,HippocampusCfg,source=source_check(repo)
 tf32_before=torch.backends.cuda.matmul.allow_tf32
 torch.set_float32_matmul_precision("highest");torch.backends.cuda.matmul.allow_tf32=False
 devices=a.devices.split(",");require("cuda"not in devices or torch.cuda.is_available(),"requested actual CUDA unavailable")
 meta={"source":source,"torch":torch.__version__,"numpy":np.__version__,"devices":devices,"tf32_before":tf32_before,"tf32_actual":torch.backends.cuda.matmul.allow_tf32,"seed":SEEDS,"diagnostic_seeds":DIAGNOSTIC,"confirmatory_seeds":CONFIRMATORY,"modes":MODES,"alpha":MIX,"frequency_scale":.25,"orthogonal_control":"fixed signed permutation of raw direction, alpha .5 or1, matched grid norm","no_parameter_selection":True,"fixed_component_theta":0.,"ach":1.,"ec_gate":.8}
 if "cuda"in devices:meta["cuda_name"]=torch.cuda.get_device_name(0);meta["cuda_version"]=torch.version.cuda
 print(json.dumps(meta,sort_keys=True),flush=True)
 if a.verify_only:
  require(a.out is None,"verify-only creates no output");return
 require(a.out is not None and not a.out.exists(),"unique output directory")
 require(available()>=5033165,"allocation memory start gate");a.out.mkdir(parents=False)
 rows=0;written=0;summary=[];cpu_records={};minimum=available()
 def guard(device):
  nonlocal minimum
  minimum=min(minimum,available());require(time.monotonic()-start<BUDGET,"wall resource cap")
  require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=RSS_CAP and minimum>=FLOOR,"CPU resource cap")
  if device=="cuda":require(torch.cuda.max_memory_allocated()<=GPU_CAP,"GPU resource cap")
 def packed(t):
  require(isinstance(t,torch.Tensor)and bool(torch.isfinite(t).all()),"finite actual tensor")
  v=t.detach().cpu().contiguous();b=v.numpy().tobytes()
  return {"shape":list(v.shape),"dtype":str(v.dtype),"sha256":sha(b),"b64":base64.b64encode(b).decode()}
 def tensor_pin(t):
  v=t.detach().cpu().contiguous();return {"dtype":str(v.dtype),"shape":list(v.shape),"sha256":sha(v.numpy().tobytes())}
 def state(h):
  return {"direct_tensor_pins":{k:tensor_pin(v)for k,v in sorted(vars(h).items())if isinstance(v,torch.Tensor)},
   "rng":tensor_pin(h._rng.get_state()),"tick":h.tick_n,"n_stored":h.n_stored,"episodes":len(h.episodes),"prev":h._prev_ca3_act is None,
   "sleep_cycles":h.sleep_cycles}
 def projection(h,dg):
  actual=h.dg_to_ca3_sparse(dg);v,ix=dg.topk(5,dim=-1);mirror=(h.w_dg_ca3[:,ix]*v.unsqueeze(0)).sum(dim=-1).movedim(0,-1)
  require(torch.equal(actual,mirror)and actual.shape==(1,128),"actual native projection mirror")
  return actual
 def ec_candidate(h,raw,mode,seed,device):
  grid=h.encode_ec(raw,ach=1.)*.8
  rms=raw.pow(2).mean(-1,keepdim=True).sqrt().clamp(min=1e-6);proj=(raw/rms)@h.w_in_ec.t()
  mirror=torch.cos(h.grid_freq*proj+h.grid_phase)*.8
  require(torch.equal(grid,mirror),"exact actual native grid equation mirror")
  gn=grid.norm();rn=raw.norm();require(float(gn)>0 and float(rn)>0,"positive EC norms")
  raw_scaled=raw*(gn/rn)
  if mode=="raw_unscaled":ec=raw
  elif mode=="freq025":
   z=torch.cos(torch.tensor(.25,dtype=proj.dtype,device=device)*h.grid_freq*proj+h.grid_phase)*.8
   ec=z*(gn/z.norm())
  elif mode.startswith("orth"):
   prng=np.random.default_rng(seed+19001);perm=torch.tensor(prng.permutation(64),dtype=torch.long,device=device);sign=torch.tensor(prng.choice((-1.,1.),64),dtype=raw.dtype,device=device)
   z=raw_scaled[:,perm]*sign;alpha=.5 if mode=="orth_a050"else 1.
   ec=(1-alpha)*grid+alpha*z;ec=ec*(gn/ec.norm())
  elif mode=="a000":ec=grid
  else:
   alpha=MIX[mode];ec=(1-alpha)*grid+alpha*raw_scaled;ec=ec*(gn/ec.norm())
  require(ec.shape==(1,64)and bool(torch.isfinite(ec).all()),"finite candidate EC")
  if mode!="raw_unscaled":require(abs(float(ec.norm()-gn))<=1e-5,"matched actual grid EC energy")
  return ec,grid,proj
 def capture(h,device,mode,i,kind,stage,seed):
  guard(device)
  raw=torch.from_numpy(raw_stim(i,kind,stage)).reshape(1,64).to(device)
  with torch.no_grad():
   ec,grid,preproj=ec_candidate(h,raw,mode,seed,device)
   dg=h.dg_code(ec,track_usage=False);drive=ec@h.w_ec_dg.t()-h.dg_thresh.unsqueeze(0)
   ix=drive.topk(5,dim=1).indices;mirror=torch.zeros_like(drive);mirror.scatter_(1,ix,1.)
   require(torch.equal(dg,mirror),"actual native DG mirror")
   s=support_indices(dg.detach().cpu().numpy()[0]);dist=drive.topk(6,dim=1).values
   margin=float((dist[0,4]-dist[0,5]).item());require(margin>=0 and math.isfinite(margin),"finite DG rank margin")
   p=projection(h,dg)
  return {"raw":packed(raw),"actual_grid":packed(grid),"reconstructed_preprojection":packed(preproj),"ec":packed(ec),"drive":packed(drive),"dg":s,"projection":packed(p),"margin5_6":margin},p.detach().cpu().numpy().copy()
 def correction_projection(h,device,s):
  x=torch.zeros((1,256),dtype=torch.float32,device=device);x[0,list(s)]=1.
  with torch.no_grad():return projection(h,x)
 def key(i):return f"{i[0]}:{i[1]}"
 def raw_eq(a,b):return tuple(a)==tuple(b)
 train,held,cal=stimulus_ids()
 with gzip.open(a.out/"actual.jsonl.gz","xt",compresslevel=3,encoding="utf-8")as fp:
  def emit(row):
   nonlocal rows,written
   line=json.dumps(row,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n";written+=len(line.encode());require(written<=STREAM_CAP,"raw storage cap")
   fp.write(line);fp.flush();rows+=1
  try:
   emit({"stage":"start","meta":meta})
   for seed in SEEDS:
    cpu_initial=None
    for device in devices:
     guard(device)
     h=Hippocampus(HippocampusCfg(),seed=seed);init=state(h)
     if cpu_initial is None:cpu_initial=init
     else:require(init==cpu_initial,"fresh CPU initialized component mismatch")
     if device=="cuda":
      torch.cuda.reset_peak_memory_stats()
      for name in TENSORS:setattr(h,name,getattr(h,name).to(device))
      require(state(h)==init,"exact initial tensor bytes after device transfer")
     before=state(h)
     for mode in MODES:
      clean={};fit=[];negative=[];table=None;ec_clean={};geom=collections.defaultdict(list);pair_stats={"rows":0,"dg_equal":0,"max_projection_abs":0.,"min_local_margin":float("inf")}
      def observe(i,kind,stage):
       rec,p=capture(h,device,mode,i,kind,stage,seed);k=(seed,mode,stage,key(i),kind)
       if device=="cpu":cpu_records[k]=(tuple(rec["dg"]),p,rec["margin5_6"])
       else:
        require(k in cpu_records,"missing paired CPU receipt");cs,cp,cm=cpu_records[k]
        rec["paired_cpu"]={"dg_equal":tuple(rec["dg"])==cs,"projection_max_abs":float(np.max(np.abs(p-cp))),"cpu_margin5_6":cm}
        pair_stats["rows"]+=1;pair_stats["dg_equal"]+=int(rec["paired_cpu"]["dg_equal"]);pair_stats["max_projection_abs"]=max(pair_stats["max_projection_abs"],rec["paired_cpu"]["projection_max_abs"])
       pair_stats["min_local_margin"]=min(pair_stats["min_local_margin"],rec["margin5_6"])
       return rec,p
      for i in train:
       r,p=observe(i,"clean","train");clean[i]=(tuple(r["dg"]),p)
       emit({"stage":"train","seed":seed,"device":device,"mode":mode,"id":key(i),"kind":"clean","actual":r})
       fit.append((tuple(r["dg"]),tuple(r["dg"])))
       for j in range(5):
        k=f"c{j}";r,p=observe(i,k,"train");fit.append((tuple(r["dg"]),clean[i][0]))
        emit({"stage":"train","seed":seed,"device":device,"mode":mode,"id":key(i),"kind":k,"actual":r})
      require(len(fit)==192 and set(clean)==set(train),"train-only actual pair inventory")
      for n,i in enumerate(train):
       for pair in fit[n*6:(n+1)*6]:negative.append((pair[0],clean[train[(n+1)%len(train)]][0]))
      fit_alias=collections.defaultdict(set)
      for x,y in fit:fit_alias[x].add(y)
      fit_conflicts=sum(len(v)>1 for v in fit_alias.values())
      table=fit_sparse(fit);neg=fit_sparse(negative);table_sha=digest_json(table);neg_sha=digest_json(neg)
      book={key(i):clean[i][0]for i in train}
      emit({"stage":"fit","seed":seed,"device":device,"mode":mode,"pairs":len(fit),"actual_dg_conflicting_train_cues":fit_conflicts,"table_sha":table_sha,"negative_sha":neg_sha,"table":table,"negative":neg})
      cv={"direct":[],"corrected":[],"shuffled":[]}
      for i in cal:
       for j in(2,3):
        k=f"c{j}";r,p=observe(i,k,"cal");ss=tuple(r["dg"]);pred=predict(table,ss);sh=predict(neg,ss)
        for label,x in(("direct",ss),("corrected",pred),("shuffled",sh)):cv[label].append(nearest(x,book)[1])
        emit({"stage":"cal","seed":seed,"device":device,"mode":mode,"id":key(i),"kind":k,"actual":r,"corrected_dg":pred,"shuffled_dg":sh})
      thr={k:threshold(v)for k,v in cv.items()};totals=collections.defaultdict(lambda:[0]*7)
      all_eval_clean={};held_alias=collections.defaultdict(set);paired_changes=collections.defaultdict(lambda:[0,0]);clean_preservation=collections.defaultdict(lambda:[0,0])
      for i in train+held:
       r,p=observe(i,"clean","eval");target=tuple(r["dg"])
       if i in clean:require(target==clean[i][0]and np.array_equal(p,clean[i][1]),"same-device train clean actual parity")
       all_eval_clean[i]=target
       def arr(z):return np.frombuffer(base64.b64decode(z["b64"]),dtype=np.float32)
       ec_clean[i]=(arr(r["ec"]),arr(r["drive"]),target)
       group="train"if i in clean else"held";clean_pred=predict(table,target);clean_preservation[group][0]+=int(clean_pred==target);clean_preservation[group][1]+=1
       emit({"stage":"eval_clean","seed":seed,"device":device,"mode":mode,"id":key(i),"group":group,"actual":r,"corrected_clean_dg":clean_pred})
       for j in range(5):
        k=f"c{j}";r,pn=observe(i,k,"eval");ss=tuple(r["dg"]);pred=predict(table,ss);sh=predict(neg,ss);pp=correction_projection(h,device,pred)
        ppn=pp.detach().cpu().numpy()
        if i not in clean:
         held_alias[ss].add(target);ce,cd,_=ec_clean[i]
         def cosine(x,y):return float(x@y/max(1e-12,float(np.linalg.norm(x)*np.linalg.norm(y))))
         geom["held_"+k].append([cosine(arr(r["ec"]),ce),cosine(arr(r["drive"]),cd),len(set(ss)&set(target)),r["margin5_6"]])
        paired_changes[group][0]+=int(pred==target and ss!=target);paired_changes[group][1]+=int(pred!=target and ss==target)
        if pred==target:require(np.array_equal(ppn,p),"exact corrected support projection parity")
        row={"stage":"eval","seed":seed,"device":device,"mode":mode,"id":key(i),"group":"train"if i in clean else"held","kind":k,"actual":r,"actual_clean_dg":target,"corrected_dg":pred,"shuffled_dg":sh,
         "corrected_counterfactual_native_projection":packed(pp),"direct_projection_l2":float(np.linalg.norm(pn-p)),"corrected_projection_l2":float(np.linalg.norm(ppn-p))}
        for label,x in(("direct",ss),("corrected",pred),("shuffled",sh)):
         winner,confidence=nearest(x,book);accept=winner is not None and confidence>thr[label]
         v=totals[row["group"],k,label];v[0]+=1;v[1]+=int(raw_eq(x,target));v[2]+=len(set(x)&set(target));v[3]+=int(winner==key(i));v[4]+=int(accept and winner==key(i));v[5]+=int(accept and i not in clean);v[6]+=int(raw_eq(x,target)and i not in clean and not accept)
         row[label+"_identity"]={"winner":winner,"confidence":confidence,"accept":accept}
        emit(row)
      for (i,(ce,cd,cs)),(j,(de,dd,ds)) in itertools.combinations(ec_clean.items(),2):
       relation="same_A"if i[0]==j[0]else "same_B"if i[1]==j[1]else"opposite"
       geom[relation].append([float(ce@de/max(1e-12,float(np.linalg.norm(ce)*np.linalg.norm(de)))),float(cd@dd/max(1e-12,float(np.linalg.norm(cd)*np.linalg.norm(dd)))),len(set(cs)&set(ds))])
      require(digest_json(table)==table_sha and digest_json(neg)==neg_sha,"frozen fit tables")
      aliases=collections.defaultdict(list)
      for i,s in all_eval_clean.items():aliases[s].append(key(i))
      held_tot={label:[sum(v[j]for (g,k,l),v in totals.items()if g=="held"and l==label)for j in range(7)]for label in("direct","corrected","shuffled")}
      train_tot={label:sum(v[1]for (g,k,l),v in totals.items()if g=="train"and l==label)for label in("direct","corrected")}
      signal=paired_changes["held"][0]>0 and held_tot["corrected"][1]>max(held_tot["direct"][1],held_tot["shuffled"][1]) and held_tot["corrected"][5]<=held_tot["direct"][5] and train_tot["corrected"]>=train_tot["direct"] and all(v[0]==v[1]for v in clean_preservation.values())
      result={"stage":"mode_terminal","seed":seed,"device":device,"mode":mode,"thresholds":thr,"fit_sha":table_sha,"clean_alias_groups":[v for v in aliases.values()if len(v)>1],
       "cohort":"diagnostic"if seed in DIAGNOSTIC else"confirmatory","geometry_means":{k:{"n":len(v),"mean":np.asarray(v).mean(0).tolist()}for k,v in geom.items()},"counts":{"|".join(k):v for k,v in totals.items()},"actual_dg_conflicting_train_cues":fit_conflicts,"actual_dg_conflicting_held_cues":sum(len(v)>1 for v in held_alias.values()),"paired_exact_gain_loss":dict(paired_changes),"clean_preservation":dict(clean_preservation),"detached_signal_gate":"PASS"if signal else"NOT_ACCEPTED","paired_cpu_summary":pair_stats,"gpu_peak_bytes":torch.cuda.max_memory_allocated()if device=="cuda"else 0,"component_exact":state(h)==before}
      require(result["component_exact"],"read-only component state changed")
      emit(result);summary.append(result)
     require(state(h)==before,"terminal component state");del h
     if device=="cuda":torch.cuda.synchronize();torch.cuda.empty_cache()
   expected=len(SEEDS)*len(devices)*len(MODES);require(len(summary)==expected,"complete mode terminal inventory")
   emit({"stage":"terminal","status":"PASS","mode_count":expected,"rows_before_terminal":rows,"wall_seconds":time.monotonic()-start,"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"min_available_kib":minimum})
  except BaseException as e:
   failure={"stage":"terminal","status":"FAIL","error_type":type(e).__name__,"error":str(e),"rows_before_terminal":rows,"wall_seconds":time.monotonic()-start}
   try:emit(failure)
   except BaseException:print(json.dumps(failure),file=sys.stderr,flush=True)
   raise
 (a.out/"summary.json").write_text(json.dumps({"meta":meta,"modes":summary,"raw_sha256":sha_file(a.out/"actual.jsonl.gz")},sort_keys=True,allow_nan=False))
 print(json.dumps({"status":"PASS","rows":rows,"raw_bytes":written,"raw_sha256":sha((a.out/"actual.jsonl.gz").read_bytes()),"wall_seconds":time.monotonic()-start},sort_keys=True),flush=True)
if __name__=="__main__":main()
