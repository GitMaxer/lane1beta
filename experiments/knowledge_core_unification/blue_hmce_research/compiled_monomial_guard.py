#!/usr/bin/env python3
"""R17 compiled local C++ sparse DAG and exact decision verification on frozen R15/16b."""
import argparse,collections,ctypes,gzip,hashlib,json,subprocess,time
from pathlib import Path
import numpy as np
import adaptive_family_geometry as R
from compile_frozen_monomials import Plan,FAMILIES,decision
from precomputed_sparse_guard import PrecompiledBank
from source_protocol_common import canonical,sha,require
D=ctypes.POINTER(ctypes.c_double);I=ctypes.POINTER(ctypes.c_int32)
def d(a):return a.ctypes.data_as(D)
def i(a):return a.ctypes.data_as(I)

def build(path):
 src=Path(__file__).with_name('compiled_monomial_kernel.cpp');subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-ffp-contract=off','-fno-fast-math',str(src),'-o',str(path)],check=True);lib=ctypes.CDLL(str(path));fn=lib.r17_evaluate;fn.argtypes=[ctypes.c_int,D,ctypes.c_int,I,ctypes.c_int,I,I,I,I,D,D,ctypes.c_int,ctypes.c_double,ctypes.c_int,D,I,D];fn.restype=ctypes.c_int;return lib,fn
class Kernel:
 def __init__(self,fn,matrix):
  self.fn=fn;self.base=PrecompiledBank(matrix);p=self.base.plan;self.matrix=self.base.matrix;ops=[];nextslot=18;feat={j:j for j in range(8)};feat.update({184+j:9+j for j in range(8)});feat[192]=17;pairslot={}
  for pair in sorted(p.pairs):pairslot[pair]=nextslot;ops.append((nextslot,*pair));feat[8+R.PAIRS.index(pair)]=nextslot;nextslot+=1
  for t,pair in sorted(p.triple_parent.items()):feat[36+R.TRIPLES.index(t)]=nextslot;ops.append((nextslot,pairslot[pair],next(z for z in t if z not in pair)));nextslot+=1
  for j in sorted(p.context):require(j-92 in feat,'compiled context source base slot');feat[j]=nextslot;ops.append((nextslot,8,feat[j-92]));nextslot+=1
  require(nextslot<256,'bounded DAG slot count');self.ops=np.ascontiguousarray(ops,dtype=np.int32).reshape(-1,3);self.findices=np.asarray(p.indices,dtype=np.int32);self.fslots=np.asarray([feat[j]for j in p.indices],dtype=np.int32);slots=[];weights=[];offset=[0]
  for inds,w in zip(self.base.indices,self.base.weights):slots.extend(feat[int(j)]for j in inds);weights.extend(w);offset.append(len(slots))
  self.offset=np.array(offset,dtype=np.int32);self.wslots=np.array(slots,dtype=np.int32);self.weights=np.array(weights,dtype=np.float64);self.bounds=np.ascontiguousarray(self.base.bound);self.nwork=len(weights)
 def primitives(self,raw):
  z,c,nu=self.base.plan.primitives(raw);return np.r_[z,c,nu if nu is not None else np.zeros(8),1.]
 def batch(self,p,threshold,force_features=False):
  p=np.ascontiguousarray(p,dtype=np.float64);require(p.ndim==2 and p.shape[1]==18,'actual primitive shape');n=len(p);out=np.empty((n,8),dtype=np.float64);st=np.empty(n,dtype=np.int32);full=np.empty((n,193),dtype=np.float64)
  rc=self.fn(n,d(p),len(self.ops),i(self.ops),len(self.findices),i(self.findices),i(self.fslots),i(self.offset),i(self.wslots),d(self.weights),d(self.bounds),int(threshold is not None),0. if threshold is None else threshold,int(force_features),d(out),i(st),d(full));require(rc==0,'actual compiled kernel ABI');
  for j in np.flatnonzero(st==1):out[j]=self.matrix@full[j]
  return out,st,full

def full_batch(pr,mat):
 z=pr[:,:8];c=pr[:,8:9];pair=z[:,[a for a,b in R.PAIRS]]*z[:,[b for a,b in R.PAIRS]];tri=z[:,[a for a,b,t in R.TRIPLES]]*z[:,[b for a,b,t in R.TRIPLES]]*z[:,[t for a,b,t in R.TRIPLES]];base=np.column_stack((z,pair,tri));x=np.column_stack((base,c*base,pr[:,9:17],pr[:,17]));return x@mat.T

def main():
 p=argparse.ArgumentParser();p.add_argument('--archives',nargs='+',required=True,type=Path);p.add_argument('--source-dirs',nargs='+',required=True,type=Path);p.add_argument('--r16b',required=True,type=Path);p.add_argument('--library',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);lib,fn=build(a.library);oldf=gzip.open(a.r16b,'rt');f=gzip.GzipFile(filename='',mode='wb',fileobj=(a.out/'receipts.jsonl.gz').open('wb'),mtime=0);cnt=collections.Counter();cost=collections.defaultdict(collections.Counter);maxerr=0.;bench=[]
 def emit(r):f.write((canonical(r)+'\n').encode())
 for archive,sd in zip(a.archives,a.source_dirs):
  expected='788251cbe4789a08283883d0e29a5ad9ca6a0e5d8b92361758affd71b0dd5f9f'if sd.name=='r15_primary'else'981d5ee208c527e69b83f424d54dc9553762daa2a454d3eebc9c8565f0a66db5';require(hashlib.sha256(archive.read_bytes()).hexdigest()==expected,'exact frozen archive');sources={}
  for file in sd.glob('*_sources.json'):
   seed,world=file.stem.split('_',1);sources[int(seed),world.removesuffix('_sources')]={r['id']:r for r in json.loads(file.read_text())}
  frozen={}
  for line in gzip.open(archive,'rt'):
   r=json.loads(line);kind=r['kind'];key=(r['seed'],r['world'],tuple(r['order']))
   if kind=='cal_family'and r['mode']in FAMILIES:
    old=json.loads(next(oldf));require(old['kind']=='precompiled'and old['mode']==r['mode']and old['archive']==sd.name,'R16b exact frozen plan alignment');m=r['mode'];ph=r['phase'];mat=np.array(r['matrix']);ks=[Kernel(fn,M)for M in mat];t=r['gate']['selected']['threshold']if r['gate'].get('selected')else None;tm=r['missing_gate']['selected']['threshold']if r['missing_gate'].get('selected')else None;frozen[key+(ph,m)]=(ks,t,tm);require(all(x.base.bound.tolist()==old['bounds'][i]for i,x in enumerate(ks)),'same frozen source-independent guard');emit(dict(kind='kernel_plan',archive=sd.name,seed=key[0],world=key[1],order=key[2],phase=ph,mode=m,matrix_sha=sha(mat.tobytes()),operations=[len(k.ops)for k in ks],weights=[k.nwork for k in ks],bound=[k.bounds.tolist()for k in ks]));cnt['plans']+=1
    if ph==1 and key[0]==6791 and key[1]=='mixed_nonlinear'and m not in {x[0]for x in bench}:bench.append((m,ks[0],t,list(sources[key[:2]].values())[:64]))
   if kind!='held_after_gates':continue
   for ph in (0,1):
    for m in FAMILIES:
     ks,t,tm=frozen[key+(ph,m)]
     for missing,rows in enumerate(r['predictions'][str(ph)][m]):
      th=tm if missing else t;group=collections.defaultdict(list)
      for p0 in rows:
       old=json.loads(next(oldf));require(old['archive']==sd.name and old['source']==p0['id']and old['mode']==m and old['phase']==ph and old['missing']==bool(missing),'R16b exact source alignment');s=sources[key[:2]][p0['id']];raw=s['first'];raw='Unknown file: '+raw.split(' file: ',1)[1]if missing else raw;full,ctx=R.lib(raw);b=0 if len(ks)==1 else ctx;cnt['source_reads']+=1
       if b is None:require(old['kind']=='source_abstain'and p0['prediction']is None and not p0['authorized'],'typed missing source exact refusal');cnt['missing_abstain']+=1;emit(dict(kind='source_abstain',archive=sd.name,seed=key[0],world=key[1],order=key[2],phase=ph,mode=m,source=p0['id'],missing=True));continue
       group[b].append((p0,old,raw,full))
      for b,z in group.items():
       k=ks[b];pr=np.stack([k.primitives(x[2])for x in z]);y,st,features=k.batch(pr,th,True)
       for j,(p0,old,raw,full)in enumerate(z):
        require(st[j]!=2 and np.array_equal(features[j,list(k.base.plan.indices)],full[list(k.base.plan.indices)]),'exact C++ DAG observed source features');ref=np.asarray(p0['prediction']);require(old['reference_sha']==sha(ref.tobytes())and decision(y[j],th)==decision(ref,th)and decision(y[j],th)[1]==p0['authorized'],'actual C++ frozen decision exact');err=float(np.max(np.abs(y[j]-ref)));maxerr=max(maxerr,err);require(err<=float(np.max(k.bounds))+1e-15,'C++ sparse FP error bound');cnt['scored']+=1;cnt['fallback']+=int(st[j]==1);cnt['old_fallback']+=int(old['fallback']);cnt['raw_bit_exact']+=y[j].tobytes()==ref.tobytes();cnt['authorized']+=int(p0['authorized']);c=cost[m];c['n']+=1;c['feature_multiplies']+=len(k.ops);c['weight_multiplies']+=k.nwork;c['fallback_dense_multiplies']+=1544*int(st[j]==1);emit(dict(kind='kernel_read',archive=sd.name,seed=key[0],world=key[1],order=key[2],phase=ph,mode=m,source=p0['id'],missing=bool(missing),branch=b,reference_sha=sha(ref.tobytes()),compiled_sha=sha(y[j].tobytes()),fallback=bool(st[j]==1),old_fallback=old['fallback'],raw_bit_exact=y[j].tobytes()==ref.tobytes(),max_error=err,authorized=p0['authorized']))
 require(not oldf.readline(),'exact all R16b source receipt records');oldf.close();f.close()
 bad=np.zeros((8,193));bad[0,0]=1.;k=Kernel(fn,bad);pr=np.zeros((2,18));pr[:,17]=1;pr[0,0]=1.01;pr[1,0]=np.nan;_,st,_=k.batch(pr,None);require(np.all(st==2),'compiled malformed source domain refused')
 timing=[]
 for m,k,t,rows in bench:
  # identical source primitives incl all nuisance values for full reference.
  prim=[]
  for r in rows:
   z=k.primitives(r['first']);full,_=R.lib(r['first']);z[9:17]=full[184:192];prim.append(z)
  P=np.stack(prim);n=len(P)
  def baseline_single():
   for p in P:full_batch(p[None],k.matrix)
  def python_single():
   for p in P:k.base.evaluate(k.base.plan.values(p[:8],p[8],p[9:17]),t)
  def cpp_single():
   for p in P:k.batch(p[None],t)
  def baseline_batch():full_batch(P,k.matrix)
  def python_batch():python_single()
  def cpp_batch():k.batch(P,t)
  for mode,fs in [('single',dict(full=baseline_single,python=python_single,cpp=cpp_single)),('batch64',dict(full=baseline_batch,python=python_batch,cpp=cpp_batch))]:
   durations={name:[]for name in fs}
   for rep in range(5):
    order=list(fs)if rep%2==0 else list(fs)[::-1]
    for name in order:
     start=time.perf_counter()
     for _ in range(20):fs[name]()
     durations[name].append(time.perf_counter()-start)
   timing.append(dict(model=m,mode=mode,observations_per_round=n*20,durations=durations,medians={name:float(np.median(v))for name,v in durations.items()},cpp_faster_than_full_pairs=sum(a<b for a,b in zip(durations['cpp'],durations['full'])),cpp_faster_than_python_pairs=sum(a<b for a,b in zip(durations['cpp'],durations['python']))))
 (a.out/'TIMING.json').write_text(canonical(timing)+'\n');out=dict(counts=dict(cnt),max_error=maxerr,actual_arithmetic={m:dict(v)for m,v in cost.items()},out_of_range_refused=True,compiler='g++ -O3 -std=c++17 -shared -fPIC -ffp-contract=off -fno-fast-math',scope='frozen C++ arithmetic compile, exact decisions not raw-score parity; no retraining/source-gate changes');(a.out/'summary.json').write_text(canonical(out)+'\n');print(canonical(out))
if __name__=='__main__':main()
