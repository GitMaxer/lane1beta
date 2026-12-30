#!/usr/bin/env python3
"""R16 pure compilation of actual frozen observed-feature supports; no learning."""
import argparse,collections,gzip,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
import adaptive_family_geometry as R
from temporal_bridge_benchmark import event,state
from source_protocol_common import canonical,sha,require
FAMILIES=('typed_local_poly','fixed_poly','adaptive_poly');EPS=np.finfo(np.float64).eps;MAX_NODES=100000

def pair_cover(required_pairs,triples):
 required=set(required_pairs);sets=[frozenset(itertools.combinations(t,2))for t in triples];rem=[s for s in sets if not(s&required)]
 if not rem:return required,dict(extra=0,lower=0,optimal=True,nodes=0)
 # deterministic greedy upper bound
 uncovered=list(rem);greedy=set()
 while uncovered:
  choices=sorted(set().union(*uncovered));p=min(choices,key=lambda p:(-sum(p in s for s in uncovered),p));greedy.add(p);uncovered=[s for s in uncovered if p not in s]
 best=set(greedy);nodes=0;aborted=False;memo={}
 def lower(ss):
  if not ss:return 0
  choices=set().union(*ss);return math.ceil(len(ss)/max(sum(p in s for s in ss)for p in choices))
 lb=lower(rem)
 def visit(ss,used):
  nonlocal nodes,aborted,best
  nodes+=1
  if nodes>MAX_NODES:aborted=True;return
  if not ss:
   if len(used)<len(best):best=set(used)
   return
  if len(used)+lower(ss)>=len(best):return
  key=tuple(sorted(tuple(sorted(s))for s in ss));prev=memo.get(key)
  if prev is not None and prev<=len(used):return
  memo[key]=len(used)
  s=min(ss,key=lambda s:(len(s),-sum(sum(p in z for z in ss)for p in s),sorted(s)))
  for p in sorted(s,key=lambda p:(-sum(p in v for v in ss),p)):
   visit([v for v in ss if p not in v],used|{p})
   if aborted:return
 visit(rem,set());return required|best,dict(extra=len(best),lower=len(best)if not aborted else lb,optimal=not aborted,nodes=nodes)

class Plan:
 def __init__(self,indices):
  self.indices=tuple(sorted(set(map(int,indices))));base={j if j<92 else j-92 for j in self.indices if j<184};self.pair_ids={j for j in base if 8<=j<36};self.triple_ids={j for j in base if 36<=j<92};req={R.PAIRS[j-8]for j in self.pair_ids};trip={R.TRIPLES[j-36]for j in self.triple_ids};self.pairs,self.cover=pair_cover(req,trip);self.triple_parent={t:min(p for p in itertools.combinations(t,2)if p in self.pairs)for t in trip};self.context={j for j in self.indices if 92<=j<184};self.nuisance={j for j in self.indices if 184<=j<192};self.bias=192 in self.indices;self.mult=len(self.pairs)+len(trip)+len(self.context)
 def summary(self):return dict(active_features=len(self.indices),indices=list(self.indices),pairs=[list(p)for p in sorted(self.pairs)],triples=[list(t)for t in sorted(self.triple_parent)],context_products=len(self.context),nuisance_features=len(self.nuisance),bias=self.bias,actual_feature_multiplications=self.mult,cover=self.cover)
 def primitives(self,raw):
  missing=raw.startswith('Unknown file: ');text='Dawn file: '+raw[len('Unknown file: '):]if missing else raw;e=event(text.encode());z=state(e);c=0. if missing else(1. if e['context']=='Dawn'else-1.);nu=None
  if self.nuisance:
   h=hashlib.sha256((e['sender']['ref']+'|'+e['recipient']['ref']).encode()).digest();nu=np.array([1. if b&1 else -1. for b in h[:8]])
  return z,c,nu
 def values(self,z,c,nu):
  # Explicit one multiply per planned pair, one per demanded triple,
  # one per context product. Zero-fill inactive features for exact dense verifier.
  pairs={p:z[p[0]]*z[p[1]]for p in sorted(self.pairs)};trip={t:pairs[p]*z[next(i for i in t if i not in p)]for t,p in self.triple_parent.items()};out=np.zeros(193,dtype=np.float64)
  def base(j):
   if j<8:return z[j]
   if j<36:return pairs[R.PAIRS[j-8]]
   return trip[R.TRIPLES[j-36]]
  for j in self.indices:
   out[j]=base(j)if j<92 else c*base(j-92)if j<184 else nu[j-184]if j<192 else 1.
  return out

def sparse_score(mat,x):
 return np.array([np.dot(r[np.flatnonzero(r)],x[np.flatnonzero(r)])for r in mat])
def safe_sparse(dense_mat,x,s,t):
 # Conservative standard FP64 dot-product forward error bound for difference
 # between two accumulation schemes. If sign/threshold could differ, exact ref.
 n=dense_mat.shape[1];k=max(np.count_nonzero(dense_mat,axis=1));g=lambda j:j*EPS/(1-j*EPS);bound=(g(n)+g(k)+2*EPS)*np.sum(np.abs(dense_mat*x),axis=1)+np.finfo(float).tiny
 near=np.any(np.abs(s)<=bound)
 if t is not None:near|=bool(abs(float(np.min(np.abs(s)))-t)<=float(np.max(bound)))
 return (dense_mat@x if near else s),bool(near),float(np.max(bound))

def decision(p,t):return (tuple(np.where(p>=0,1,-1).tolist()),bool(t is not None and float(np.min(np.abs(p)))>=t))

def main():
 p=argparse.ArgumentParser();p.add_argument('--archives',nargs='+',required=True,type=Path);p.add_argument('--source-dirs',nargs='+',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();require(len(a.archives)==len(a.source_dirs),'verified archive source dirs');a.out.mkdir(parents=True,exist_ok=False);f=gzip.GzipFile(filename='',mode='wb',fileobj=(a.out/'receipts.jsonl.gz').open('wb'),mtime=0);total=collections.Counter();plans=[];max_error=0.;bound_fail=0;bench_jobs=[]
 def emit(r):f.write((canonical(r)+'\n').encode())
 for archive,sd in zip(a.archives,a.source_dirs):
  rawsha=hashlib.sha256(archive.read_bytes()).hexdigest();expected='788251cbe4789a08283883d0e29a5ad9ca6a0e5d8b92361758affd71b0dd5f9f'if sd.name=='r15_primary'else'981d5ee208c527e69b83f424d54dc9553762daa2a454d3eebc9c8565f0a66db5';require(rawsha==expected,'exact frozen R15 archive bytes');sources={}
  for file in sd.glob('*_sources.json'):
   seed,world=file.stem.split('_',1);world=world.removesuffix('_sources');sources[int(seed),world]={r['id']:r for r in json.loads(file.read_text())}
  frozen={}
  for line in gzip.open(archive,'rt'):
   r=json.loads(line);kind=r['kind'];key=(r['seed'],r['world'],tuple(r['order']))
   if kind=='cal_family'and r['mode']in FAMILIES:
    m=r['mode'];ph=r['phase'];mat=np.array(r['matrix']);branch=[Plan(np.flatnonzero(np.any(M!=0,axis=0)))for M in mat];union=Plan(np.flatnonzero(np.any(mat!=0,axis=(0,1))));t=r['gate']['selected']['threshold']if r['gate'].get('selected')else None;tm=r['missing_gate']['selected']['threshold']if r['missing_gate'].get('selected')else None;frozen[key+(ph,m)]=(mat,branch,union,t,tm);row=dict(kind='compiled_plan',archive=sd.name,seed=key[0],world=key[1],order=key[2],phase=ph,mode=m,matrix_sha=sha(mat.tobytes()),branches=[p.summary()for p in branch],union=union.summary(),nonzero_weight_coefficients=int(np.count_nonzero(mat)),cal_threshold=t,missing_threshold=tm);plans.append(row);emit(row)
    if len(bench_jobs)<3 and ph==1 and key[1]=='mixed_nonlinear' and m not in {x[0]for x in bench_jobs}:bench_jobs.append((m,branch[0],list(sources[key[:2]].values())[:64]))
   if kind!='held_after_gates':continue
   for ph in (0,1):
    for m in FAMILIES:
     mat,branch,union,t,tm=frozen[key+(ph,m)]
     for missing,rows in enumerate(r['predictions'][str(ph)][m]):
      th=tm if missing else t
      for p0 in rows:
       s=sources[key[:2]][p0['id']];raw=s['first'];raw='Unknown file: '+raw.split(' file: ',1)[1]if missing else raw;full,ctx=R.lib(raw);b=0 if len(mat)==1 else ctx;total['source_reads']+=1
       if b is None:require(p0['prediction']is None and not p0['authorized'],'typed missing context exact refuse');total['typed_missing_abstentions']+=1;emit(dict(kind='source_abstain',archive=sd.name,seed=key[0],world=key[1],order=key[2],phase=ph,mode=m,source=p0['id'],missing=True));continue
       plan=branch[b];x=plan.values(*plan.primitives(raw));u=union.values(*union.primitives(raw));require(np.array_equal(x[list(plan.indices)],full[list(plan.indices)])and np.array_equal(u[list(union.indices)],full[list(union.indices)]),'actual compiled exact observed monomial features');ref=np.asarray(p0['prediction'],dtype=np.float64);dense=mat[b]@x;orig=mat[b]@full;require(np.array_equal(orig,ref),'frozen reference score exact');bit=dense.tobytes()==ref.tobytes();total['dense_bit_exact']+=bit;require(np.array_equal(dense,ref),'zero-fill compiled reference score exact');sp=sparse_score(mat[b],x);err=float(np.max(np.abs(sp-ref)));max_error=max(max_error,err);safe,fb,bound=safe_sparse(mat[b],x,sp,th);bound_fail+=int(err>bound+1e-15);require(err<=bound+1e-15,'sparse arithmetic error bound');total['sparse_bit_exact']+=sp.tobytes()==ref.tobytes();total['sparse_decision_exact']+=decision(sp,th)==decision(ref,th);total['dense_guard_fallbacks']+=fb;require(decision(safe,th)==decision(ref,th)and decision(ref,th)[1]==p0['authorized'],'exact safe deployed decision/qualification parity');total['compiled_source_reads']+=1;total['authorized']+=int(p0['authorized']);total['source_quality_refuse']+=int(key[1]=='conflict'and not p0['authorized']);emit(dict(kind='compiled_read',archive=sd.name,seed=key[0],world=key[1],order=key[2],phase=ph,mode=m,source=p0['id'],missing=bool(missing),branch=b,reference_sha=sha(ref.tobytes()),dense_verifier_sha=sha(dense.tobytes()),sparse_sha=sha(sp.tobytes()),sparse_error=err,arithmetic_bound=bound,guard_dense_fallback=fb,authorization=p0['authorized'],actual_feature_multiplies=plan.mult,active_features=len(plan.indices),actual_weight_multiplies=int(np.count_nonzero(mat[b])),union_feature_multiplies=union.mult))
 f.close()
 # Timing only, explicitly non-reproducible wall. No held selection.
 bench=[]
 for m,plan,rows in bench_jobs:
  prim=[plan.primitives(r['first'])for r in rows];z0=time.perf_counter()
  for _ in range(10):
   for z,c,nu in prim:
    pair=np.array([z[i]*z[j]for i,j in R.PAIRS]);tri=np.array([z[i]*z[j]*z[k]for i,j,k in R.TRIPLES]);base=np.r_[z,pair,tri];out=np.r_[base,c*base,nu if nu is not None else np.zeros(8),1.]
  refsec=time.perf_counter()-z0;z0=time.perf_counter()
  for _ in range(10):
   for z,c,nu in prim:plan.values(z,c,nu)
  sec=time.perf_counter()-z0;bench.append(dict(mode=m,n=len(prim)*10,reference_feature_math_seconds=refsec,compiled_feature_math_seconds=sec))
 (a.out/'TIMING.json').write_text(canonical(bench)+'\n');summary=dict(counts=dict(total),max_sparse_fp_error=max_error,bound_violations=bound_fail,plans=plans,scope='frozen source support compile, deterministic exact dense parity and guarded sparse decisions, no native learning or held selection');(a.out/'summary.json').write_text(canonical(summary)+'\n');print(canonical({k:v for k,v in summary.items()if k!='plans'}))
if __name__=='__main__':main()
