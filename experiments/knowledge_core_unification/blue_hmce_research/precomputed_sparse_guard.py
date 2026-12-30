#!/usr/bin/env python3
"""R16b precomputed source bounded guard, immutable frozen weights only."""
import argparse,collections,gzip,json,hashlib,time
from pathlib import Path
import numpy as np
import adaptive_family_geometry as R
from compile_frozen_monomials import Plan,FAMILIES,decision,EPS
from source_protocol_common import canonical,sha,require
class PrecompiledBank:
 def __init__(self,matrix):
  self.matrix=np.array(matrix,dtype=np.float64,copy=True);self.matrix.setflags(write=False);self.indices=[np.flatnonzero(r)for r in self.matrix];self.weights=[r[i].copy()for r,i in zip(self.matrix,self.indices)];self.plan=Plan(np.flatnonzero(np.any(self.matrix!=0,axis=0)));n=self.matrix.shape[1];k=max(len(i)for i in self.indices);gamma=lambda j:j*EPS/(1-j*EPS);self.bound=(gamma(n)+gamma(k)+2*EPS)*np.sum(np.abs(self.matrix),axis=1)+np.finfo(float).tiny;self.bound.setflags(write=False);self.nweights=sum(map(len,self.indices))
 def evaluate(self,x,threshold):
  active=x[list(self.plan.indices)];
  if not np.isfinite(active).all()or np.any(np.abs(active)>1.):return None,False,'out_of_range_source'
  s=np.array([np.dot(w,x[i])for i,w in zip(self.indices,self.weights)]);b=self.bound;ab=np.abs(s);near=bool(np.any(ab<=b)or np.any(np.abs(ab-1e-8)<=b))
  if threshold is not None:near|=bool(abs(float(np.min(ab))-threshold)<=float(np.max(b)))
  return (self.matrix@x if near else s),near,'dense_numeric_guard'if near else'sparse_precomputed_guard'
def main():
 p=argparse.ArgumentParser();p.add_argument('--archives',nargs='+',required=True,type=Path);p.add_argument('--source-dirs',nargs='+',required=True,type=Path);p.add_argument('--r16',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);source_audit=gzip.open(a.r16,'rt');f=gzip.GzipFile(filename='',mode='wb',fileobj=(a.out/'receipts.jsonl.gz').open('wb'),mtime=0);counts=collections.Counter();cost=collections.defaultdict(collections.Counter);maxerr=0.;fixtures=[]
 def emit(r):f.write((canonical(r)+'\n').encode())
 for archive,sd in zip(a.archives,a.source_dirs):
  expected='788251cbe4789a08283883d0e29a5ad9ca6a0e5d8b92361758affd71b0dd5f9f'if sd.name=='r15_primary'else'981d5ee208c527e69b83f424d54dc9553762daa2a454d3eebc9c8565f0a66db5';require(hashlib.sha256(archive.read_bytes()).hexdigest()==expected,'exact frozen archive');sources={}
  for file in sd.glob('*_sources.json'):
   seed,world=file.stem.split('_',1);sources[int(seed),world.removesuffix('_sources')]={r['id']:r for r in json.loads(file.read_text())}
  frozen={}
  for line in gzip.open(archive,'rt'):
   r=json.loads(line);kind=r['kind'];key=(r['seed'],r['world'],tuple(r['order']))
   if kind=='cal_family'and r['mode']in FAMILIES:
    old=json.loads(next(source_audit));require(old['kind']=='compiled_plan'and old['mode']==r['mode']and old['archive']==sd.name,'R16 exact plan alignment');m=r['mode'];ph=r['phase'];mat=np.array(r['matrix']);banks=[PrecompiledBank(M)for M in mat];t=r['gate']['selected']['threshold']if r['gate'].get('selected')else None;tm=r['missing_gate']['selected']['threshold']if r['missing_gate'].get('selected')else None;frozen[key+(ph,m)]=(banks,t,tm);emit(dict(kind='precompiled',archive=sd.name,seed=key[0],world=key[1],order=key[2],phase=ph,mode=m,matrix_sha=sha(mat.tobytes()),bounds=[b.bound.tolist()for b in banks],active_features=[len(b.plan.indices)for b in banks],weight_multiplies=[b.nweights for b in banks]));counts['plans']+=1
    if ph==1 and key[1]=='mixed_nonlinear'and m not in {x[0]for x in fixtures}:fixtures.append((m,banks[0],t,list(sources[key[:2]].values())[:64]))
   if kind!='held_after_gates':continue
   for ph in (0,1):
    for m in FAMILIES:
     banks,t,tm=frozen[key+(ph,m)]
     for missing,rows in enumerate(r['predictions'][str(ph)][m]):
      th=tm if missing else t
      for p0 in rows:
       old=json.loads(next(source_audit));require(old['archive']==sd.name and old['source']==p0['id']and old['mode']==m and old['phase']==ph and old['missing']==bool(missing),'R16 exact source alignment');s=sources[key[:2]][p0['id']];raw=s['first'];raw='Unknown file: '+raw.split(' file: ',1)[1]if missing else raw;full,ctx=R.lib(raw);require(np.isfinite(full).all()and np.max(np.abs(full))<=1.,'actual frozen observed source feature domain proof');b=0 if len(banks)==1 else ctx;counts['source_reads']+=1
       if b is None:require(old['kind']=='source_abstain'and p0['prediction']is None and not p0['authorized'],'typed missing context still exact refuse');counts['missing_context_abstain']+=1;emit(dict(kind='source_abstain',archive=sd.name,seed=key[0],world=key[1],order=key[2],phase=ph,mode=m,source=p0['id'],missing=True));continue
       bank=banks[b];x=bank.plan.values(*bank.plan.primitives(raw));require(np.array_equal(x[list(bank.plan.indices)],full[list(bank.plan.indices)]),'exact active source features');ref=np.asarray(p0['prediction']);require(old['reference_sha']==sha(ref.tobytes()),'exact R16 frozen reference');y,fb,status=bank.evaluate(x,th);require(y is not None and decision(y,th)==decision(ref,th)and decision(y,th)[1]==p0['authorized'],'precomputed guard exact decision and authority');err=float(np.max(np.abs(y-ref)));maxerr=max(maxerr,err);require(err<=float(np.max(bank.bound))+1e-15,'precomputed conservative arithmetic bound')
       counts['scored']+=1;counts['fallback']+=int(fb);counts['old_fallback']+=int(old['guard_dense_fallback']);counts['raw_bit_exact']+=y.tobytes()==ref.tobytes();counts['strict_margin_near']+=int(np.min(np.abs(np.abs(ref)-1e-8))<=np.max(bank.bound));counts['authorized']+=int(p0['authorized']);c=cost[m];c['n']+=1;c['feature_multiplies']+=bank.plan.mult;c['sparse_weight_multiplies']+=bank.nweights;c['fallback_dense_multiplies']+=1544*int(fb);c['old_dense_bound_multiplies']+=1544;c['old_fallback_dense_multiplies']+=1544*int(old['guard_dense_fallback']);c['active_feature_domain_checks']+=len(bank.plan.indices);c['precomputed_guard_bound_multiplies_per_source']+=0
       emit(dict(kind='precompiled_read',archive=sd.name,seed=key[0],world=key[1],order=key[2],phase=ph,mode=m,source=p0['id'],missing=bool(missing),branch=b,reference_sha=sha(ref.tobytes()),returned_sha=sha(y.tobytes()),fallback=fb,old_fallback=old['guard_dense_fallback'],raw_bit_exact=y.tobytes()==ref.tobytes(),max_error=err,declared_bound=float(np.max(bank.bound)),authorized=p0['authorized'],actual_feature_multiplies=bank.plan.mult,actual_sparse_weight_multiplies=bank.nweights,actual_fallback_dense_multiplies=1544*int(fb)))
 require(not source_audit.readline(),'all exact R16 source receipts consumed');source_audit.close();f.close()
 # Explicit malformed feature contract check, no real source/model tuning.
 m=np.zeros((8,193));m[0,0]=1.;bad=PrecompiledBank(m);x=np.zeros(193);x[0]=1.01;require(bad.evaluate(x,None)[0]is None,'out-of-range actual feature refusal');x[0]=np.nan;require(bad.evaluate(x,None)[0]is None,'nonfinite actual feature refusal')
 timing=[]
 for m,b,t,rows in fixtures:
  prim=[b.plan.primitives(r['first'])for r in rows];refx=[R.lib(r['first'])[0]for r in rows];start=time.perf_counter()
  for _ in range(10):
   for x in refx:r=b.matrix@x
  refsec=time.perf_counter()-start;start=time.perf_counter()
  for _ in range(10):
   for z,c,nu in prim:r=b.evaluate(b.plan.values(z,c,nu),t)
  sec=time.perf_counter()-start;timing.append(dict(mode=m,n=len(prim)*10,reference_dense_score_only_seconds=refsec,compiled_feature_score_guard_seconds=sec,scope='not equal parsing/feature cost; wall microfixture, no whole owner gain'))
 (a.out/'TIMING.json').write_text(canonical(timing)+'\n');out=dict(counts=dict(counts),actual_operation_counts={m:dict(v)for m,v in cost.items()},max_sparse_error=maxerr,guard_dense_bound_multiplies_per_source=0,out_of_range_refused=True,nonfinite_refused=True,scope='immutable frozen weights precomputed conservative numerical decision guard; exact decision not necessarily exact raw score, no retraining/held selection');(a.out/'summary.json').write_text(canonical(out)+'\n');print(canonical(out))
if __name__=='__main__':main()
