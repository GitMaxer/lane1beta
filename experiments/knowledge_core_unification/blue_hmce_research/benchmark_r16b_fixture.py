#!/usr/bin/env python3
"""Bounded equal-feature+score microfixture timing, no model selection or native owner."""
import argparse,gzip,json,time
from pathlib import Path
import numpy as np
import adaptive_family_geometry as R
from compile_frozen_monomials import FAMILIES,decision
from precomputed_sparse_guard import PrecompiledBank
from source_protocol_common import canonical,require

def full(z,c,nu):
 p=np.array([z[i]*z[j]for i,j in R.PAIRS]);t=np.array([z[i]*z[j]*z[k]for i,j,k in R.TRIPLES]);b=np.r_[z,p,t];return np.r_[b,c*b,nu,1.]
def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--sources',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=json.loads(a.sources.read_text())[:64];out=[];seen=set()
 for l in gzip.open(a.archive,'rt'):
  r=json.loads(l)
  if r['kind']!='cal_family'or r['phase']!=1 or r['world']!='mixed_nonlinear'or r['seed']!=6791 or r['mode']not in FAMILIES or r['mode']in seen:continue
  seen.add(r['mode']);mat=np.array(r['matrix'])[0];bank=PrecompiledBank(mat);t=r['gate']['selected']['threshold']if r['gate'].get('selected')else None;pr=[]
  # Same already-decoded FIT source primitives in both paths; no parsing/hash
  # asymmetry. Reference feature library values include all nuisance sites.
  for x in rows:
   z,c,nu=bank.plan.primitives(x['first']);fullx,_=R.lib(x['first']);nu=fullx[184:192].copy();pr.append((z,c,nu));ref=mat@full(z,c,nu);y,fb,st=bank.evaluate(bank.plan.values(z,c,nu),t);require(decision(y,t)==decision(ref,t),'actual fixture parity')
  def bench(fn):
   ts=[]
   for _ in range(3):
    start=time.perf_counter()
    for _ in range(20):
     for z,c,nu in pr:fn(z,c,nu)
    ts.append(time.perf_counter()-start)
   return float(np.median(ts)),ts
  reference,rt=bench(lambda z,c,nu:mat@full(z,c,nu));guarded,gt=bench(lambda z,c,nu:bank.evaluate(bank.plan.values(z,c,nu),t));out.append(dict(mode=r['mode'],calls_per_round=len(pr)*20,reference_full_feature_dense_seconds=reference,reference_rounds=rt,compiled_feature_sparse_guard_seconds=guarded,compiled_rounds=gt,scope='same source primitives, includes feature math + score + numerical guard; no parse/hash, not whole native owner'))
 require(len(out)==3,'all three predeclared modes fixture');a.out.write_text(canonical(out)+'\n');print(canonical(out))
if __name__=='__main__':main()
