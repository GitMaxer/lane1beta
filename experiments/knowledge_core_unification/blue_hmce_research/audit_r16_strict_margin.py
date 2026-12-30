#!/usr/bin/env python3
"""Verify frozen R15 score hashes, threshold/strict-margin guard, compile plan receipts."""
import argparse,collections,gzip,json
from pathlib import Path
import numpy as np
import adaptive_family_geometry as R
from compile_frozen_monomials import Plan,FAMILIES
from source_protocol_common import canonical,sha,require

def main():
 p=argparse.ArgumentParser();p.add_argument('--archives',nargs='+',type=Path,required=True);p.add_argument('--names',nargs='+',required=True);p.add_argument('--compiled',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();require(len(a.archives)==len(a.names),'archive labels');fp=gzip.open(a.compiled,'rt');counts=collections.Counter();min_margin=float('inf');maxerr=0.
 def nxt():return json.loads(next(fp))
 for archive,n in zip(a.archives,a.names):
  for line in gzip.open(archive,'rt'):
   r=json.loads(line);kind=r['kind']
   if kind=='cal_family'and r['mode']in FAMILIES:
    q=nxt();require(q['kind']=='compiled_plan'and q['archive']==n and q['seed']==r['seed']and q['world']==r['world']and q['order']==r['order']and q['phase']==r['phase']and q['mode']==r['mode'],'exact plan source/cal identity');mat=np.array(r['matrix']);br=[Plan(np.flatnonzero(np.any(M!=0,axis=0))).summary()for M in mat];u=Plan(np.flatnonzero(np.any(mat!=0,axis=(0,1)))).summary();require(q['branches']==br and q['union']==u and q['matrix_sha']==sha(mat.tobytes()),'exact support compiler replay');require(all(z['cover']['optimal']for z in br+[u]),'all pair cover proofs completed');counts['plan']+=1
   if kind!='held_after_gates':continue
   for ph in (0,1):
    for m in FAMILIES:
     for missing,rows in enumerate(r['predictions'][str(ph)][m]):
      for p0 in rows:
       q=nxt();require(q['archive']==n and q['seed']==r['seed']and q['world']==r['world']and q['order']==r['order']and q['phase']==ph and q['mode']==m and q['source']==p0['id']and q['missing']==bool(missing),'exact frozen compiled source join')
       if p0['prediction']is None:require(q['kind']=='source_abstain'and not p0['authorized'],'typed context unavailable exact abstain');counts['missing']+=1;continue
       ref=np.asarray(p0['prediction'],dtype=np.float64);require(q['kind']=='compiled_read'and q['reference_sha']==q['dense_verifier_sha']==sha(ref.tobytes())and q['authorization']==p0['authorized'],'actual frozen score/deployed authorization exact');bound=q['arithmetic_bound'];err=q['sparse_error'];require(err<=bound+1e-15,'sparse arithmetic bound');dist=float(np.min(np.abs(np.abs(ref)-1e-8)));min_margin=min(min_margin,dist);maxerr=max(maxerr,err);near=dist<=bound+1e-15;require(not near or q['guard_dense_fallback'],'strict joint-margin threshold safe even under FP arithmetic');counts['strict_margin_near']+=int(near);counts['compiled_score_exact']+=1;counts['guard_fallback']+=int(q['guard_dense_fallback']);counts['authorized']+=int(q['authorization'])
 require(not fp.readline(),'exact compiled archive consumed');fp.close();out=dict(counts=dict(counts),min_abs_distance_to_strict_margin=min_margin,max_sparse_error=maxerr,interpretation='no original strict joint score threshold crossings without exact fallback; no target or held tuning');a.out.write_text(canonical(out)+'\n');print(canonical(out))
if __name__=='__main__':main()
