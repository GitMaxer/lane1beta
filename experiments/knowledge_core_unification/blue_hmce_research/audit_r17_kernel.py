#!/usr/bin/env python3
"""Independent exact R17 vs frozen R16b receipt join; no model/owner."""
import argparse,collections,gzip,json
from pathlib import Path
from source_protocol_common import canonical,require

def k(r):return(r['archive'],r['seed'],r['world'],tuple(r['order']),r['phase'],r['mode'],r.get('source'),r.get('missing'))
def main():
 p=argparse.ArgumentParser();p.add_argument('--r16b',required=True,type=Path);p.add_argument('--r17',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();old={}
 for l in gzip.open(a.r16b,'rt'):
  r=json.loads(l);key=k(r);require(key not in old,'unique R16b frozen receipt');old[key]=r
 counts=collections.Counter();maxerr=0.
 for l in gzip.open(a.r17,'rt'):
  r=json.loads(l);key=k(r);require(key in old,'exact R16b reference receipt join');p0=old.pop(key)
  if r['kind']=='kernel_plan':require(p0['kind']=='precompiled'and p0['matrix_sha']==r['matrix_sha']and p0['bounds']==r['bound']and p0['weight_multiplies']==r['weights'],'actual frozen weights/bounds/plan');counts['plan']+=1
  elif r['kind']=='source_abstain':require(p0['kind']=='source_abstain','same typed missing source refusal');counts['missing']+=1
  else:
   require(p0['kind']=='precompiled_read'and p0['reference_sha']==r['reference_sha']and p0['authorized']==r['authorized']and p0['fallback']==r['fallback'],'same original source reference, actual decision authority and numerical fallback');require(r['max_error']<=p0['declared_bound']+1e-15,'compiled arithmetic bound');counts['scored']+=1;counts['fallback']+=int(r['fallback']);counts['raw_bit_exact_to_dense']+=int(r['raw_bit_exact']);counts['raw_bit_exact_to_python_sparse_guard']+=int(r['compiled_sha']==p0['returned_sha']);counts['authorized']+=int(r['authorized']);maxerr=max(maxerr,r['max_error'])
 require(not old,'all frozen source receipts consumed');out=dict(counts=dict(counts),max_error=maxerr,interpretation='exact source/reference/authority/fallback join; raw-score equivalence separately counted');a.out.write_text(canonical(out)+'\n');print(canonical(out))
if __name__=='__main__':main()
