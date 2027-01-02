"""Detached exact writer hash cross-check over actual archived observations."""
import argparse,copy,json
from pathlib import Path
from bind_hashes import validated_witness
from ledger import replay_ledger
def run(a):
 out={}
 for file in a.inputs:
  d=json.loads(file.read_text());n=bad=0;rows=0
  for x in d['runs']:
   if not x['tag']:continue
   w={int(k):v for k,v in x['witness'].items()};r=x['rows'];replay_ledger(x['run'],r);rows+=len(r)
   good=validated_witness(r,w);assert good==w;n+=len(w)
   # Every single digest tamper on each actual writer witness must fail.
   for eid in w:
    for i in range(5):
     v=dict(w);v[eid]=dict(w[eid],hashes=list(w[eid]['hashes']));v[eid]['hashes'][i]='0'*64
     assert eid not in validated_witness(r,v);bad+=1
  out[file.name]=dict(observations=rows,verified_witnesses=n,digest_tamper_rejected=bad)
 a.out.write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
