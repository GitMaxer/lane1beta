"""Reconstruct sparse imprint metadata from actual training-only provenance."""
import gzip,hashlib,json
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256 as sha
from ziwago.cognition.language.parts.readout_math import ReadoutMath
root=Path(__file__).parent
def mix_bits(i):
 raw=str(i).encode('ascii');r=[]
 for j in range(3):
  b=int.from_bytes(hashlib.blake2b(raw+bytes([j]),digest_size=8,person=b'CA3-address-v1').digest(),'little')%2048
  while b in r:b=(b+1)%2048
  r.append(b)
 return tuple(sorted(r))
def mixed_sdr(token_ids,normalize=True):
 out=torch.zeros(2048,dtype=torch.float32)
 for tid in token_ids:out[list(mix_bits(int(tid)))]=1.
 return torch.nn.functional.normalize(out+1e-8,p=2,dim=0) if normalize else out
def receipts(seed,arm):
 tag=f'{seed}-{arm}'
 p=root/f'{tag}-results'/f'{tag}-trace.jsonl.gz'
 n=[json.loads(l)for l in gzip.open(p,'rt')]
 return [z for z in n if z['stage']=='imprint']
def replay(sequence,law,expected=None):
 bank=torch.empty((0,2048),dtype=torch.float32);usage=torch.ones(2048,dtype=torch.float32);matches=0
 for i,z in enumerate(sequence):
  if expected is not None:assert sha(bank)==expected[i]['before']['sdr_sha']
  a=law(z['stimulus_content_ids'],normalize=False);b=law(z['response_content_ids'],normalize=False)
  bi=torch.clamp(a+.95*b,max=1.2);usage.add_((bi>0).float()*.25)
  j=z['pole']
  if z['created']:
   assert j==len(bank)<4096;bank=torch.cat([bank,bi.unsqueeze(0)],dim=0)
  else:
   assert 0<=j<len(bank)<4096;bank[j]=torch.max(bank[j],bi)
  if expected is not None:
   assert sha(bank)==expected[i]['after']['sdr_sha'];matches+=1
 return bank,usage,matches
def validate(seed):
 stock,mixed=[receipts(seed,m)for m in ('stock','mixed')];assert len(stock)==len(mixed)==72
 keys=('wave','pair_index','source_ids','stimulus_content_ids','response_content_ids','q_sha','pole','created')
 assert all(all(a[k]==b[k]for k in keys)for a,b in zip(stock,mixed))
 assert all(a['after']['dense_sha']==b['after']['dense_sha']and a['after']['trace_sha']==b['after']['trace_sha']for a,b in zip(stock,mixed))
 stock_result=replay(stock,ReadoutMath.compute_cortical_sdr2048,stock)
 mixed_result=replay(stock,mixed_sdr,mixed)
 return {'seed':seed,'native_imprints':len(stock),'stock':{'bank_sha':sha(stock_result[0]),'usage_sha':sha(stock_result[1]),'exact_receipts':stock_result[2]},'migrated':{'bank_sha':sha(mixed_result[0]),'usage_sha':sha(mixed_result[1]),'exact_receipts':mixed_result[2]},'dense_sha':stock[-1]['after']['dense_sha'],'trace_sha':stock[-1]['after']['trace_sha']}
if __name__=='__main__':print(json.dumps([validate(s)for s in (2099,2111)],indent=2))
