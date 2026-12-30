"""Full actual zero-base matrix hash reconstruction and exact sparse source score."""
import argparse,hashlib,json,sys
from pathlib import Path
import torch
from ziwago.organism.trainer_handoff import data_sha256
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y129"),str(ROOT/"y133")]
from audit_apical import arr,audit_step
from sparse_source_bank import SparseSourceBank
def req(v,m):
 if not v:raise ValueError(m)
def run(raw,proof):
 H=hashlib.sha256();W=None;bank=None;E=[];group=[];pre=None;checks=0;t=None
 for l in raw.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="actual_apical_sparse_update":
   if W is None:
    W=torch.zeros((8192,256),dtype=torch.float32)
    req(data_sha256(W)==d["w_before"],"exact full original zero-base matrix digest, not imputed")
    bank=SparseSourceBank(W,d["active_tokens"])
   if not group:pre=W.clone()
   rows=arr(d["rows"]);before=torch.stack([arr(x)for x in d["weights_before"]]);after=torch.stack([arr(x)for x in d["weights_after"]]);n=len(d["active_tokens"])
   req(tuple(d["active_tokens"])==bank.vocab and data_sha256(W)==d["w_before"]and torch.equal(W[rows,:n],before),"exact original complete matrix before actual edit");checks+=1
   W[rows,:n]=after
   req(data_sha256(W)==d["w_after"],"exact entire represented matrix after actual edit");checks+=1
   E.append(d);group.append(d)
  elif st=="actual_swr_callback":
   req(len(group)==2 and group[0]["w_before"]==d["w_before"]and group[-1]["w_after"]==d["w_after"]and d["apical_updates"]==2,"exact actual two-position callback")
   for s in group:audit_step(s,d)
   bank.append(d["row"],pre,W);group=[];pre=None
  elif st=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and len(E)==8 and len(bank.rows)==4 and not group and proof["status"]=="INDEPENDENT_Y129_APICAL_SPARSE_CHAIN_PASS"and H.hexdigest()==proof["raw_sha256"],"complete independently qualified actual sparse receipt")
 bank.verify(W);R=[];n=len(bank.vocab)
 for d in E:
  code=torch.zeros(8192,dtype=torch.float32);ix=arr(d["rows"]);v=arr(d["drives"]);code[ix]=v
  for source in sorted(bank.rows):
   for scale in (.3,1.,1.7):
    whole=bank.base.double();whole[bank.rows[source]]+=scale*bank.delta[source];whole=whole.to(bank.base)
    expected=float(d["replay_gain"])*(v@whole[:, :n].index_select(0,ix))
    actual,rows,intersection=bank.score(source,code,d["replay_gain"],scale)
    req(torch.equal(actual,expected)and torch.equal(rows,ix),"exact sparse source score vs full represented matrix")
    R.append(dict(cue_source=d["source"],cue_position=d["position"],delta_source_row=source,scale=scale,intersection=intersection,exact=True))
 return dict(status="EXACT_FULL_ACTUAL_APICAL_MATRIX_AND_SPARSE_ATTRIBUTION",seed=t["seed"],raw_sha256=H.hexdigest(),initial_shape=list(bank.base.shape),initial_weight_sha=data_sha256(bank.base),final_weight_sha=data_sha256(W),full_matrix_hash_checks=checks,actual_native_updates=len(E),source_rows={str(k):len(v)for k,v in bank.rows.items()},sparse_delta_bytes=bank.bytes(),hypothetical_dense_delta_bytes=len(bank.rows)*bank.base.numel()*8,base_bytes=bank.base.numel()*bank.base.element_size(),equivalence_checks=len(R),records=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("proof",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw,json.loads(a.proof.read_text()))
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print({k:v for k,v in r.items()if k!="records"})
if __name__=="__main__":main()
