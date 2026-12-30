"""Owner-free exact donor/source/runtime check before predeclared seed 4031."""
import argparse,hashlib,json
from pathlib import Path
import run_g11 as g11
from audit_independent import decode_bpe,source as verify_source_bpe
def req(v,m):
    if not v:raise RuntimeError(m)
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    A=g11.verify_pins();torch,*_=g11.rn.ar.source(a.repo.resolve(),a.assets.resolve())
    req(4031 not in g11.SEEDS and g11.SEEDS==(4013,4019,4027),"predeclared independent seed")
    req(len(A)==12 and len([r for r in A if r["split"]=="train"])==8 and len([r for r in A if r["split"]=="heldout"])==4,"frozen source split")
    from ziwago.app import tokenizer
    tokenizer._init_bpe_worker(str(a.assets/"data/gpt2/vocab.json"),str(a.assets/"data/gpt2/merges.txt"))
    vocab,merges,cache=tokenizer._worker_bpe_state()
    def exact_encode(text):
        return [i for piece in tokenizer._GPT2_PAT.findall(" "+text.strip()) for i in tokenizer._bpe_encode_piece(piece,vocab,merges,cache)]
    d=decode_bpe(a.assets/"data/gpt2/vocab.json");req(len(d)==50257,"exact full native vocabulary assets")
    schedules=[];inventory=[]
    for r in A:
        raw=r["prompt"].encode();k,span,i=g11.literal(raw)
        req(r["response"]==k[1]and r["variant"]==i,"visible source property")
        frozen=dict(r,prompt_ids=exact_encode(r["prompt"]),response_ids=exact_encode(r["response"]))
        w=verify_source_bpe(frozen,d)
        req(len(frozen["response_ids"])==1,"singleton visible property label")
        inventory.append(dict(prompt_ids=frozen["prompt_ids"],response_ids=frozen["response_ids"],independent_source_witness=w,key=r["key"],raw=r["prompt"],raw_sha=hashlib.sha256(raw).hexdigest(),split=r["split"],role=k[0],source_key=k,span=span,template=i,visible_response=r["response"]))
    for wave in (1,2,3):
        q=g11.rn.ar.lexical_schedule(A,wave);req(len(q)==24 and all(r["split"]=="train"for r in q),"fixed actual teacher schedule")
        schedules.append([r["key"]for r in q])
    meta=dict(seed=4031,arm_list=g11.ARMS,donor_commit="1dbfa15165d857758ebcba0caa091a28d31d968e",pins={m.__name__:sha for m,sha in g11.PINS.items()},
              inventory=inventory,schedules=schedules,owner_allocated=False,runtime=g11.rn.ar.RUNTIME,torch=torch.__version__,cuda_available=torch.cuda.is_available())
    with a.out.open("x")as f:json.dump(meta,f,sort_keys=True,indent=2,allow_nan=False)
if __name__=="__main__":main()
