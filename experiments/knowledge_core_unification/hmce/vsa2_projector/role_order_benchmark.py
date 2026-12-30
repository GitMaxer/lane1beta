"""Source-disjoint authored opaque-token experiments on native base SDR views.

No full BPE vocabulary or Flat owner required. The exact native hash encoder,
base bin selection, seeded projector and project_token_to_cortex are used.
Token IDs are intentionally opaque base addresses, not text or semantic
terms. The model sees only numeric views; labels describe authored structure.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .role_order_producer import Example, sequence_feature, fit, assess

SEEDS=(8611,8623,8641)
ARMS=("stock_analog","ordered","bag","ordered_shuffled","ordered_recode",
      "topology","topology_shuffled","topology_recode")
KNOWN=((0,1,2,3,0,4,1,5),(0,1,2,3,1,4,0,5),(0,0,2,3,1,1,4,5))
ABS_UNKNOWN=((0,1,2,3,4,0,5,1),(0,1,2,0,3,4,5,1),(0,1,2,3,4,5,6,7))
TOPO_UNKNOWN=((0,1,2,3,4,5,6,7),(0,1,0,2,3,0,4,5),
              (0,1,2,3,1,4,5,6),(0,1,2,0,1,2,3,4))


def native_base_vectors(seed):
    import torch
    from ziwago.core import sdr
    torch.set_num_threads(1)
    # Exact base-only initialization fields from CompositionalVSABPEEncoder.
    # No fake token vocabulary, no BPE merge behavior exercised.
    with torch.no_grad():
        owner=object.__new__(sdr.CompositionalVSABPEEncoder)
        owner.n_base=2048;owner.n_sdr=2048;owner.n_modules=8
        owner.bins_per_module=256;owner.active_per_module=5;owner.d_out=64
        owner.hashed_sdr=sdr.HashedCorticalSDREncoder(vocab_size=50257,
                      n_sdr=2048,n_modules=8,active_per_module=5,seed=seed)
        def pin(t):return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        initial=pin(owner.hashed_sdr.micro_weights)
        dense=owner.hashed_sdr.encode_tokens(torch.arange(2048,dtype=torch.long),learn=False)
        if not bool((dense.sum(1)==40).all()):
            raise RuntimeError("native sparse code count")
        owner.base_active_bins=torch.zeros(2048,8,5,dtype=torch.uint8)
        for m in range(8):
            owner.base_active_bins[:,m,:]=dense[:,m*256:(m+1)*256].topk(5,dim=-1).indices.to(torch.uint8)
        owner.w_proj=torch.randn(64,2048,generator=torch.Generator().manual_seed(seed+19))/40**.5
        owner.module_offsets=(torch.arange(8,dtype=torch.long)*256).view(8,1)
        projection=pin(owner.w_proj)
        table=[]
        for i in range(2048):
            sparse=owner.encode_token_id(i)
            if not torch.equal(sparse,dense[i]):raise RuntimeError("base bin parity")
            table.append(owner.project_token_to_cortex(i).cpu().numpy())
        if pin(owner.hashed_sdr.micro_weights)!=initial or owner.hashed_sdr.learn_updates!=0 or pin(owner.w_proj)!=projection:
            raise RuntimeError("native encoder mutation")
    x=np.stack(table)
    return x,dict(scope="actual_native_base_sdr_and_projection_no_bpe_no_flat",
                  seed=seed,base_addresses=2048,active_per_token=40,torch=torch.__version__,
                  source_sha=sha256(Path(sdr.__file__).read_bytes()).hexdigest(),
                  micro_weights_sha=initial,projection_sha=projection,table_sha=sha256(x.tobytes()).hexdigest())


def _insert(pattern,positions):
    x=list(pattern)
    for j,p in enumerate(positions):x.insert(int(p),8+j)
    return x


def make_panels(table,seed):
    """Fixed 56/32/64 fit/cal/test groups, 12 disjoint base IDs per group."""
    if np.asarray(table).shape!=(2048,64):raise ValueError("base table shape")
    r=np.random.default_rng(seed+33001)
    ids=r.permutation(2048)[:152*12].reshape(152,12)
    if len(set(ids.ravel()))!=152*12:raise RuntimeError("source group overlap")
    output={task:{split:[] for split in ("fit","cal","test","stress")} for task in ("absolute","repeat_topology")}
    for i,base in enumerate(ids):
        split="fit" if i<56 else "cal" if i<88 else "test"
        group=f"{seed}:{i}"
        # Within each group, all known counterfactuals use identical token bag
        # and identical insertion positions. Source label never enters features.
        rng=np.random.default_rng(seed*123+i)
        positions=[int(rng.integers(1,8+j)) for j in range(4)]
        for task,patterns in (("absolute",KNOWN+ABS_UNKNOWN),("repeat_topology",KNOWN+TOPO_UNKNOWN)):
            for j,pattern in enumerate(patterns):
                label=f"type-{j}" if j<3 else None
                if task=="absolute": variants=[(split,list(pattern))]
                else:
                    # Train on lengths 8/9, held only unseen lengths 10/11/12.
                    k=i%2 if split!="test" else 2+i%3
                    variants=[(split,_insert(pattern,positions[:k]))]
                if split=="test" and task=="absolute":
                    variants.append(("stress",_insert(pattern,positions[:1])))
                for which,pat in variants:
                    source=base[pat]
                    raw_sha=sha256(source.astype("<u4").tobytes()).hexdigest()
                    x=table[source]
                    p=np.random.default_rng(seed*10000+i).permutation(len(x))
                    features={arm:sequence_feature(x,arm,permutation=p if arm.endswith("_shuffled") else None) for arm in ARMS}
                    output[task][which].append({arm:Example(group,raw_sha,view,label) for arm,view in features.items()})
    return output,dict(groups_by_split={"fit":56,"cal":32,"test":64},
        source_ids_allocated=int(ids.size),source_id_overlap=0,
        split_sha={part:sha256(ids[s:e].astype("<u4").tobytes()).hexdigest()
                   for part,s,e in (("fit",0,56),("cal",56,88),("test",88,152))})


def evaluate(table,seed):
    panels,source=make_panels(table,seed)
    result={}
    for task,data in panels.items():
        result[task]={}
        for arm in ARMS:
            slices={k:[r[arm] for r in rows] for k,rows in data.items()}
            model=fit([r for r in slices["fit"] if r.type_id is not None],slices["cal"])
            held=assess(model,slices["test"])
            result[task][arm]={"gate_enabled":model.radius is not None,"radius":model.radius,
                 "margin":model.margin,"cal_coverage":model.cal_coverage,
                 "held_gate":held["correct"]>=.8*held["known"] and not held["wrong"] and not held["accepted_unknown"],
                 "cal":assess(model,slices["cal"]),"held":held,
                 "stress":assess(model,slices["stress"]) if slices["stress"] else None}
        # Fixed coordinate permutation is an exact information-preserving
        # control; compare counts, not serialized model coefficients.
        for a,b in (("ordered","ordered_recode"),("topology","topology_recode")):
            for field in ("cal","held","stress"):
                if result[task][a][field]!=result[task][b][field]:
                    raise RuntimeError("equal-information coordinate recode changed decisions")
    return {"source":source,"tasks":result}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path);p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    a=p.parse_args()
    output={"scope":"actual_native_hash_base_views_controlled_opaque_order_not_language",
            "semantics":"candidate structural typing, no decoder/physiology/knowledge writes",
            "panels":{}}
    for seed in a.seeds:
        table,receipt=native_base_vectors(seed)
        output["panels"][str(seed)]={**evaluate(table,seed),"native":receipt}
    raw=json.dumps(output,indent=2,allow_nan=False)
    if a.out is not None:a.out.write_text(raw+"\n")
    else:print(raw)


if __name__=="__main__":main()
