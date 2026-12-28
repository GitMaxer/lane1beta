#!/usr/bin/env python3
"""Verify actual stock BPE address loss separately from trained-state experiments."""
from pathlib import Path
import argparse,json,random,shutil,sys,tempfile
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1);random.seed(5991);np.random.seed(5991);torch.manual_seed(5991)
    with tempfile.TemporaryDirectory(prefix="v599-bpe-audit-") as tmp:
        root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
        for n in ("vocab.json","merges.txt"):shutil.copyfile(a.assets/n,target/n)
        core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=5991,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            rows=[]
            for n in range(113,119):
                for kind,prompt in (("seen",f"What is the chemical symbol for element {n}?"),
                                    ("heldout",f"Which symbol denotes the element whose atomic number is {n}?")):
                    ids=core.encode_text(prompt)
                    pieces=[core.decode_token(t) for t in ids]
                    strip=" .,!?;:'()[]{}"+chr(34)
                    # In no-pole fallback the stock method filters len >= 4
                    # (distinct from its earlier clause_content_ids >= 3).
                    keep=[t for t,w in zip(ids,pieces,strict=True) if len(w.strip(strip))>=4 and w.strip(strip).lower() not in core.CONTENT_STOP] or ids
                    with core.evaluation_context():
                        q,=core.compute_clause_attractor_poles(prompt)
                        raw=core.compute_stimulus_vec64(keep)
                        rows.append(dict(kind=kind,atomic_number=n,prompt=prompt,ids=ids,pieces=pieces,
                            fallback_ids=keep,fallback_pieces=[core.decode_token(t) for t in keep],
                            fallback_input_sha256=data_sha256(raw),native_query_sha256=data_sha256(q),
                            native_pole_count=int(core.dendritic_plateau_readout.w_ca3_attractors.shape[0])))
            a.out.write_text(json.dumps(dict(rows=rows,untrained_audit=True,release_permitted=False),indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
