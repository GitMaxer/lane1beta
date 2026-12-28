#!/usr/bin/env python3
"""Read-only input coordinate diagnosis against pre-existing V607 reserves.

No new model training, no physical ticks, no changes to alignment. Explain
the previously observed difference in wording families, not a heldout test
of a newly fit rule.
"""
import argparse,json,random,shutil,sys,tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.query_preparation import phase_innovations
from tools.probes.native_margin_geometry_v597 import inventory
from tools.probes.native_phase_calibration_v607 import calibrate,heldouts

def main():
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--v607",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=[6071,6073])
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    for seed in a.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        with tempfile.TemporaryDirectory(prefix="v610-phase-audit-") as tmp:
            root=Path(tmp);target=root/"data"/"gpt2";target.mkdir(parents=True)
            for n in ("vocab.json","merges.txt"):shutil.copyfile(a.assets/n,target/n)
            core=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,
                 cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
            try:
                old,new,train,_=inventory();receipt=calibrate(core,train)
                prior=json.loads((a.v607/f"seed-{seed}-phase.json").read_text())
                if receipt["phase_map_sha256"]!=prior["sensory_calibration"]["phase_map_sha256"]:
                    raise RuntimeError("actual calibrated input digest not reproduced")
                phase=core.voice_phase_map;slot=int(torch.nonzero(phase["rms"]>0)[0])
                rows=[]
                for c in heldouts():
                    ids=core.encode_text(c.prompt);pieces=[core.decode_token(t) for t in ids]
                    vectors=torch.stack([core.get_vec64(t) for t in ids]).numpy()
                    residual,shift=phase_innovations(vectors,phase);j=slot+shift
                    # Offline compare the selected sensory token to numeric
                    # identity already explicitly present in the input, not answer.
                    n=c.case_id.split("-")[1] if c.case_id.startswith("ood-") else c.case_id.split("-")[0]
                    selected=pieces[j] if 0<=j<len(pieces) else None
                    rows.append(dict(case_id=c.case_id,prompt=c.prompt,ids=ids,pieces=pieces,shift=shift,
                          active_reference_slot=slot,selected_input_position=j,selected_input_piece=selected,
                          selected_observed_number=selected is not None and selected.strip()==n,
                          active_residual_sha256=data_sha256(torch.from_numpy(residual.copy()))))
                result=dict(seed=seed,untrained_input_audit=True,calibration_pin=receipt,rows=rows,release_permitted=False)
                (a.out/f"seed-{seed}.json").write_text(json.dumps(result,indent=2)+"\n")
                print(seed,[(i,sum(r["selected_observed_number"] for r in rows if r["case_id"].endswith("-"+str(i)) and not r["case_id"].startswith("ood-"))) for i in (0,1)],flush=True)
            finally:core.close()
if __name__=="__main__":main()
