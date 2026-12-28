#!/usr/bin/env python3
"""Fresh disjoint source IDs and raw/input hashes, official held-out splits."""
import argparse,hashlib,json,sys,zipfile
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.probes import deep_research_v_sparse_eligibility_receipt as vis,deep_research_v_shd_sparse_eligibility_receipt as aud
from tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions as vision_exclusions
from tools.probes.deep_research_v_causal_delay_motif import prior_exclusions as sound_exclusions
from ziwago.organism.trainer_handoff import data_sha256
def sha(x):return hashlib.sha256(x).hexdigest()
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);q.add_argument("--acoustic",action="store_true");a=q.parse_args();torch.set_num_threads(1)
    rng=np.random.default_rng(4897 if a.acoustic else 4891);m=(aud if a.acoustic else vis).manifest(a.assets);inventory=[];prior_inputs=set();prior_raw=set();root=ROOT/"reports/research"
    if a.acoustic:
        import h5py
        ex,prior=sound_exclusions(root,m)
        with h5py.File(a.assets/"shd_train.h5","r") as tr,h5py.File(a.assets/"shd_test.h5","r") as te:
            for sp,f in (("train",tr),("test",te)):
                for i in sorted(ex[sp]):
                    if not 0<=i<len(f["labels"]):raise RuntimeError("prior source index outside official split")
                    t=f["spikes/times"][i];u=f["spikes/units"][i];x,total,cropped=aud.event_bins(t,u)
                    prior_raw.add(data_sha256((torch.as_tensor(t),torch.as_tensor(u))));prior_inputs.add(data_sha256(x))
            labels=te["labels"][:];speakers=te["extra/speaker"][:];held=set(map(int,speakers))-set(map(int,tr["extra/speaker"][:]))
            for label in range(20):
                for i in rng.permutation([int(i) for i in np.flatnonzero(labels==label) if int(i) not in ex["test"] and int(speakers[i]) in held]):
                    i=int(i);t=te["spikes/times"][i];u=te["spikes/units"][i];x,total,cropped=aud.event_bins(t,u);r=data_sha256((torch.as_tensor(t),torch.as_tensor(u)));h=data_sha256(x)
                    if cropped or r in prior_raw or h in prior_inputs:continue
                    prior_raw.add(r);prior_inputs.add(h);inventory.append(dict(index=i,split="test",label=label,speaker=int(speakers[i]),events=total,recording_sha256=r,input_sha256=h));break
                else:raise RuntimeError(f"insufficient disjoint acoustic label {label}")
        excluded_count=sum(map(len,ex.values()))
    else:
        ex,prior_raw,prior=vision_exclusions(root,m)
        with zipfile.ZipFile(a.assets/"Train.zip") as tr,zipfile.ZipFile(a.assets/"Test.zip") as te:
            membership={"Train":set(tr.namelist()),"Test":set(te.namelist())}
            for i in sorted(z for z in ex if type(z) is str):
                sp=i.split("/")[0]
                if sp not in membership or i not in membership[sp]:raise RuntimeError(f"prior visual id missing: {i}")
                raw=(tr if sp=="Train" else te).read(i);x,rc=vis.event_bins(raw);prior_raw.add(sha(raw));prior_inputs.add(data_sha256(x))
            names=[i for i in te.namelist() if i.endswith(".bin") and i not in ex]
            for label in range(10):
                selected=0
                for i in rng.permutation(sorted(n for n in names if int(n.split("/")[1])==label)):
                    i=str(i);raw=te.read(i);r=sha(raw);x,rc=vis.event_bins(raw);h=data_sha256(x)
                    if rc["cropped"] or r in prior_raw or h in prior_inputs:continue
                    prior_raw.add(r);prior_inputs.add(h);inventory.append(dict(index=i,split="Test",label=label,events=rc["events"],sha256=r,input_sha256=h));selected+=1
                    if selected==2:break
                if selected!=2:raise RuntimeError(f"insufficient disjoint visual label {label}")
        excluded_count=len(ex)
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/"inventory.json").write_text(json.dumps(dict(asset_hashes=m,prior_files=[str(Path(p).relative_to(ROOT)) for p in prior],excluded_count=excluded_count,prior_plus_new_raw_hashes=len(prior_raw),prior_plus_new_input_hashes=len(prior_inputs),inventory=inventory,independent_recordings=True,release_permitted=False),indent=2,allow_nan=False)+"\n")
    print(len(inventory),excluded_count,flush=True)
if __name__=="__main__":main()
