#!/usr/bin/env python3
"""Actual native source owner/API admission before any experimental training."""
import argparse,json,sys,tempfile
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/"tests")]
from tools.probes.deep_research_v_public_bpe import check_assets,construct
from tools.probes.deep_research_v_context_native_veto import observe
from ziwago.research.native_acceptance_contracts import require_vote_ancestry_contract,explicit_keyword_contract
from ziwago.organism.trainer_handoff import data_sha256
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--assets",type=Path,required=True);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args();torch.set_num_threads(1);check_assets(a.assets)
    with tempfile.TemporaryDirectory(prefix="lane-source-admission-") as directory:
        c=construct(a.assets,5771,Path(directory),False)
        try:
            before=data_sha256(c.export_runtime_state());t=c.chemistry.tick
            r=explicit_keyword_contract(c._episodic_language_votes,("capture_vote_ancestry",))
            try:require_vote_ancestry_contract(c)
            except ValueError as exc:
                if r["explicit_supported"]:raise
                try:
                    with observe(c,"adaptive",None,[],[],{},[],None,set()):raise RuntimeError("unsupported experiment admitted")
                except ValueError:pass
                else:raise RuntimeError("unsupported observation")
                r["early_refusal"]=str(exc)
            else:
                if not r["explicit_supported"]:raise RuntimeError("unsupported owner admitted")
                r["early_refusal"]=None
            if data_sha256(c.export_runtime_state())!=before or c.chemistry.tick!=t:raise RuntimeError("actual API admission mutated native state")
            r.update(actual_owner_state_sha256=before,actual_training_ticks=0,actual_native_state_unchanged=True,release_permitted=False)
            a.output_dir.mkdir(parents=True,exist_ok=True);(a.output_dir/"summary.json").write_text(json.dumps(r,indent=2)+"\n");print(r,flush=True)
        finally:c.close()
if __name__=="__main__":main()
