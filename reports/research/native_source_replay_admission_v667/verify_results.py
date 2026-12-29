"""Actual source rehearsal control; exact full/early native capture verifier."""
import importlib.util
import json
from pathlib import Path
base=Path(__file__).resolve().parent
prior=base.parent/"native_source_early_reject_v666"
spec=importlib.util.spec_from_file_location("v666_verify",prior/"verify_results.py")
v666=importlib.util.module_from_spec(spec);spec.loader.exec_module(v666)
def verify(path):
    out=v666.verify(path,expected_candidate_mode="source_replay_one")
    d=json.loads(path.read_text())
    out["candidate_mode"]="source_replay_one"
    out["source_replay_lesson"]=d["source_replay_lesson"]
    out["genuine_candidate_state_changed"]=d["candidate_pins"]["owner"]!=d["capture"]["pre"]["pins"]["owner"]
    if not out["genuine_candidate_state_changed"]:raise ValueError("source rehearsal did not advance candidate owner")
    return out
if __name__=="__main__":
 print(json.dumps({p.stem:verify(p) for p in sorted(base.glob("seed-*.json"))},indent=2))
