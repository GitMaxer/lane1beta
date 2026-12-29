"""Independent native audit of guard x virtual-feedback factorial."""
import argparse,gzip,hashlib,json
from pathlib import Path
from tools.probes.cam_position_projector_credit_audit import audit as common_audit,training_audit
from tools.probes.cam_transactional_pair_credit_audit import checker as transactional_audit
from tools.probes.cam_pair_feedback_audit import feedback_audit
from tools.probes.cam_guarded_virtual_feedback_probe import MODES

def checker(f,t,mode,*,portable=False):
    result=(training_audit(f,t,mode,portable=portable) if mode==MODES[0]
            else transactional_audit(f,t,mode,portable=portable))
    result["feedback"]=(feedback_audit(f,t,mode,portable=portable) if mode in MODES[3:] else None)
    if mode in MODES[:3]:assert all("local_feedback" not in r for r in t["physical"])
    return result

def audit(raw,*,portable=False):
    result=common_audit(raw,portable=portable,modes=MODES,training_checker=checker,
        raw_status="ACTUAL_NATIVE_GUARDED_VIRTUAL_FEEDBACK",require_same_reference=False)
    for f,r in zip(raw["fixtures"],result,strict=True):
        sets={}
        for m,a in f["arms"].items():
            sets[m]={(o["key"],o["world"]) for o in a["fit"] if o["world"] in ("A","B","C") and o["conditional"][1]["eventful"]}
        base=sets[MODES[0]];deferred=sets[MODES[1]]
        for m in MODES:
            r["arms"][m]["answer_terminal_identities"]=dict(
                eventful=len(sets[m]),native_identity_retained=len(sets[m]&base),
                lost_from_native=len(base-sets[m]),recovered_deferred_missing=len((base-deferred)&sets[m]),
                new_beyond_native=len(sets[m]-base))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=gzip.decompress(a.raw.read_bytes());rows=audit(json.loads(buf))
    with a.out.open("x") as f:json.dump(dict(status="INDEPENDENT_NATIVE_GUARDED_VIRTUAL_FEEDBACK_AUDIT",
        raw_sha256=hashlib.sha256(buf).hexdigest(),rows=rows),f,indent=2,allow_nan=False)
    for r in rows:
        for mode,v in r["arms"].items():print(r["seed"],mode,v["answer_terminal_identities"],v["fit_rows"],v["natural_guards"],v["status"],v["held"]["learned_phase_aligned"],flush=True)
if __name__=="__main__":main()
