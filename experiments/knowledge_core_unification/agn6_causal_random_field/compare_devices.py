"""Compare complete matched independent physical receipts; no synthetic CUDA."""
import argparse,json
from pathlib import Path

def compare(cpu,gpu):
    if cpu["device"]!="cpu" or gpu["device"]!="cuda":
        raise ValueError("actual CPU + actual CUDA receipts required")
    for k in ("seed","columns","neurons","actual_ticks","stochastic","field",
              "source_sha","cue_sha","native_weight_sha","mesh_weight_sha","torch_version"):
        if cpu[k]!=gpu[k]:raise ValueError(f"unmatched source/owner/runtime {k}")
    out={}
    for mode,c in cpu["rows"].items():
        g=gpu["rows"][mode]
        pairs=list(zip(c,g,strict=True))
        if not all(x["tick"]==y["tick"] and x["cue"]==y["cue"] for x,y in pairs):
            raise ValueError("unmatched clock/input")
        x={(r["tick"],z["zone"]):z for r in c for z in r["draws"]}
        y={(r["tick"],z["zone"]):z for r in g for z in r["draws"]}
        keys=x.keys()&y.keys()
        scores={k:sum(a[k]==b[k] for a,b in pairs)
                for k in ("route","spikes","count","mesh","final")}
        scores["ticks"]=len(pairs)
        scores["common_slots"]=len(keys)
        for k in ("background_uniform","background_mask","background_rate","ou_innovation","applied_ou_state"):
            # Native uniform hashes are absent, do not count None as a match.
            scores[k]=sum(x[i][k] is not None and x[i][k]==y[i][k] for i in keys)
        out[mode]=scores
    return dict(seed=cpu["seed"],actual_ticks=cpu["actual_ticks"]+gpu["actual_ticks"],
                cpu_cuda=out)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cpu",type=Path);p.add_argument("gpu",type=Path)
    a=p.parse_args()
    print(json.dumps(compare(json.loads(a.cpu.read_text()),json.loads(a.gpu.read_text())),indent=2))
