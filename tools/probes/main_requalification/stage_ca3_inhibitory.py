"""Stage exact-main real CA3 source-calibrated inhibitory recall without tracked edits."""
from pathlib import Path
import argparse
from tools.probes.main_requalification.stage_resource_homeostasis import stage_more,ROOT
def stage(target):
    stage_more(target);pkg=target/"tools/probes/deep_research"
    def put(src,dst,replacements=()):
        if dst.exists():raise ValueError("refuse overwrite")
        s=(ROOT/src).read_text()
        for a,b in replacements:s=s.replace(a,b)
        dst.write_text(s)
    for name in ("nmnist_events","causal_gain","storkey_ca3","ca3_inhibitory_bias"):
        put(f"ziwago/research/{name}.py",pkg/(name+".py"))
    put("tests/test_research_ca3_inhibitory_bias.py",target/"tests/test_main_ca3_inhibitory_bias.py",(("ziwago.research.","tools.probes.deep_research."),))
    src=(ROOT/"tools/probes/deep_research_v_ca3_inhibitory_calibration.py").read_text()
    helper=(ROOT/"tools/probes/deep_research_v_dg_threshold_homeostasis.py").read_text();i=helper.index("@torch.no_grad()\ndef collect");j=helper.index("@torch.no_grad()\ndef run",i)
    src=src.replace("parents[2]","parents[3]").replace("ziwago.research.","tools.probes.deep_research.")
    src=src.replace("from tools.probes.deep_research_v_nmnist_transfer import manifest\nfrom tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions\n","").replace("from tools.probes.deep_research_v_dg_threshold_homeostasis import collect",helper[i:j])
    src=src.replace("def run(path,ex,hashes,seed):","def run(path,prior,seed):")
    a=src.index('    with zipfile.ZipFile');b=src.index('            if a is None:continue',a)
    src=src[:a]+'''    with zipfile.ZipFile(path/"Train.zip") as f:
        for record in prior["inventory"]:
            name=record["index"];raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h!=record["sha256"] or rc["cropped"]:raise RuntimeError("matched recording drift")
            stream=normalize_stream(x,"channel_fast");a,u=collect(owner,snap,sha,stream,threshold);ticks+=len(stream)
            role=record["role"];inv.append(record)
            if (a is None)!=(role=="unusable"):raise RuntimeError("matched native source availability drift")
''' + src[b:]
    src=src.replace('q.add_argument("--prior-dir",type=Path,required=True)','q.add_argument("--matched-inventory",type=Path,required=True)')
    src=src.replace('m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]','prior=json.loads(a.matched_inventory.read_text());m=prior["asset_hashes"];runs=[];rows=[]\n    for split,r in m.items():\n        h=hashlib.sha256()\n        with (a.assets/(split+".zip")).open("rb") as f:\n            for block in iter(lambda:f.read(1024*1024),b""):h.update(block)\n        if h.hexdigest()!=r["sha256"]:raise ValueError("matched archive drift")')
    src=src.replace('for seed in (3923,3929):\n        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,r["selected"],flush=True)','for p in prior["runs"]:\n        seed=p["seed"];r=run(a.assets,p,seed);rows.extend(r.pop("rows"));runs.append(r);print(seed,r["selected"],flush=True)').replace('prior_files=prior','matched_source=str(a.matched_inventory),repeat_source_intentional=True')
    p=pkg/"ca3_inhibitory_main_panel_v255.py"
    if p.exists():raise ValueError("refuse overwrite")
    p.write_text(src)
if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("target",type=Path);stage(q.parse_args().target.resolve())
