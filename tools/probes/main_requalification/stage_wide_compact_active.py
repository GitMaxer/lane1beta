"""Stage exact-main compact-only wide native source replay with no tracked edits."""
from pathlib import Path
import argparse
from tools.probes.main_requalification.stage_packed_resource_clock import stage_packed,ROOT
def stage(target):
    stage_packed(target);pkg=target/"tools/probes/deep_research"
    def put(src,dst,replacements=()):
        if dst.exists():raise ValueError("refuse overwrite")
        s=(ROOT/src).read_text()
        for a,b in replacements:s=s.replace(a,b)
        dst.write_text(s)
    for name in ("packed_effective_buffer","compact_only_synapse","compact_active_drive","nmnist_events"):
        put(f"ziwago/research/{name}.py",pkg/(name+".py"))
    for name in ("compact_only_synapse","compact_active_drive"):
        put(f"tests/test_research_{name}.py",target/f"tests/test_main_{name}.py",(("ziwago.research.","tools.probes.deep_research."),))
    src=(ROOT/"tools/probes/deep_research_v_wide_compact_active_drive.py").read_text()
    src=src.replace("parents[2]","parents[3]").replace("ziwago.research.","tools.probes.deep_research.")
    src=src.replace("from tools.probes.deep_research_v_nmnist_transfer import manifest\nfrom tools.probes.deep_research_v_residual_delay_predictor import prior_exclusions\n","")
    src=src.replace("def run(path,ex,hashes,seed):","def run(path,prior,seed):")
    a=src.index('    with zipfile.ZipFile');b=src.index('            for width in WIDTHS:',a)
    src=src[:a]+'''    with zipfile.ZipFile(path/"Train.zip") as f:
        for record in prior["inventory"]:
            name=record["index"];raw=f.read(name);h=hashlib.sha256(raw).hexdigest();x,rc=event_bins(raw)
            if h!=record["sha256"] or rc["cropped"] or data_sha256(x)!=record["input_sha256"]:raise RuntimeError("matched recording drift")
            inv.append(record)
''' + src[b:]
    src=src.replace('q.add_argument("--prior-dir",type=Path,required=True)','q.add_argument("--matched-inventory",type=Path,required=True)')
    src=src.replace('m=manifest(a.assets);ex,hashes,prior=prior_exclusions(a.prior_dir,m);runs=[];rows=[]','prior=json.loads(a.matched_inventory.read_text());m=prior["asset_hashes"];runs=[];rows=[]\n    for split,r in m.items():\n        h=hashlib.sha256()\n        with (a.assets/(split+".zip")).open("rb") as f:\n            for block in iter(lambda:f.read(1024*1024),b""):h.update(block)\n        if h.hexdigest()!=r["sha256"]:raise ValueError("matched archive drift")')
    src=src.replace('for seed in (3869,3881):\n        r=run(a.assets,ex,hashes,seed);rows.extend(r.pop("rows"));runs.append(r);ex.update(i["index"] for i in r["inventory"]);print(seed,flush=True)','for p in prior["runs"]:\n        seed=p["seed"];r=run(a.assets,p,seed);rows.extend(r.pop("rows"));runs.append(r);print(seed,flush=True)').replace('prior_files=prior','matched_source=str(a.matched_inventory),repeat_source_intentional=True')
    p=pkg/"wide_compact_active_main_panel_v246.py"
    if p.exists():raise ValueError("refuse overwrite")
    p.write_text(src)
if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("target",type=Path);stage(q.parse_args().target.resolve())
