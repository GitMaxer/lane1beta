"""Fresh preregistered Wave18H2 mechanical calibration on corrected source split.
Do not start native candidate training unless independent source CAL qualifies.
The held labels are not used in axial calibration. Native source-bound full
vocabulary comparisons reuse exactly the verified pristine owner.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
from ..blue_wave17_native_policy import native_profiles
from ..blue_wave18_ca3_source_gate.balanced_design import balanced
from ..blue_wave17_content_credit.audit import observing
from .source_centered import audit
from .centered_native import run as compare

SEEDS=(11273,11279)
def run(seed,assets,outdir,mode):
    assert seed in SEEDS,'predeclared fresh seed'
    outdir.mkdir(parents=True,exist_ok=True);trace=outdir/'calibration.trace.jsonl';raw=outdir/'calibration.json';proof=outdir/'proof.json'
    old=native_profiles.design;native_profiles.design=balanced
    try:
        if mode=='calibrate':
            with observing(trace):native_profiles.run(seed,assets,raw,('stock',),1,profile='fullwindow_bank')
            x=json.loads(raw.read_text());a=x['arms']['stock'];r=dict(seed=seed,pristine=x['pristine'],source=x['source']['source_model'],held_transversal=x['source']['held_transversal'],trace_sha=sha256(trace.read_bytes()).hexdigest(),native_ticks=a['train_ticks']+a['pre']['physical_ticks']+a['post']['physical_ticks'])
            try:
                _,m=audit(trace,seed);r.update(qualified=m['qualified'],metrics=m)
            except ValueError as e:r.update(qualified=False,reason=str(e))
            proof.write_text(json.dumps(r,indent=2));print(r)
        else:
            r=json.loads(proof.read_text());assert r['qualified'],'fresh physical CAL refused';compare(seed,assets,trace,outdir/'comparison',r)
    finally:native_profiles.design=old
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--outdir',type=Path,required=True);p.add_argument('--mode',choices=('calibrate','compare'),required=True);a=p.parse_args();run(a.seed,a.assets,a.outdir,a.mode)
