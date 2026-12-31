"""Fresh11279 attenuated common-mode candidate after full deletion adverse11273.
Run only after fresh physical calibration, unchanged FIT/CAL gate. The degree
of attenuation is determined from FIT energy alone to retain >=70% measured
FIT ONSET energy; not selected from free native output. Controls preserve
full-vocabulary and ordinary native credit, record actual dose and availability.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..blue_wave17_native_policy import native_profiles
from ..blue_wave18_ca3_source_gate.balanced_design import balanced
from .projection import typed_mask
from .source_centered import audit
from .partial_centered import scoped,attenuation

def run(seed,assets,caldir,outdir):
    assert seed==11279,'predeclared fresh partial candidate seed'
    proof=json.loads((caldir/'proof.json').read_text());trace=caldir/'calibration.trace.jsonl'
    assert proof['seed']==seed and proof['qualified'] and proof['trace_sha']==sha256(trace.read_bytes()).hexdigest(),'fresh mechanical CAL gate'
    u,m=audit(trace,seed);assert m==proof['metrics'],'exact physical calibration proof'
    a=attenuation(m['fit']['energy_retained']);mask=typed_mask(seed+291);v=np.random.default_rng(seed+907).normal(size=len(mask))*mask;v/=np.linalg.norm(v)
    # Exact expected scalar FIT energy; at most 70% loss bound, no HELD tuning.
    gain=math.sqrt(1-(2*a-a*a)*(1-m['fit']['energy_retained']))
    result=dict(seed=seed,pristine=proof['pristine'],attenuation=a,scalar=gain,calibration=proof,arms={},scope='fresh_partial_source_independent_fit_energy_floor')
    outdir.mkdir(parents=True,exist_ok=True)
    def save():(outdir/'summary.json').write_text(json.dumps(result,indent=2))
    save();old=native_profiles.design;native_profiles.design=balanced
    try:
        for mode in ('stock','partial','random','dose'):
            rec=[];raw=outdir/(mode+'.json')
            with scoped(seed+291,v if mode=='random'else u,a,mode,rec,scalar=gain):native_profiles.run(seed,assets,raw,('bound',),3,profile='fullwindow_bank')
            (outdir/(mode+'.phase.json')).write_text(json.dumps(rec,indent=2));x=json.loads(raw.read_text());assert x['status']=='complete' and x['pristine']==proof['pristine'],'same verified initial owner';arm=x['arms']['bound'];p=arm['post'];norms=[r for r in rec if r.get('kind')=='actual_onset_decode']
            result['arms'][mode]=dict(post=p['completed_correct'],eos=p['learned_eos'],train=sum(r['completed_correct']for r in p['rows']if r['family_id']=='train'),newform=sum(r['completed_correct']for r in p['rows']if r['family_id']=='newform'),newpair=sum(r['completed_correct']for r in p['rows']if r['family_id']=='newpair'),eventless_count=sum(r['eventless_decisions']for r in p['rows']),actual_ticks=arm['train_ticks']+arm['pre']['physical_ticks']+p['physical_ticks'],W_path=sum(w['spiking_readout_applied_delta_norm_sum']for w in arm['weights']),onset_input_norm_sum=sum(r['before']for r in norms),onset_output_norm_sum=sum(r['after']for r in norms),raw_sha256=sha256(raw.read_bytes()).hexdigest());save()
        result['status']='complete';save()
    finally:native_profiles.design=old
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--caldir',type=Path,required=True);p.add_argument('--outdir',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.caldir,a.outdir)
