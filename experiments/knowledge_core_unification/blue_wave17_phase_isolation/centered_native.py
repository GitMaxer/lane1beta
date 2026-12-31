"""Wave18H3: actual native phase-aware source common-mode test.

Exploratory 11261 uses archived physical CAL (not a fresh confirmatory gate).
One stock, one centered, one random rank-one and one FIT-energy scalar arm,
same seed, same 516x50257 W, same ordinary source-bound native lessons. Actual
W path is reported, not assumed equal. Scalar is symmetric but not rank-one.
"""
import argparse,json,contextlib,weakref,math
from pathlib import Path
from functools import wraps
from hashlib import sha256
import numpy as np
import torch
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ..blue_wave17_native_policy import native_profiles
from .projection import typed_mask,scoped as phase_scope
from .source_centered import audit,scoped as center_scope

@contextlib.contextmanager
def dose_scope(seed,scale,receipt):
    assert 0<scale<=1
    state=weakref.WeakKeyDictionary()
    with phase_scope('phase_split',seed,receipt):
        pred=SpikingLanguageLoop.predict;dec=SpikingLanguageLoop.decoder_input
        @wraps(pred)
        def predict(self,cortical_out,token_ids,mode=None):
            phase=getattr(cortical_out,'language_onset',None)
            if type(phase)is bool:state[self]=phase
            return pred(self,cortical_out,token_ids,mode)
        @wraps(dec)
        def decode(self,vector):
            v=dec(self,vector)
            if state.get(self)is not True:return v
            z=v*scale;receipt.append(dict(kind='actual_onset_decode',mode='scalar_dose',input_norm=float(v.detach().float().norm()),output_norm=float(z.detach().float().norm())))
            return z
        SpikingLanguageLoop.predict=predict;SpikingLanguageLoop.decoder_input=decode
        try:yield
        finally:SpikingLanguageLoop.predict=pred;SpikingLanguageLoop.decoder_input=dec

def run(seed,assets,trace,outdir,proof=None):
    assert seed in (11261,11273,11279),'predeclared centered seeds'
    if seed!=11261:
        assert proof is not None and proof['seed']==seed and proof['trace_sha']==sha256(trace.read_bytes()).hexdigest() and proof['qualified'],'fresh independent physical calibration gate'
    outdir.mkdir(parents=True,exist_ok=True)
    u,cal=audit(trace,seed);assert cal['qualified'],'physical CAL refused'
    # Random direction fixed before read; exact rank control, not equal dose.
    mask=typed_mask(seed+291);v=np.random.default_rng(seed+907).normal(size=len(mask))*mask;v/=np.linalg.norm(v)
    scale=math.sqrt(cal['fit']['energy_retained'])
    result=dict(seed=seed,scope='exposed_archive_exploratory_not_confirmatory'if seed==11261 else 'fresh_source_disjoint_calibration',calibration=cal,source_trace_sha=sha256(trace.read_bytes()).hexdigest(),axis_sha=sha256(u.astype('<f8').tobytes()).hexdigest(),random_axis_sha=sha256(v.astype('<f8').tobytes()).hexdigest(),fit_energy_scale=scale,arms={})
    def save(): (outdir/'summary.json').write_text(json.dumps(result,indent=2))
    save()
    for mode in ('stock_phase','centered','random_rank1','scalar_dose'):
        receipt=[];cm=dose_scope(seed+291,scale,receipt)if mode=='scalar_dose'else center_scope(seed+291,v if mode=='random_rank1'else u,'stock'if mode=='stock_phase'else 'centered',receipt)
        raw=outdir/(mode+'.json')
        with cm:native_profiles.run(seed,assets,raw,('bound',),3,profile='fullwindow_bank')
        (outdir/(mode+'.phase.json')).write_text(json.dumps(receipt,indent=2))
        x=json.loads(raw.read_text());a=x['arms']['bound'];assert x['status']=='complete'
        if 'pristine'in result:assert x['pristine']==result['pristine'],'same initial native owner'
        if proof is not None:assert x['pristine']==proof['pristine'],'same calibrated initial owner'
        result['pristine']=x['pristine']
        path=sum(float(w['spiking_readout_applied_delta_norm_sum'])for w in a['weights'])
        norms=[r for r in receipt if r.get('kind')=='actual_onset_decode']
        result['arms'][mode]=dict(onset_decode_count=len(norms),onset_input_norm_sum=sum(r['input_norm']for r in norms),onset_output_norm_sum=sum(r['output_norm']for r in norms),post=a['post']['completed_correct'],eos=a['post']['learned_eos'],train=sum(r['completed_correct']for r in a['post']['rows']if r['family_id']=='train'),newform=sum(r['completed_correct']for r in a['post']['rows']if r['family_id']=='newform'),newpair=sum(r['completed_correct']for r in a['post']['rows']if r['family_id']=='newpair'),actual_ticks=a['train_ticks']+a['pre']['physical_ticks']+a['post']['physical_ticks'],W_path=path,raw_sha256=sha256(raw.read_bytes()).hexdigest())
        save()
    result['status']='complete';save()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--outdir',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.trace,a.outdir)
