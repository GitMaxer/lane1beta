"""Fresh independent cap1 recovery validation, fixed before exposed results.
No tuning from A/B, no new knowledge acquisition.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import random
import functools
import numpy as np
from . import continuation as panel
from .birth import CURRENT_COMMON
from ..purple_hmt_native_qualification_p367 import hmt3_requal as baseline
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
SEEDS=(12613,12619)
CAPS=(0,1)


def recovery_sham(core,torch,birth_pin):
    """One fixed norm-preserving permutation of only already-silent retry cue.
    No selection by target or observed score; no injected readout or EOS.
    Match actual physical ticks per held row before comparative interpretation.
    """
    life=core._require_life();cls=type(life);orig=cls.present;observed=[]
    @functools.wraps(orig)
    def present(self,owner,x,*args,**kw):
        if self is life and owner is core and kw.get('token_event_at_start') is False and kw.get('dwell_refractory_continuation') is False and kw.get('plastic_override') is False:
            y=torch.roll(x,shifts=17,dims=-1)
            if not torch.allclose(x.norm(),y.norm(),rtol=1e-6,atol=1e-7):raise AssertionError('sham energy changed')
            observed.append({'source_sha':panel.sha(x),'sham_sha':panel.sha(y),'norm':float(x.norm())})
            return orig(self,owner,y,*args,**kw)
        return orig(self,owner,x,*args,**kw)
    cls.present=present;panel.CAPS=(1,)
    try:
        result=panel.run(core,torch)
        result.update(scope='fixed norm-preserving silent-retry cue sham, no output injection',sham_pulses=observed)
        return result
    finally:cls.present=orig;panel.CAPS=CAPS

def main():
    import torch,ziwago
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    assert runtime_package_sha256(a.root)==CURRENT_COMMON and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);c=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        birth=baseline.run(c,torch,a.seed,'prospective-fixed-recovery')
        panel.PIN=birth['final_pin'];panel.SEED=a.seed;panel.CAPS=CAPS
        result=panel.run(c,torch);result.update(scope='fresh independent fixed cap1 vs stock cap0 continuation validation; no new HKB acquisition',birth=birth,physical_ticks_including_birth=result['physical_ticks']+birth['physical_ticks'],registered_caps=CAPS)
        rows=result['results'];sham=recovery_sham(c,torch,birth['final_pin']);result['sham']=sham;result['physical_ticks_including_birth']+=sham['physical_ticks']
        counts={str(cap):{g:sum(x['correct'] for x in rows if x['cap']==cap and x['group']==g) for g in ('old','monitor','confirmation')} for cap in CAPS}
        # B is only a subsequent confirmation, never an owner selection signal.
        retained=all(not x['correct'] or y['correct'] for x,y in zip((r for r in rows if r['cap']==0 and r['group'] in ('old','monitor')),(r for r in rows if r['cap']==1 and r['group'] in ('old','monitor'))))
        qualify=counts['1']['old']==counts['1']['monitor']==6 and retained
        matched=[]
        for real,control in zip((r for r in rows if r['cap']==1),sham['results']):
            assert real['source']==control['source'] and real['group']==control['group']
            matched.append({'source':real['source'],'group':real['group'],'equal_physical_ticks':real['physical_ticks']==control['physical_ticks'],'native_correct':real['correct'],'sham_correct':control['correct'],'native_ticks':real['physical_ticks'],'sham_ticks':control['physical_ticks']})
        result.update(scores=counts,protected_old_A_retained=retained,cap1_qualified=qualify,sham_matched=matched)
        if qualify:
            # This private owner is qualified only under explicit cap1 policy.
            torch.save(dict(seed=a.seed,runtime=CURRENT_COMMON,pin=birth['final_pin'],generation_recovery_cap=1,state=c.export_runtime_state(),torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate()),a.out.with_suffix('.private.pt'))
        saved_json(a.out,result)
    finally:c.close()
if __name__=='__main__':main()
