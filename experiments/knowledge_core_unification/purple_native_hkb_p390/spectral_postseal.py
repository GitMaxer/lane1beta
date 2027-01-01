"""Read-only triadic unqualified terminal first native loss, matched physical recovery control."""
import argparse,functools,json,random
from pathlib import Path
import numpy as np
from . import continuation as panel
from .spectral_birth import SEEDS,OLD,OLD_HELD,A,B
from .exposed_requal import SOURCE
from .margin_observer import observe
from .exposed_requal import sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

def runarm(core,torch,arm):
    life=core._require_life();cls=type(life);orig=cls.present
    flat=type(core);comp0=flat._language_token_components
    contonly=arm.startswith('cont2');sham=arm.endswith('sham');cap=0 if arm=='stock' else 2
    pulses=[];positions=[];position=None
    @functools.wraps(comp0)
    def components(self,q_vec,prefix,pos,*args,**kw):
        nonlocal position
        if self is not core:return comp0(self,q_vec,prefix,pos,*args,**kw)
        previous=position;position=int(pos)
        if contonly and position==0 and kw.get('mesh_recovery_extra_windows',0):
            kw['mesh_recovery_extra_windows']=0
        positions.append({'position':position,'cap':kw.get('mesh_recovery_extra_windows',0)})
        try:return comp0(self,q_vec,prefix,pos,*args,**kw)
        finally:position=previous
    @functools.wraps(orig)
    def present(self,owner,x,*args,**kw):
        if self is life and owner is core and kw.get('token_event_at_start') is False and kw.get('dwell_refractory_continuation') is False and kw.get('plastic_override') is False:
            if contonly:assert position is not None and position>0
            y=torch.roll(x,shifts=17,dims=-1) if sham else x
            assert torch.allclose(x.norm(),y.norm(),rtol=1e-6,atol=1e-7)
            pulses.append(dict(position=position,source_sha=panel.sha(x),presented_sha=panel.sha(y),norm=float(x.norm())))
            return orig(self,owner,y,*args,**kw)
        return orig(self,owner,x,*args,**kw)
    flat._language_token_components=components;cls.present=present;panel.CAPS=(cap,)
    try:
        with observe(core)as margin_rows:
            result=panel.run(core,torch)
        result.update(arm=arm,pulses=pulses,positions=positions,actual_margin_rows=margin_rows)
        return result
    finally:
        flat._language_token_components=comp0;cls.present=orig

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','snapshot','manifest','outcome','confirmation','out'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();m=json.loads(a.manifest.read_text());q=json.loads(a.outcome.read_text());b=json.loads(a.confirmation.read_text())
 seed=q['seed'];runtime=runtime_package_sha256(a.root)
 assert seed in SEEDS and q['arm']=='fit-stop' and q['classes']==3 and runtime==SOURCE and list(runtime)==q['runtime']==m['runtime']
 assert Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 assert not m['qualified'] and not q['qualified'] and m['seed']==seed==b['seed'] and m['arm']==q['arm']==b['arm']
 assert sha(a.outcome)==m['outcome_sha'] and sha(a.confirmation)==q['confirmation_sha']==m['confirmation_sha']
 assert sha(a.snapshot)==m['snapshot_sha'] and a.snapshot.stat().st_size==m['snapshot_bytes'] and sha(Path(__file__).with_name('spectral_birth.py'))==m['script_sha']
 assert m['owner_pin']==q['final_pin']==b['pin'] and q['stop_wave']==b['wave']
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.snapshot,map_location='cpu',weights_only=False);owner_pin=obj['pin']
  assert obj['seed']==seed and owner_pin==m['owner_pin'] and data_sha256(obj['state'])==owner_pin
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  assert pin()==owner_pin
  panel.PIN=owner_pin;panel.SEED=seed;panel.CURRENT_COMMON=runtime;panel.OLD=OLD;panel.OLD_HELD=OLD_HELD;panel.A=A;panel.B=B
  expected=dict(q['groups'],confirmation=b['rows'])
  original={(g,r['source']):r for g,rs in expected.items()for r in rs}
  stock=runarm(core,torch,'stock');stockrows={(r['group'],r['source']):r for r in stock['results']};assert stockrows.keys()==original.keys()
  exact=all((r['actual'],r['eos'],r['finish'],r['physical_ticks'])==(original[k]['free_ids'],original[k]['free_eos'],original[k]['finish'],original[k]['free_physical_ticks'])for k,r in stockrows.items())
  report=dict(scope='exposed postseal triadic source first-loss diagnostic only, never qualified',classes=3,seed=seed,birth_arm=q['arm'],runtime=runtime,state_pin=owner_pin,qualification=False,stock_exact=exact,physical_ticks=stock['physical_ticks'],arms=[stock])
  if not exact:
   saved_json(a.out,report);return
  for arm in ('cap2','cap2-sham'):
   res=runarm(core,torch,arm);assert pin()==owner_pin
   report['physical_ticks']+=res['physical_ticks'];report['arms'].append(res)
  saved_json(a.out,report)
 finally:core.close()
if __name__=='__main__':main()
