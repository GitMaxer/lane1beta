"""Source-only native prototype bit-equivalence; no physical generation."""
import argparse,hashlib,json,random
from pathlib import Path
import numpy as np
from .source_calibration import fit,read
from .hkb_palette import PaletteMemory,ACQUIRE,REVISE
from .hkb_native import manifest_verify,tsha
from .exposed_requal import CHECKPOINT_SHA,OLD_PIN,SOURCE,sha
from ..purple_hmt_native_qualification_p367.birth import ASSETS,saved_json
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
FIXTURES=(('quartz','visible','quartz lamp'),('obsidian','visible','obsidian lamp'))
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','prior-native-evidence','out'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();runtime=runtime_package_sha256(a.root)
 assert runtime==SOURCE and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 assert sha(a.checkpoint)==CHECKPOINT_SHA;manifest_verify(a.root)
 prior=json.loads(a.prior_native_evidence.read_text());assert prior['seed']==12047 and prior['native_state_pin']==OLD_PIN and prior['runtime']==list(SOURCE)
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);seed=12047;random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False);assert obj['seed']==seed and obj['pin']==OLD_PIN and data_sha256(obj['state'])==OLD_PIN
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  pin=lambda:data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
  def rngpin():
   n=np.random.get_state();return (hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),tsha(torch.random.get_rng_state()),hashlib.sha256(repr((n[0],n[2:])).encode()+n[1].tobytes()).hexdigest())
  assert pin()==OLD_PIN
  before=pin();rng=rngpin();w=data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);records=[]
  with core.evaluation_context(strict_content=True):
   for width in (256,512):
    m=PaletteMemory.initial(width)
    def vectorize(source_phrase):
     # Source identity phrase only. No decoder target, answer or class input.
     v=torch.stack([core.get_vec64(t) for t in core.encode_text(source_phrase)]).sum(0);v=(v/v.norm()).detach().cpu()
     assert v.dtype==torch.float32 and v.shape==(64,)
     return tuple(float(x)for x in v)
    theta=fit(m,FIXTURES,vectorize);h=theta.fingerprint
    hashes={c:tsha(torch.tensor(v,dtype=torch.float32))for c,v in theta.prototypes}
    exact=hashes==prior['source_prototypes'];assert exact
    exemplars=[dict(source=e.subject,context=e.context,source_phrase=e.source_phrase,value=e.value,fit_generation=e.fit_generation,proof=e.proof,request_sha=e.request_sha,source_pin_digest=hashlib.sha256(repr(e.source_pins).encode()).hexdigest())for e in theta.exemplars]
    states=[]
    def cue(phase,subject,context):
     r=read(m,theta,subject,context,expected_theta_sha=h)
     states.append(dict(phase=phase,subject=subject,context=context,status=r.status,value=r.value,vector_sha=None if r.vector is None else tsha(torch.tensor(r.vector,dtype=torch.float32)),target_proof=r.target_proof,current_generation=r.current_generation,calibration_proofs=r.calibration_proofs,theta_sha=r.theta_sha,execution_permitted=r.execution_permitted))
    cue('initial','amber','visible');m.writes(ACQUIRE)
    cue('acquire','amber','visible');cue('acquire','amber','infrared');cue('acquire','jade','visible');cue('acquire','onyx','visible')
    m.writes(REVISE);cue('revise','amber','visible')
    m.revoke_one('jade','visible');cue('revoke','jade','visible')
    m.writes((('quartz','visible',8,1),));cue('calibration-revise','onyx','visible');cue('calibration-revise','amber','infrared')
    records.append(dict(width=width,theta_sha=h,source_prototypes=hashes,exact_prior_prototypes=exact,exemplars=exemplars,states=states))
  assert pin()==before and rngpin()==rng and data_sha256(core.spiking_language_loop.w_projector)==w and int(core.chemistry.tick)==tick
  saved_json(a.out,dict(scope='actual exposed native source-only calibration equivalence, no physical ticks or new generation; external source phrases, no autonomous semantic grounding',seed=seed,runtime=runtime,owner_pin=before,global_state_exact=True,rng_exact=True,projector_exact=True,physical_ticks=0,prior_native_evidence_sha=sha(a.prior_native_evidence),records=records))
 finally:core.close()
if __name__=='__main__':main()
