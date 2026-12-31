from pathlib import Path
import random,json
from hashlib import sha256
import torch,numpy as np
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core import harmonic_microzones as h
from ziwago.core.adaptive_harmonic_morphogenesis import HarmonicGeometry
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
seed=12317;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
root=Path('/tmp/purple-assets')
assets={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
assert all(sha256((root/'data/gpt2'/f).read_bytes()).hexdigest()==v for f,v in assets.items())
core=Flat(root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
try:
 prompts=["The material is cold and dry.","The material is cold and wet.","The specimen is warm and dry.","Warm moisture accompanies dry heat.","The quartz lamp has a recorded color.","Identify the specified obsidian lamp color.","An unknown lamp has no confirmed color.","A red object surrounds a blue object."]
 ids=sorted({i for p in prompts for i in core.encode_text(p)})
 for i in ids:core.get_vec64(i)
 legacy=core.vsa_encoder.compile_cortical_table(ids).clone()
 state=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));rng=torch.random.get_rng_state().clone();tick=int(core.chemistry.tick)
 t=core.vsa_encoder.compile_harmonic_microzones(ids,dtype=np.float64)
 expected=np.stack([np.sort(core.vsa_encoder._token_bins(i).detach().cpu().numpy(),axis=-1)for i in ids])
 assert np.array_equal(t.bins,expected)
 assert torch.equal(legacy,core.vsa_encoder.compile_cortical_table(ids))
 assert np.array_equal(t.coordinates,HarmonicGeometry.fixed().encode(t.bins))
 shift=np.array([17,0,9,0,0,21,0,0]);rot=h.rotate(t.coordinates,shift);other=h.encode(h.shift_bins(t.bins,shift));err=float(abs(rot-other).max())
 assert err<1e-12
 assert np.array_equal(rot[:,shift==0,:],t.coordinates[:,shift==0,:])
 after=data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
 assert after==state and torch.equal(rng,torch.random.get_rng_state()) and int(core.chemistry.tick)==tick
 result=dict(seed=seed,prompts=len(prompts),unique_real_BPE_ids=len(ids),native_source_rows_verified=len(ids),HMT2_fixed_equal_HMT1=True,constructed_shift_max_error=err,unchanged_blocks=int((shift==0).sum())*len(ids),full_native_state_exact=True,rng_exact=True,legacy_exact=True,physical_ticks=0,runtime=runtime_package_sha256(Path('/tmp/hmt-check')))
 print(json.dumps(result,indent=2));Path('/tmp/hmt-check/SOURCE_PROBE.json').write_text(json.dumps(result,indent=2)+'\n')
finally:core.close()
