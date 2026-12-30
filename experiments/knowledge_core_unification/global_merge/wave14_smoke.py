"""Wave14 detached core qualification; no native hooks or asset acquisition."""
from pathlib import Path
import os,subprocess,sys
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'experiments/knowledge_core_unification'
P='experiments.knowledge_core_unification.'
SUITES=(
    'hmce.test_context_laws','hmce.test_laws','hmce.test_topology','hmce.test_zones',
    'hmce.vsa2_microzones.test_microzones','hmce.vsa2_microzones.test_cascade_certificate',
    'hmce.vsa2_resonance.test_space.GlobalSpace','hmce.vsa2_resonance.test_space.MicrozoneAndFeedback',
    'hmce.vsa2_resonance.test_space.LiveRead','hmce.vsa2_resonance.test_space.PackedStore',
    'hmce.vsa2_stage3.test_stage3','hmce.vsa2_stage3.test_phase_integrity',
    'hmce.vsa2_projector.test_projector','hmce.vsa2_projector.test_semantic_atlas',
    'hmce.vsa2_projector.test_morphogenesis','hmce.vsa2_projector.test_resonance',
    'hmce.vsa2_projector.test_bridges','hmce.vsa2_projector.test_source_acquisition',
    'hkb.test_hkb','hkb.test_spatial','hkb.test_alternatives','hkb.test_certificate',
    'hkb.test_relations','hkb.test_distributed','hkb.test_content_integrity',
    'global_merge.test_unified_read',
)
def main():
    deps=(ROOT,BASE/'vendored_frontier',ROOT/'experiments/relational_fiber',
          ROOT/'experiments/multidimensional_knowledge/fabric',
          ROOT/'experiments/multidimensional_knowledge/fabric/integrated',BASE/'core',
          ROOT/'experiments/hmce/typed_atlas',ROOT/'experiments/hmce/ukc_bridge')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONDONTWRITEBYTECODE='1',VSA2_PINNED_BRIDGES='1',
             PYTHONPATH=os.pathsep.join(map(str,deps)))
    result=subprocess.run([sys.executable,'-m','unittest','-v',*(P+s for s in SUITES)],
                          cwd=ROOT,env=env,capture_output=True,text=True,timeout=240)
    print(result.stdout,end='');print(result.stderr,end='')
    if result.returncode or not result.stderr.rstrip().endswith('OK'):
        raise SystemExit(1)
if __name__=='__main__':main()
