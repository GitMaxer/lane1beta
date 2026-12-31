"""Wave15 named detached tests, native input experiments have separate evidence."""
from pathlib import Path
import os,subprocess,sys
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"experiments/knowledge_core_unification"
P="experiments.knowledge_core_unification."
SUITES=(
    "hmce.vsa2_residual.test_block_operator", "hmce.vsa2_residual.test_span_schema",
    "hmce.vsa2_residual.test_role_block_bridge",
    "hmce.vsa2_projector.test_role_orientation", "hmce.vsa2_projector.test_role_orientation_interface",
    "hmce.vsa2_projector.test_invariant_atlas", "hmce.vsa2_projector.test_scoped_orientation_bank",
    "hmce.vsa2_projector.test_scoped_orientation_codec",
    "hmce.vsa2_projector.test_scope_microfield", "hmce.vsa2_residual.test_scoped_role_bridge",
    "hkb.test_attention", "hkb.test_adaptive", "hkb.test_content_scalar", "hkb.test_affine_capacity",
    "global_merge.test_experience_search", "global_merge.test_experience_refresh",
)

def main():
    deps=(ROOT,BASE/"vendored_frontier",ROOT/"experiments/relational_fiber",
          ROOT/"experiments/multidimensional_knowledge/fabric",
          ROOT/"experiments/multidimensional_knowledge/fabric/integrated",BASE/"core",
          ROOT/"experiments/hmce/typed_atlas",ROOT/"experiments/hmce/ukc_bridge")
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=os.pathsep.join(map(str,deps)))
    p=subprocess.run([sys.executable,"-m","unittest","-v",*(P+s for s in SUITES)],cwd=ROOT,
                     env=env,capture_output=True,text=True,timeout=240)
    print(p.stdout,end="");print(p.stderr,end="")
    if p.returncode or not p.stderr.rstrip().endswith("OK"):raise SystemExit(1)
if __name__=="__main__":main()
