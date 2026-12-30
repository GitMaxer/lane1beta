"""Wave15 named detached tests, native input experiments have separate evidence."""
from pathlib import Path
import os,subprocess,sys
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"experiments/knowledge_core_unification"
P="experiments.knowledge_core_unification."
SUITES=(
    "hmce.test_cross_family_topology",
    "hmce.vsa2_residual.test_residual","hmce.vsa2_residual.test_adaptive_basis","hmce.vsa2_residual.test_cache",
    "hmce.vsa2_projector.test_role_order_producer","hmce.vsa2_projector.test_source_acquisition",
    "hkb.test_operator_integrity","hkb.test_paired_content","hkb.test_sealed_read",
    "hkb.test_revision_refresh","hkb.test_content_search","hkb.test_content_bound",
    "global_merge.test_experience_core","global_merge.test_experience_search",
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
