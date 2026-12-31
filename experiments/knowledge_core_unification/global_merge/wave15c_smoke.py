"""Wave15 named detached tests, native input experiments have separate evidence."""
from pathlib import Path
import os,subprocess,sys
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"experiments/knowledge_core_unification"
P="experiments.knowledge_core_unification."
SUITES=(
    "hmce.vsa2_projector.test_scope_microfield",
    "global_merge.test_scope_role_gate.ScopeGateTests",
    "global_merge.test_role_frame_chart",
    "global_merge.test_role_frame_owner.RoleOwnerTests",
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
