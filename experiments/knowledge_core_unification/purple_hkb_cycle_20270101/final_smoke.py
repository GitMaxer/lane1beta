"""Focused detached Purple checks (not the full organism/CI suite).
Run with explicitly built local C99 libraries where appropriate. No automatic
installation, no remote access, no default/runtime configuration change.
"""
from pathlib import Path
import json,os,re,subprocess,sys,time
P='experiments.knowledge_core_unification.'
SUITES=(
'purple_native_gram_jan01.test_native','purple_derived_gram_jan01.test_gram','purple_packed_factor_jan01.test_packed','purple_adaptive_precision_jan01.test_tier','purple_stream_walsh_jan01.test_stream','purple_ephemeral_proof_jan01.test_ticket','purple_vector_lattice_jan01.test_vector','purple_vector_capture_jan01.test_capture','purple_vector_source_proof_jan01.test_proof','purple_geometric_bitplanes_jan01.test_bitplanes','purple_transport_memory_jan01.test_transport','purple_direct_transport_jan01.test_direct','purple_adic_bitplanes_jan01.test_adic','purple_hkb_plucker_line_jan01.test_incidence','purple_hkb_plucker_plane_jan01.test_incidence','purple_hkb_active_incidence_jan01.test_planner','purple_hkb_hybrid_output_bound_jan01.test_proof','purple_hkb_direct_pair_compression_jan01.test_model','purple_hkb_local_pair_bank_jan01.test_bank','purple_hkb_shared_residual_bank_jan01.test_residual','purple_hkb_feature_cell_collision_jan01.test_view','purple_hkb_training_enrollment_jan01.test_branch_checkpoint','purple_hkb_training_enrollment_jan01.test_packed','purple_hkb_training_enrollment_jan01.test_projection','purple_hkb_training_enrollment_jan01.test_region_bank','purple_hkb_training_enrollment_jan01.test_roster_checkpoint','purple_json_rows_jan01.test_transport')

def scrub(s):return re.sub(r'(?:/workspace/|/home/agent/)[^\s"\']+','[private-path]',s or '')
def run(out):
    root=Path(__file__).resolve().parents[3];env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1');rows=[]
    for s in SUITES:
        t=time.perf_counter()
        try:p=subprocess.run([sys.executable,'-O','-m','unittest',P+s,'-q'],cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=240);log=scrub(p.stdout);code=p.returncode
        except subprocess.TimeoutExpired as e:log=scrub(e.stdout.decode(errors='replace')if isinstance(e.stdout,bytes)else e.stdout);code=124
        m=re.search(r'Ran (\d+) tests?',log);n=int(m.group(1))if m else 0;rows.append(dict(suite=s,status='pass'if code==0 and n>0 else'fail',tests=n,returncode=code,seconds=time.perf_counter()-t,log=log[-5000:]));out.write_text(json.dumps(rows,indent=2)+'\n');print(s,rows[-1]['status'],n,flush=True)
    return rows
if __name__=='__main__':
    p=Path(sys.argv[1])if len(sys.argv)>1 else Path('FINAL_FOCUSED_SMOKE.json');v=run(p);print('passing checks',sum(x['tests']for x in v if x['status']=='pass'),'failed suites',sum(x['status']!='pass'for x in v),flush=True)
