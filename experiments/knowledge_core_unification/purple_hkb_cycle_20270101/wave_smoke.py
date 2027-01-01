"""Reproducible detached regression suite for selected late-cycle candidates.
No private state, no full GPU/native training, no third-party/network access.
Each suite is isolated; exact source experiments have separate benchmark scripts.
"""
from pathlib import Path
import argparse,hashlib,json,os,re,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[3]
P='experiments.knowledge_core_unification.'
MODULES=(
 'purple_hkb_persistent_sole_jan01.test_gate','purple_hkb_persistent_sole_jan01.test_checkpoint',
 'purple_hkb_same_owner_tape_jan01.test_observer','purple_hkb_law_exchange_jan01.test_exchange',
 'purple_hkb_one_owner_domains_jan01.test_gate','purple_hkb_one_owner_domains_jan01.test_batch',
 'purple_hkb_mixed_exchange_jan01.test_exchange',
 'purple_hkb_active_calibration_jan01.test_acquisition','purple_hkb_packed_domains_jan01.test_domains',
 'purple_hkb_transfer_prior_jan01.test_prior','purple_hkb_mixed_transfer_jan01.test_mixed',
 'purple_hkb_switch_transfer_jan01.test_switch','purple_hkb_adaptive_split_jan01.test_split',
 'purple_compact_recovery_jan01.test_recovery','purple_compact_robust_jan01.test_robust',
 'purple_compact_placement_jan01.test_placement','purple_compact_relational_cue_jan01.test_cue',
 'purple_adaptive_cue_jan01.test_adaptive','purple_shared_basis_jan01.test_shared',
 'purple_integer_residual_jan01.test_integer','purple_integer_issued_query_jan01.test_query',
 'purple_native_hkb_p390.test_verify_hkb_native','purple_native_hkb_p390.test_spectral_memory',
)
REPRO=('terminal-delta','sole-deep','active-disambiguation','source-corroboration','event-resonator','partial-factor-adapter','scale-complement')
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--suite',action='append');a=p.parse_args()
 chosen=tuple(a.suite)if a.suite else MODULES+REPRO
 if any(k not in MODULES+REPRO for k in chosen):raise ValueError('unknown explicit suite')
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);env=os.environ.copy();env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1';env['PYTHONDONTWRITEBYTECODE']='1';rows=[]
 for name in chosen:
  cmd=[sys.executable,'-m','unittest','-v',P+name]if name in MODULES else [sys.executable,'-m',P+'purple_hkb_repro_jan01.repro',name,'test']
  t=time.perf_counter();r=subprocess.run(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);ms=(time.perf_counter()-t)*1e3
  raw=r.stdout;log=re.sub(rb'/workspace/[^"\s]+/',b'[local-path]/',raw);log=re.sub(rb'/tmp/hkb-repro-[^"\s]+/',b'[repro-temp]/',log)
  fname=name+'.public.log';(out/fname).write_bytes(log);m=re.search(rb'Ran (\d+) tests?',raw)
  row=dict(suite=name,tests=int(m.group(1))if m else None,ok=r.returncode==0,exit_code=r.returncode,wall_ms=ms,public_log=fname,original_sha256=hashlib.sha256(raw).hexdigest(),public_sha256=hashlib.sha256(log).hexdigest())
  rows.append(row);(out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n');print(name,row['tests'],row['ok'],flush=True)
 if any(not x['ok']for x in rows):raise SystemExit(1)
if __name__=='__main__':main()
