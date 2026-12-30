"""Wave7 named isolated component suites. No native owner construction/training."""
from __future__ import annotations
import argparse,json,os,re,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[3];B=R/'experiments/knowledge_core_unification';H=R/'experiments/hmce';F=R/'experiments/multidimensional_knowledge/fabric'
shared=(R,B/'core',B/'vendored_frontier',B/'chart',R/'experiments/relational_fiber',F,F/'integrated',B/'relation_native',B/'next_native',B/'relation_panel',B/'native_pilot',B/'pole_writer',B/'pole_witness',B/'pole_reader',B/'relation_edge_index',B/'fact_trace_bank',B/'relation_fact_proposal',B/'source_contrast_history',B/'source_role_multiaxis',B/'input_compiler',B/'context_transport')
blue=tuple(B/n for n in ('blue_hmce_engineering','blue_hmce_research','blue_hmce_native','blue_hmce_identity','blue_hmce_pole_provenance','blue_hmce_router_null','blue_hmce_typed_filter','blue_hmce_relation_gate','blue_hmce_address_provenance','blue_credit_candidate','blue_phase_credit','blue_hardened_credit','blue_native_credit','blue_facet','blue_read_geometry','blue_slack_credit'))
entries=[]
def suite(name,directory,extra=(),pattern='test_*.py',command=None):entries.append((name,directory,extra,pattern,command))
suite('blue-native-salience',B/'blue_hmce_native_salience',blue)
suite('blue-task-clause',B/'blue_hmce_task_clause',blue)
suite('blue-v10-lease',B/'blue_hmce_engineering',blue,'test_candidate_v10_lease.py')
suite('blue-crossed-v4',B/'blue_hmce_native',blue,'test_crossed_v4_adapter.py')
suite('yellow-Y34',B/'yellow/y34',tuple(B/f'yellow/y{i}'for i in (33,24,23,22,21)))
suite('yellow-Y42',B/'yellow/y42')
suite('batch-factor',B/'batched_identity_factor',(B/'bounded_identity_factor',B/'orange_hdc',*blue))
suite('typed-ingress',B/'typed_perception_ingress',(B/'input_compiler',B/'hmce/wave2',B/'hmce',*blue,H/'typed_atlas'))
suite('native-access-hook',B/'native_access_wave7',command=('-m','pytest','-q'))
suite('chart-graph-contracts',B/'typed_chart_alignment')
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--logs',required=True,type=Path);p.add_argument('--only',nargs='*');a=p.parse_args();a.logs.mkdir(parents=True,exist_ok=True);rows=[]
 for name,d,extra,pattern,command in entries:
  if a.only and name not in a.only:continue
  env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(map(str,dict.fromkeys((d,*extra,*shared)))))
  run=subprocess.run([sys.executable,*command]if command else [sys.executable,'-m','unittest','discover','-s',str(d),'-p',pattern,'-v'],cwd=d,env=env,capture_output=True,text=True,timeout=240)
  log=run.stdout+run.stderr;(a.logs/(name+'.log')).write_text(log);m=re.search(r'^Ran (\d+) tests? in ',run.stderr,re.M);skip=re.search(r'\bskipped=(\d+)\b',run.stderr);n=int(m[1])if m else 0;k=int(skip[1])if skip else 0
  if command and 'pytest' in command:
   m=re.search(r'(\d+) passed',log);n=int(m[1])if m else 0;skip=re.search(r'(\d+) skipped',log);k=int(skip[1])if skip else 0
  ok=run.returncode==0 and n>0 and k==0;rows.append(dict(suite=name,tests=n,skips=k,passed=ok));print(name,n,'PASS' if ok else 'FAIL',flush=True)
 result=dict(status='PASS'if rows and all(r['passed']for r in rows)else'FAIL',tests=sum(r['tests']-r['skips'] for r in rows),suites=rows,native_owner_training=False,runtime_activation=False);a.out.write_text(json.dumps(result,indent=2)+'\n');print(result['status'],result['tests']);raise SystemExit(result['status']!='PASS')
if __name__=='__main__':main()
