"""Named isolated Wave 6 CPU research suites. Never runs owner training."""
from __future__ import annotations
import argparse,json,os,re,subprocess,sys
from pathlib import Path
R=Path(__file__).resolve().parents[3];B=R/'experiments/knowledge_core_unification';H=R/'experiments/hmce';F=R/'experiments/multidimensional_knowledge/fabric'
shared=(R,B/'core',B/'vendored_frontier',B/'chart',R/'experiments/relational_fiber',F,F/'integrated',B/'relation_native',B/'next_native',B/'relation_panel',B/'native_pilot',B/'pole_writer',B/'source_contrast_history')
blue=tuple(B/n for n in ('blue_hmce_engineering','blue_hmce_research','blue_hmce_native','blue_hmce_identity','blue_hmce_pole_provenance','blue_hmce_router_null','blue_hmce_typed_filter','blue_credit_candidate','blue_phase_credit','blue_hardened_credit','blue_native_credit','blue_facet','blue_read_geometry','blue_slack_credit'))
entries=[]
def suite(name,directory,extra=(),pattern='test_*.py',command=None):entries.append((name,directory,extra,pattern,command))
suite('blue-address',B/'blue_hmce_address_provenance',blue)
suite('blue-credit',B/'blue_hmce_credit',blue)
suite('blue-typed-filter',B/'blue_hmce_typed_filter',blue)
suite('blue-P5',B/'blue_hmce_performance/P5',blue)
suite('yellow-Y30',B/'yellow/y30',(B/'yellow/y26',))
suite('yellow-Y33',B/'yellow/y33',(B/'yellow/y23',))
suite('yellow-Y35',B/'yellow/y35')
suite('purple-access-3-panels',B/'purple_access_wave6',command=('-m','pytest','-q'))
suite('frontier-phase',B/'phase_release',(B/'ordered_recall',))
suite('rfc26',B/'nonlinear_fiber_morphogenesis',(B/'causal_fiber_atlas',B/'causal_reachability',B/'event_coupled_geometry'))
suite('rfc26-S1',B/'metabolic_fiber_transfer',(B/'nonlinear_fiber_morphogenesis',B/'causal_fiber_atlas',B/'causal_reachability'))
suite('rfc27',B/'metabolic_semantic_transport',(B/'nonlinear_fiber_morphogenesis',B/'metabolic_fiber_transfer',B/'causal_fiber_atlas',B/'causal_reachability'))
suite('hmce2-wave2',B/'hmce/wave2',(B/'hmce',H/'typed_atlas',H/'ukc_bridge'),'test_multimodal.py')
suite('hmce2-bridge',B/'hmce/wave2',(B/'hmce',H/'typed_atlas',H/'ukc_bridge'),command=('test_atlas_bridge.py',str(H/'typed_atlas/typed_atlas.py'),str(H/'ukc_bridge/typed_view.py')))
suite('hmce2-strict-scope',B/'hmce/wave2',(B/'hmce',H/'typed_atlas',H/'ukc_bridge'),'test_strict_scope.py')
suite('hmce2-typing-overlap',B/'hmce/wave2',(B/'hmce',H/'typed_atlas',H/'ukc_bridge'),'test_typing_overlap.py')
suite('bounded-factor',B/'bounded_identity_factor',(B/'orange_hdc',*blue))
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);p.add_argument('--logs',required=True,type=Path);p.add_argument('--only',nargs='*');a=p.parse_args();a.logs.mkdir(parents=True,exist_ok=True);rows=[]
 for name,d,extra,pattern,command in entries:
  if a.only and name not in a.only:continue
  env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(map(str,dict.fromkeys((d,*extra,*shared)))))
  run=subprocess.run([sys.executable,*command]if command else [sys.executable,'-m','unittest','discover','-s',str(d),'-p',pattern,'-v'],cwd=d,env=env,capture_output=True,text=True,timeout=240)
  log=run.stdout+run.stderr;(a.logs/(name+'.log')).write_text(log);m=re.search(r'^Ran (\d+) tests? in ',run.stderr,re.M);skip=re.search(r'\bskipped=(\d+)\b',run.stderr);n=int(m[1])if m else 0;k=int(skip[1])if skip else 0
  if command and 'pytest' in command:
   m=re.search(r'(\d+) passed',log);n=int(m[1]) if m else 0;skip=re.search(r'(\d+) skipped',log);k=int(skip[1]) if skip else 0
  ok=run.returncode==0 and n>0 and k==0
  rows.append(dict(suite=name,tests=n,skips=k,passed=ok));print(name,n,'PASS' if ok else 'FAIL',flush=True)
 result=dict(status='PASS'if rows and all(r['passed']for r in rows)else'FAIL',tests=sum(r['tests']-r['skips'] for r in rows),suites=rows,native_owner_training=False,runtime_activation=False);a.out.write_text(json.dumps(result,indent=2)+'\n');print(result['status'],result['tests']);raise SystemExit(result['status']!='PASS')
if __name__=='__main__':main()
