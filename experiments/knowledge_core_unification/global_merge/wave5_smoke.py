"""Wave5 isolated research-only component suite. No native owner training."""
from __future__ import annotations
import argparse,concurrent.futures,os,re,subprocess,sys,json,tempfile
from pathlib import Path
C=Path(__file__).resolve().parents[3];B=C/'experiments/knowledge_core_unification'
H=C/'experiments/hmce';F=C/'experiments/multidimensional_knowledge/fabric'
shared=(B/'vendored_frontier',B/'core',C/'experiments/relational_fiber',F,F/'integrated',B/'next_native',B/'relation_native',B/'relation_fact_proposal',B/'native_pilot',B/'native_pilot/stable_address',B/'pole_writer',B/'pole_reader',B/'pole_witness',B/'relation_panel',B/'source_contrast_history',B/'input_compiler',B/'fact_trace_bank',B/'context_transport',B/'relation_edge_index',C)
blue=tuple(B/n for n in ('blue_hmce_engineering','blue_hmce_research','blue_hmce_native','blue_hmce_identity','blue_hmce_performance','blue_hmce_layout','blue_hmce_lifecycle','blue_hmce_relation_gate','blue_hmce_pole_provenance','blue_hmce_router_null','blue07_dose_control','blue08_content_stop','blue09_phase_null','blue_phase_credit','blue_hardened_credit','blue_native_credit','blue_facet','blue_credit_candidate','blue_read_geometry','blue_slack_credit','blue_event_context','blue_event_rows','blue_fact_geometry','blue_fact_phase_replica','source_margin_credit'))
purple=tuple(B/f'purple_context_v{i}'for i in range(19,48))
yellow=tuple(B/f'yellow/y{i:02}'for i in range(29,0,-1))
suites=[]
def add(name,directory,extra=(),pattern='test_*.py'):
    suites.append((name,directory,extra,pattern))
for n in ('blue07_dose_control','blue08_content_stop','blue09_phase_null','blue_ledger_safety','blue_hmce_research','blue_hmce_engineering','blue_hmce_native','blue_hmce_performance','blue_hmce_identity','blue_hmce_layout','blue_hmce_lifecycle','blue_hmce_pole_provenance','blue_hmce_relation_gate','blue_hmce_router_null','blue_event_rows'):
    add(n,B/n,blue)
for i in range(38,48):add(f'purple-p{i}',B/f'purple_context_v{i}',purple)
for i in (20,21,22,23,24,26,29):add(f'yellow-y{i}',B/f'yellow/y{i:02}',yellow)
for n in ('continuation_geometry','ordered_recall','causal_trajectory','causal_reachability','event_coupled_geometry','causal_fiber_atlas'):
    add(n,B/n,(B/'continuation_geometry',B/'causal_trajectory',B/'causal_reachability'))
add('orange-context-wave5',B/'orange_context_wave5',(B/'source_role_multiaxis',))
add('orange-hdc',B/'orange_hdc',(B/'orange_context_wave5',B/'source_role_multiaxis'))
add('hmce-typed-atlas',H/'typed_atlas')
add('hmce-root',H/'root',(H/'typed_atlas',))
add('hmce-ukc-view',H/'ukc_bridge',(H/'typed_atlas',))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--logs',type=Path,required=True);p.add_argument('--jobs',type=int,default=3);p.add_argument('--only',nargs='*');a=p.parse_args()
    a.logs.mkdir(parents=True,exist_ok=True)
    env0=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def execute(s):
        name,path,extra,pattern=s
        paths=tuple(dict.fromkeys((path,*extra,*shared)))
        env={**env0,'PYTHONPATH':os.pathsep.join(map(str,paths))}
        cp=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(path),'-p',pattern,'-v'],cwd=path,env=env,capture_output=True,text=True,timeout=240)
        log=cp.stdout+cp.stderr;(a.logs/(name+'.log')).write_text(log)
        m=re.search(r'^Ran (\d+) tests? in ',cp.stderr,re.M);skip=re.search(r'\bskipped=(\d+)\b',cp.stderr)
        n=int(m[1])if m else 0;k=int(skip[1])if skip else 0
        ok=cp.returncode==0 and n>0 and k==0
        r={'suite':name,'tests':n,'skipped':k,'passed':ok}
        print(name,n,'PASS' if ok else 'FAIL','skips',k,flush=True)
        return r
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        pending={pool.submit(execute,s):s[0] for s in suites if not a.only or s[0] in a.only}
        for fut in concurrent.futures.as_completed(pending):
            try:rows.append(fut.result())
            except Exception as e:rows.append({'suite':pending[fut],'tests':0,'skipped':0,'passed':False,'error':str(e)});print('ERROR',pending[fut],str(e),flush=True)
    rows.sort(key=lambda r:r['suite']);ok=all(r['passed'] for r in rows) and bool(rows)
    out={'status':'PASS'if ok else'FAIL','suites':rows,'tests':sum(r['tests']-r['skipped'] for r in rows),'skipped':sum(r['skipped']for r in rows),'native_owner_training':False,'runtime_activation':False}
    a.out.write_text(json.dumps(out,indent=2)+'\n');print(out['status'],out['tests'],flush=True)
    raise SystemExit(0 if ok else 1)
if __name__=='__main__':main()
