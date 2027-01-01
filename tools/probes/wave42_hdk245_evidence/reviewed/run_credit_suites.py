"""Re-run the same five named isolated source-credit consumer test suites.
Record refusals honestly; only valid on the prepared local diagnostic tree.
"""
from pathlib import Path
import argparse, json, os, re, subprocess, sys
SUITES=(('blue_native_credit','test_live_credit.py',8),('source_margin_credit','test_*.py',6),('purple_context_v27','test_*.py',6),('blue_hardened_credit','test_*.py',10),('blue_phase_credit','test_phase.py',2))
COMMON=('core','chart','next_index','vendored_frontier','relation_panel','pole_writer','pole_witness','pole_reader','native_pilot','native_pilot/stable_address','context_transport','relation_fact_proposal','relation_edge_index','fact_trace_bank','native_bridge','source_lineage','operator_routing','native_trajectory')
BLUE=('next_native','blue_facet','blue_credit_candidate','blue_read_geometry','blue_slack_credit','blue_native_credit')
def run(cmd,cwd,paths):
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1');env['PYTHONPATH']=os.pathsep.join(map(str,paths))+os.pathsep+env.get('PYTHONPATH','')
 return subprocess.run(cmd,cwd=cwd,env=env,capture_output=True,text=True)
def suite(root,family,pattern,expected):
 base=root/'experiments/knowledge_core_unification';extra=()
 if family=='blue_native_credit':extra=BLUE
 elif family in ('blue_hardened_credit','blue_phase_credit'):extra=('blue_hardened_credit',)+BLUE+('relation_native',)
 elif family=='purple_context_v27':extra=('purple_context_v19','relation_native','next_native')
 paths=(base/family,*(base/d for d in extra),root,*(base/d for d in COMMON));p=run([sys.executable,'-m','unittest','discover','-s',str(base/family),'-p',pattern,'-v'],base/family,paths)
 m=re.search(r'Ran (\d+) tests?',p.stderr);count=int(m.group(1))if m else 0
 if p.returncode!=0 or count!=expected:raise RuntimeError(f'{family}: current qualification failed; {p.stderr[-3000:]}')
 return dict(family=family,tests=count,status='pass')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[]
 for args in SUITES:
  try:rows.append(suite(a.candidate.resolve(),*args))
  except Exception as e:rows.append({'family':args[0],'status':'refused_or_failed','reason':str(e)})
 a.out.write_text(json.dumps(rows,sort_keys=True,indent=2)+'\n');print(*[(r['family'],r['status'],r.get('tests')) for r in rows],sep='\n')
if __name__=='__main__':main()
