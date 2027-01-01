"""Reproduce the two-track historical/current NKB3 qualification locally.
Original CI guard is deliberately not altered. Current candidate cannot be used
for a different package/consumer byte inventory. Run from repository root with
exact historical native checkout and current NKB3 checkout available.
"""
import argparse,hashlib,json,os,re,shutil,subprocess,sys,tempfile
from pathlib import Path
from .nkb3_source_candidate import read,reviewed_manifest
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
EXPECTED_OUTPUTS_SHA256='cdda1018c88fdfe5b9ef7d802a872b57ec68d8f3c56804f9d5e7d3be78573261'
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
 if p.returncode!=0 or count!=expected or not p.stderr.rstrip().endswith('OK'):raise RuntimeError(f'{family}: current qualification failed; {p.stderr[-3000:]}')
 return dict(family=family,tests=count,status='pass')
def main():
 p=argparse.ArgumentParser();p.add_argument('--historical',type=Path,required=True);p.add_argument('--current',type=Path,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args();q.historical=q.historical.resolve();q.current=q.current.resolve();manifest=reviewed_manifest();raw={}
 for family in ('consumer_files','mesh_files','helpers'):
  for name,digest in manifest[family].items():raw[name]=read(q.current/name,digest)
 if runtime_package_sha256(q.historical)!=(manifest['historical_runtime'],233):raise ValueError('exact historical native source required')
 with tempfile.TemporaryDirectory(prefix='nkb3-reviewed-consumers-')as td:
  root=Path(td);historical=root/'historical';current=root/'current';historical.mkdir();shutil.copytree(q.historical/'ziwago',historical/'ziwago',ignore=shutil.ignore_patterns('__pycache__'))
  for name,content in raw.items():f=historical/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(content)
  gen=run([sys.executable,'-m','experiments.knowledge_core_unification.purple_hmt_native_qualification_p367.nkb3_source_candidate','--historical',str(q.historical),'--current',str(q.current),'--consumers',str(q.current),'--dest',str(current)],q.current,(q.current,))
  if gen.returncode:raise RuntimeError(gen.stderr)
  expected=Path(__file__).with_name('NKB3_CANDIDATE_OUTPUTS.json').read_bytes()
  if hashlib.sha256(expected).hexdigest()!=EXPECTED_OUTPUTS_SHA256 or expected!=(current/'CANDIDATE_MANIFEST.json').read_bytes():raise ValueError('unreviewed candidate output bytes')
  result={}
  for mode,checkout in [('historical',historical),('current',current)]:
   rows=[suite(checkout,*args)for args in SUITES]
   if mode=='historical':
    p=run([sys.executable,'-m','tools.probes.prepare_wave42_criticality_source_qualification','--record','wave42-criticality-b0481df'],checkout,(checkout,));assert p.returncode==0,p.stderr;ns='zano_research_criticality_b0481df'
   else:ns='zano_research_nkb3_candidate'
   mesh={}
   for name in ('audit_factorized_dynamics','audit_factorized_settlement'):
    p=run([sys.executable,'-m',f'tools.probes.{ns}.{name}'],checkout,(checkout,));assert p.returncode==0,p.stderr;mesh[name]=json.loads(p.stdout)
   result[mode]=dict(suites=rows,mesh=mesh)
  q.out.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
