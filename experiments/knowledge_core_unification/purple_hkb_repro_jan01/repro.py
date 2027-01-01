"""Reproducible locked research experiments in original source layouts.

No edits to locked sources, published result tables or original dependencies.
No external data fetch. Copy exact explicit known sibling source modules and
small pinned policy files into a temporary local experiment directory. The
caller chooses a new output directory to retain regenerated data.
"""
from pathlib import Path
import argparse,os,shutil,subprocess,sys,tempfile
FOLDERS=('factor_access','adaptive_theta','expert_bank','expert_lineage','expert_compact','expert_matrix','expert_snapshot','deep_dp','deep_snapshot','terminal_delta','sole_deep','active_disambiguation','source_corroboration','event_resonator','partial_factor_adapter','scale_complement','sole_factor_public','unified_coordinator','factor_deep','context_bridge','multiview_contract','bridge_transfer','path_batch','role_pair_bridge','transfer_drift','pairwise_transfer')
TARGETS={
 'feature-context':('multiview_contract',['-O','-m','unittest','-v','test_feature_context_envelope'],['bench_feature_context_coordinator.py'],['unified_coordinator','context_bridge','role_pair_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'feature-context-crash':('multiview_contract',['-O','-m','unittest','-v','test_feature_context_envelope'],['bench_feature_context_coordinator.py','287845','compact','--fault'],['unified_coordinator','context_bridge','role_pair_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'pairwise-transfer':('pairwise_transfer',['-O','-m','unittest','-v','testpair34'],['benchpair34.py'],['transfer_drift','bridge_transfer','context_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'contextual-envelope':('multiview_contract',['-O','-m','unittest','-v','test_contextual_envelope'],['bench_contextual_envelope.py'],['unified_coordinator','context_bridge','role_pair_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'branched-checkpoint':('multiview_contract',['-O','-m','unittest','-v','test_role_envelope'],['bench_branched_checkpoint.py'],['unified_coordinator','context_bridge','role_pair_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'branched-coordinator':('multiview_contract',['-O','-m','unittest','-v','test_role_envelope'],['bench_branched.py'],['unified_coordinator','context_bridge','role_pair_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'role-envelope':('multiview_contract',['-O','-m','unittest','-v','test_role_envelope'],['bench_role_enrolled.py'],['unified_coordinator','role_pair_bridge','context_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'role-pair-bridge':('role_pair_bridge',['-O','-m','unittest','-v','test34'],['bench34.py'],['context_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'transfer-drift':('transfer_drift',['-O','-m','unittest','-v','test33'],['bench33.py'],['bridge_transfer','context_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'enrolled-coordinator':('multiview_contract',['-O','-m','unittest','-v','test_envelope'],['bench_enrolled.py'],['unified_coordinator','context_bridge','role_pair_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'path-batch':('path_batch',['-O','-m','unittest','-v','test_batch'],['bench_batch.py'],['unified_coordinator','context_bridge','role_pair_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'bridge-transfer':('bridge_transfer',['-O','-m','unittest','-v','test32'],['bench32.py'],['context_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'multiview-contract':('multiview_contract',['-O','-m','unittest','-v','test_envelope'],['bench_envelope.py'],['unified_coordinator','context_bridge','role_pair_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'context-bridge':('context_bridge',['-O','-m','unittest','-v','test31'],['bench31.py'],['factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'unified-path':('unified_coordinator',['-O','-m','unittest','-v','test_path_coordinator'],['bench_path_coordinator.py'],['context_bridge','factor_deep','sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'factor-deep':('factor_deep',['-O','-m','unittest','-v','test30'],['bench30strict.py'],['sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'matrix':('expert_matrix',['-O','-m','unittest','-v','test_matrix'],['bench18.py'],['expert_compact','expert_lineage','expert_bank','factor_access']),
 'deep-dp':('deep_dp',['-O','-m','unittest','-v','test_deep'],['bench20.py'],['expert_lineage','factor_access']),
 'deep-snapshot':('deep_snapshot',['-O','-m','unittest','-v','test_snapshot'],['bench21.py'],['deep_dp','expert_lineage','factor_access']),
 'unified-restart':('unified_coordinator',['-O','-m','unittest','-v','test_restart'],['bench_restart.py'],['sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'unified-coordinator':('unified_coordinator',['-O','-m','unittest','-v','test_unified'],['benchmark.py'],['sole_factor_public','sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'sole-factor-public':('sole_factor_public',['-O','-m','unittest','-v','test29'],['bench29.py'],['sole_deep','terminal_delta','deep_snapshot','deep_dp','partial_factor_adapter','expert_lineage','factor_access']),
 'scale-complement':('scale_complement',['-O','-m','unittest','-v','test28'],['bench28.py'],['partial_factor_adapter','expert_lineage','factor_access']),
 'partial-factor-adapter':('partial_factor_adapter',['-O','-m','unittest','-v','test27'],['bench27.py'],['expert_lineage','factor_access']),
 'event-resonator':('event_resonator',['-O','-m','unittest','-v','test26'],['bench26.py'],['expert_lineage','factor_access']),
 'source-corroboration':('source_corroboration',['-O','-m','unittest','-v','test_corroboration'],['bench25.py'],['active_disambiguation','deep_snapshot','deep_dp','expert_lineage','factor_access']),
 'active-disambiguation':('active_disambiguation',['-O','-m','unittest','-v','test_active'],['bench24.py'],['deep_snapshot','deep_dp','expert_lineage','factor_access']),
 'sole-deep':('sole_deep',['-O','-m','unittest','-v','test_sole'],['bench23.py'],['terminal_delta','deep_snapshot','deep_dp','expert_lineage','factor_access']),
 'terminal-delta':('terminal_delta',['-O','-m','unittest','-v','test_terminal_delta'],['bench22.py'],['deep_snapshot','deep_dp','expert_lineage','factor_access']),
 'snapshot':('expert_snapshot',['-O','-m','unittest','-v','test_snapshot'],['bench19.py'],['expert_matrix','expert_compact','expert_lineage','expert_bank','factor_access']),
}
def main():
 p=argparse.ArgumentParser();p.add_argument('experiment',choices=tuple(TARGETS));p.add_argument('stage',choices=('test','bench','heap'));p.add_argument('--output',type=Path);a=p.parse_args();here=Path(__file__).resolve().parent;ukc=here.parent;root=ukc.parent.parent;target,tests,bench,deps=TARGETS[a.experiment];out=a.output.resolve()if a.output else None
 if out is not None and out.exists():raise ValueError('output must be new')
 if a.stage=='heap'and target not in ('expert_snapshot','deep_snapshot'):raise ValueError('heap only supported for snapshot')
 # Only explicitly named local experiment paths; no caller-driven arbitrary
 # module or executable discovery and no writes outside chosen temp/output.
 with tempfile.TemporaryDirectory(prefix='hkb-repro-') as name:
  base=Path(name);aliases={}
  for k in FOLDERS:
   s=ukc/('purple_hkb_'+k+'_jan01')
   if not s.is_dir():raise FileNotFoundError(s)
   d=base/('purple-hkb-'+k.replace('_','-')+'-jan01');d.mkdir();aliases[k]=d
   for f in s.glob('*.py'):
    if f.name!='run_repro.py':shutil.copy2(f,d/f.name)
   for f in ('locked.json','policy.json','theta.json','theta_bridge.json','guard-policy.json','theta_pairwise.json','pair-cal-policy.json','CODE_SHA256','DEPENDENCIES.sha256'):
    if (s/f).is_file():shutil.copy2(s/f,d/f)
  cwd=aliases[target];s=ukc/('purple_hkb_'+target+'_jan01')
  for f in s.glob('world-*.json'):shutil.copy2(f,cwd/f.name)
  env=os.environ.copy();env['PYTHONPATH']=os.pathsep.join(map(str,[*(aliases[k]for k in deps),root]));env['PYTHONDONTWRITEBYTECODE']='1';env['OPENBLAS_NUM_THREADS']='1'
  cmd=tests if a.stage=='test'else bench if a.stage=='bench'else['cold21.py'if target=='deep_snapshot'else'cold_heap.py'];subprocess.run([sys.executable,*cmd],cwd=cwd,env=env,check=True)
  if out is not None:
   out.mkdir(parents=True,exist_ok=False)
   for f in cwd.glob('*.json'):shutil.copy2(f,out/f.name)
if __name__=='__main__':main()
