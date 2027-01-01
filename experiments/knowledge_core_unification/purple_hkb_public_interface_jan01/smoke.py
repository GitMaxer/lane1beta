"""Focused detached Purple regression runner; no runtime activation or benchmark.

Uses unique test module names, separate processes for historical experiments
with local module names such as fixture.py. Fails if a required suite misses;
optional PyTorch palette suite requires the user's Python environment.
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
from hashlib import sha256
ROOT=Path(__file__).resolve().parents[3]
BASE='experiments.knowledge_core_unification'
HKB='adaptive affine_capacity alternatives certificate content_bound content_integrity content_scalar content_search distributed operator_integrity paired_content relations revision_refresh sealed_read spatial transport hybrid_pages budget_pages fast_budget_pages hybrid_erasure_codec compact_hybrid compact_batch'.split()
MODULES={
 'purple_hmt_native_qualification_p367':['test_source_index','test_versioned_source_index'],
 'purple_vsa2_transactional_sparse_pa_p353':['test_bank'],
 'purple_tt_consolidation_20270101':['test_carrier'],
 'purple_tiered_memory_20270101':['test_tiered'],
 'purple_delta_source_20270101':['test_delta'],
 'purple_adaptive_dispatch_20270101':['test_dispatch'],
 'purple_hkb_complete_issuance_jan01':['test_complete','test_interval','test_strict'],
 'purple_hkb_delta_issuance_jan01':['test_inventory','test_delta_issue'],
 'purple_hkb_compact_issuance_jan01':['test_inventory','test_compact','test_accounting'],
 'purple_hkb_public_interface_jan01':['test_interface','test_migration'],
}
ISOLATED={
 'purple_hkb_resonator_certificate_jan01':(),
 'purple_hkb_sparse_route_certificate_jan01':(),
 'purple_hkb_proof_dag_jan01':(),
 'purple_hkb_uncertainty_jan01':(),
 'purple_hkb_mixture_jan01':(),
 'purple_hkb_recursive_jan01':(),
 'purple_hkb_proof_wire_jan01':('purple_hkb_recursive_jan01',),
}

def run(include_palette=False):
    p=ROOT/'experiments'/'knowledge_core_unification';env=os.environ.copy();old=env.get('PYTHONPATH','');env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    suites=[('hkb',[f'{BASE}.hkb.test_{n}' for n in HKB],ROOT,())]
    for folder,names in MODULES.items():suites.append((folder,[f'{BASE}.{folder}.{n}' for n in names],ROOT,()))
    for folder,deps in ISOLATED.items():suites.append((folder,[],p/folder,tuple(p/d for d in deps)))
    if include_palette:suites.append(('detached_palette',[f'{BASE}.purple_native_hkb_p390.test_hkb_palette'],ROOT,()))
    out=[]
    for name,args,cwd,deps in suites:
        env['PYTHONPATH']=os.pathsep.join([str(ROOT),*(str(x) for x in deps),*([old] if old else [])]);start=time.perf_counter()
        v=subprocess.run([sys.executable,'-m','unittest','-q',*args],cwd=cwd,env=env,capture_output=True,text=True)
        content=v.stdout+v.stderr;m=re.search(r'Ran (\d+) tests? in',content)
        count=int(m.group(1)) if m else 0
        out.append(dict(suite=name,tests=count,status='passed' if v.returncode==0 and count else 'failed',wall_seconds=time.perf_counter()-start,output_sha256=sha256(content.encode()).hexdigest()))
        if v.returncode or not count:print(content,file=sys.stderr)
    return dict(passed=sum(v['tests'] for v in out if v['status']=='passed'),failed_suites=sum(v['status']!='passed' for v in out),suites=out,scope='focused detached tests (not native physical or full CI)')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--palette',action='store_true');r=run(ap.parse_args().palette);print(json.dumps(r,indent=2));sys.exit(bool(r['failed_suites']))
