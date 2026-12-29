"""Named CPU-only shared UKC/RFC checks; never discovers arbitrary experiment runners.
One process per suite keeps historical generic module names isolated. No asset
fetch, owner training, checkpoint installation, native defaults, release gate.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/knowledge_core_unification'
REL = ROOT / 'experiments/relational_fiber'
FAB = ROOT / 'experiments/multidimensional_knowledge/fabric'
SHARED = (ROOT, BASE/'core', BASE/'chart', BASE/'next_index', BASE/'vendored_frontier', REL,
          FAB, FAB/'integrated', BASE/'relation_panel', BASE/'pole_writer', BASE/'pole_witness',
          BASE/'pole_reader', BASE/'native_pilot', BASE/'native_pilot/stable_address',
          BASE/'context_transport', BASE/'relation_fact_proposal', BASE/'relation_edge_index',
          BASE/'fact_trace_bank', BASE/'native_bridge', BASE/'source_lineage', BASE/'operator_routing', BASE/'native_trajectory')
PURE = (
    ('virtual-geometry', FAB, 'test_virtual_geometry.py'),
    ('relational', REL, 'test_*.py'), ('core', BASE/'core', 'test_*.py'),
    ('indexed', BASE/'next_index', 'test_indexed_core.py'),
    ('lineage', BASE/'source_lineage', 'test_*.py'),
    ('routing', BASE/'operator_routing', 'test_*.py'),
    ('position-source', BASE/'operator_position', 'test_*.py'),
    ('native-trajectory-detached', BASE/'native_trajectory', 'test_*.py'),
    ('contextual-fact-ledger', BASE/'native_pilot/contextual_memory', 'test_*.py'),
    ('yellow-receipt-archive', BASE/'yellow/tools', 'test_receipt_archive.py'),
    ('rfc17-reference', BASE/'rfc17_pure', 'test_*.py'),
    ('rfc18-reference', BASE/'rfc18_pure', 'test_*.py'),
    ('counterfactual-reference', BASE/'counterfactual_reference', 'test_*.py'),
    ('frontier-source', BASE/'frontier_lexical_source', 'test_*.py'),
    ('yellow-y07-archived-audit', BASE/'yellow/y07', 'test_audit.py'),
    ('purple-p18-contracts', BASE/'purple_context_v18', 'test_*.py'),
    ('yellow-derived-scalar-comparator', BASE/'global_merge', 'test_yellow_numeric.py'),
)
NATIVE = (
    ('pole-reader', BASE/'pole_reader', 'test_*.py'), ('pole-writer', BASE/'pole_writer', 'test_*.py'),
    ('relation-edge-index', BASE/'relation_edge_index', 'test_*.py'), ('fact-trace-bank', BASE/'fact_trace_bank', 'test_*.py'),
    ('context-transport', BASE/'context_transport', 'test_*.py'), ('native-selected-decision', BASE/'native_pilot', 'test_selected_decision.py'),
    ('purple-p18-hardened', BASE/'purple_context_v18_hardened', 'test_p18_v2.py'),
    ('blue04-native-credit', BASE/'blue_native_credit', 'test_live_credit.py'),
    ('yellow-y08-margin-and-observer', BASE/'yellow/y08', 'test_*.py'),
    ('yellow-y09-basis', BASE/'yellow/y09', 'test_basis.py'),
    ('yellow-y11-slot-index', BASE/'yellow/y11', 'test_index.py'),
    ('purple-p19-credit', BASE/'purple_context_v19', 'test_credit.py'),
    ('purple-p20-dual', BASE/'purple_context_v20', 'test_dual.py'),
    ('purple-p21-cache', BASE/'purple_context_v21', 'test_cache.py'),
    ('orange-sparse-margin', BASE/'orange_context', 'test_sparse_guarded.py'),
    ('source-contrast-history', BASE/'source_contrast_history', 'test_*.py'),
    ('native-phase2977-contract', BASE/'native_phase2977', 'test_relation_phase_scope.py'),
    ('source-margin-credit', BASE/'source_margin_credit', 'test_*.py'),
    ('orange-sparse-fp64', BASE/'orange_context', 'test_sparse_guarded_fp64.py'),
    ('purple-p21-private-cache', BASE/'purple_context_v21', 'test_cache_private_qualified.py'),
)
@contextlib.contextmanager
def pinned_native_fixture(enabled):
    """Historical tests use source/main/flat.py. Supply only exact local public bytes.

    Never repin a changed runtime or fetch an external archive. Clean only our
    temporary link; existing source fixtures must already have the exact bytes.
    """
    if not enabled:
        yield;return
    expected='65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'
    original=ROOT/'ziwago/organism/flat.py';source=BASE/'source';relative=Path('main/ziwago/organism/flat.py')
    if hashlib.sha256(original.read_bytes()).hexdigest()!=expected:raise RuntimeError('unqualified native source bytes')
    if source.exists() or source.is_symlink():
        target=source/relative
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise RuntimeError('unqualified historical source fixture')
        yield;return
    with tempfile.TemporaryDirectory(prefix='ukc-native-pin-') as td:
        dest=Path(td)/relative;dest.parent.mkdir(parents=True);shutil.copyfile(original,dest)
        source.symlink_to(td,target_is_directory=True)
        try:yield
        finally:
            if source.is_symlink() and source.resolve()==Path(td).resolve():source.unlink()

def run(suites):
    rows = []
    for name,directory,pattern in suites:
        if not directory.is_dir():raise RuntimeError('missing named suite: '+name)
        extra=()
        if name in ('blue04-native-credit','blue-hardened-credit'):
            extra=(BASE/'next_native',BASE/'blue_facet',BASE/'blue_credit_candidate',BASE/'blue_read_geometry',BASE/'blue_slack_credit',BASE/'blue_native_credit')
        elif name=='native-phase2977-contract':
            extra=(BASE/'relation_native',BASE/'next_native')
        elif name.startswith('yellow-y'):
            extra=(BASE/'relation_native',BASE/'yellow/y08',BASE/'yellow/y03',BASE/'yellow/y05',BASE/'next_native')
        elif name in ('purple-p20-dual','purple-p21-cache','purple-p21-private-cache'):
            extra=(BASE/'purple_context_v19',)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(map(str,(directory,*extra,*SHARED))))
        p=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(directory),'-p',pattern,'-v'],cwd=directory,env=env,text=True,capture_output=True,timeout=240)
        m=re.search(r'^Ran (\d+) tests? in ',p.stderr,re.MULTILINE)
        count=int(m[1])if m else 0
        ok=p.returncode==0 and count>0 and p.stderr.rstrip().endswith('OK')
        print(f'{name}: {count} {"PASS" if ok else "FAIL"}',flush=True)
        if not ok:print(p.stdout+p.stderr,flush=True)
        rows.append(dict(suite=name,tests=count,passed=ok))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--group',choices=('pure','native','all'),default='pure');p.add_argument('--out',type=Path);args=p.parse_args()
    suites=PURE if args.group=='pure' else NATIVE if args.group=='native' else PURE+NATIVE
    with pinned_native_fixture(args.group!='pure'):
        result=run(suites)
    status=all(x['passed'] for x in result)
    import numpy
    versions={'python':sys.version.split()[0],'numpy':numpy.__version__}
    if args.group!='pure':
        import torch;versions['torch']=torch.__version__
    data=dict(status='PASS' if status else 'FAIL',group=args.group,versions=versions,suites=result,tests=sum(x['tests']for x in result),native_owner_training=False,release_permitted=False)
    print(json.dumps(data,indent=2,sort_keys=True));
    if args.out:
        with args.out.open('x') as x:json.dump(data,x,indent=2,sort_keys=True);x.write('\n')
    raise SystemExit(0 if status else 1)
if __name__=='__main__':main()
