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
    ('hmce', BASE/'hmce', 'test_*.py'),
    ('microfield', BASE/'microfield', 'test_*.py'),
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
    ('hmce-ca3', BASE/'hmce', 'component_test.py'),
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

WAVE4 = (
    ('yellow-y12-wave4', BASE/'yellow/y12', 'test_*.py'),
    ('yellow-y13-wave4', BASE/'yellow/y13', 'test_*.py'),
    ('yellow-y14-wave4', BASE/'yellow/y14', 'test_*.py'),
    ('yellow-y17-wave4', BASE/'yellow/y17', 'test_*.py'),
    ('yellow-y19-wave4', BASE/'yellow/y19', 'test_*.py'),
    ('purple-p22-wave4', BASE/'purple_context_v22', 'test_*.py'),
    ('purple-p23-wave4', BASE/'purple_context_v23', 'test_*.py'),
    ('purple-p24-wave4', BASE/'purple_context_v24', 'test_*.py'),
    ('purple-p25-wave4', BASE/'purple_context_v25', 'test_*.py'),
    ('purple-p26-wave4', BASE/'purple_context_v26', 'test_*.py'),
    ('purple-p27-wave4', BASE/'purple_context_v27', 'test_*.py'),
    ('purple-p28-wave4', BASE/'purple_context_v28', 'test_*.py'),
    ('purple-p29-wave4', BASE/'purple_context_v29', 'test_*.py'),
    ('purple-p30-wave4', BASE/'purple_context_v30', 'test_*.py'),
    ('purple-p31-wave4', BASE/'purple_context_v31', 'test_*.py'),
    ('purple-p34-wave4', BASE/'purple_context_v34', 'test_*.py'),
    ('purple-p35-wave4', BASE/'purple_context_v35', 'test_*.py'),
    ('blue-hardened-credit', BASE/'blue_hardened_credit', 'test_*.py'),
    ('blue-phase-credit', BASE/'blue_phase_credit', 'test_phase.py'),
    ('blue-hardened-completeness', BASE/'blue_hardened_completeness', 'test_strict_audit.py'),
    ('orange-wave4', BASE/'orange_context_wave4', 'test_phase*.py'),
    ('orange-wave4-dosage', BASE/'orange_context_wave4', 'test_input_dose_probe.py'),
    ('orange-wave4-geometry', BASE/'orange_context_wave4', 'test_balanced_transfer_geometry.py'),
    ('orange-wave4-receipt-links', BASE/'orange_context_wave4', 'test_receipt_links_v2.py'),
    ('orange-wave4-margin', BASE/'orange_context_wave4', 'test_local_margin_credit.py'),
    ('orange-wave4-sparse', BASE/'orange_context_wave4', 'test_sparse_guarded.py'),
    ('orange-wave4-source-fallback', BASE/'orange_context_wave4', 'test_source_fallback_retention.py'),
    ('frontier0336', BASE/'vendored_frontier/tests', 'test_frontier_continuation*.py'),
    ('continuation-physiology-review', BASE/'continuation_physiology_review', 'test_qualification.py'),
)
NATIVE += WAVE4
HISTORICAL_FLAT_SHA = '65a3d70f2b944a4e4b4f0421fe7eeb1f2cc2354c4b087f61d2ec62b12165dd30'
@contextlib.contextmanager
def pinned_native_fixture(enabled):
    """Historical tests use source/main/flat.py. Supply only exact local public bytes.

    Never repin a changed runtime or fetch an external archive. Clean only our
    temporary link; existing source fixtures must already have the exact bytes.
    """
    if not enabled:
        yield;return
    expected=HISTORICAL_FLAT_SHA
    original=ROOT/'ziwago/organism/flat.py';source=BASE/'source';relative=Path('main/ziwago/organism/flat.py')
    # Historical archive witnesses are independent of the live runtime under
    # test. Prefer a separately supplied exact historical fixture, never repin.
    if source.exists() or source.is_symlink():
        target=source/relative
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise RuntimeError('unqualified historical source fixture')
        yield;return
    if hashlib.sha256(original.read_bytes()).hexdigest()!=expected:raise RuntimeError('historical fixture required: live source is not the historical pin')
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
        if name in ('hmce','microfield'):extra=(ROOT/'experiments/hmce/typed_atlas',ROOT/'experiments/hmce/ukc_bridge')
        elif name=='hmce-ca3':extra=(BASE/'ca3',)
        elif name=='blue04-native-credit':
            extra=(BASE/'next_native',BASE/'blue_facet',BASE/'blue_credit_candidate',BASE/'blue_read_geometry',BASE/'blue_slack_credit',BASE/'blue_native_credit')
        elif name in ('blue-hardened-credit','blue-phase-credit'):
            extra=(BASE/'blue_hardened_credit',BASE/'next_native',BASE/'blue_facet',BASE/'blue_credit_candidate',BASE/'blue_read_geometry',BASE/'blue_slack_credit',BASE/'blue_native_credit',BASE/'relation_native')
        elif name=='native-phase2977-contract':
            extra=(BASE/'relation_native',BASE/'next_native')
        elif name.endswith('-wave4') and name.startswith('yellow-y'):
            extra=(BASE/'relation_native',BASE/'yellow/y11',BASE/'yellow/y13',BASE/'yellow/y14',BASE/'yellow/y09',BASE/'yellow/y08',BASE/'yellow/y03',BASE/'yellow/y05',BASE/'next_native')
        elif name.startswith('yellow-y'):
            extra=(BASE/'relation_native',BASE/'yellow/y08',BASE/'yellow/y03',BASE/'yellow/y05',BASE/'next_native')
        elif name in ('purple-p20-dual','purple-p21-cache','purple-p21-private-cache'):
            extra=(BASE/'purple_context_v19',)
        elif name.startswith('purple-p') and name.endswith('-wave4'):
            extra=tuple(BASE/f'purple_context_v{i}' for i in range(19,38))+(BASE/'relation_native',BASE/'next_native')
        elif name.startswith('orange-wave4'):
            extra=(BASE/'relation_native',BASE/'relation_fact_proposal',BASE/'native_pilot',BASE/'next_native',BASE/'core',FAB)
        elif name=='frontier0336':
            extra=(BASE/'vendored_frontier',)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=os.pathsep.join(map(str,(directory,*extra,*SHARED))))
        # HMCE's historical suite was top-level only. New VSA2 packages have
        # canonical relative imports and native-only historical tests; run
        # their named detached suites separately via wave14_smoke.py.
        modules=sorted(f.stem for f in directory.glob(pattern)) if name=='hmce' else ()
        command=([sys.executable,'-m','unittest','-v',*modules] if modules
                 else [sys.executable,'-m','unittest','discover','-s',str(directory),'-p',pattern,'-v'])
        p=subprocess.run(command,cwd=directory,env=env,text=True,capture_output=True,timeout=240)
        m=re.search(r'^Ran (\d+) tests? in ',p.stderr,re.MULTILINE)
        count=int(m[1])if m else 0
        ok=p.returncode==0 and count>0 and p.stderr.rstrip().endswith('OK')
        print(f'{name}: {count} {"PASS" if ok else "FAIL"}',flush=True)
        if not ok:print(p.stdout+p.stderr,flush=True)
        rows.append(dict(suite=name,tests=count,passed=ok))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--group',choices=('pure','native','wave4','all'),default='pure');p.add_argument('--out',type=Path);args=p.parse_args()
    suites=PURE if args.group=='pure' else NATIVE if args.group=='native' else WAVE4 if args.group=='wave4' else PURE+NATIVE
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
