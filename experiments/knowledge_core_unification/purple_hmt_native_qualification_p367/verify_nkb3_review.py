"""Verify native two-line evidence + tamper refusals without altering source.

Use the exact original historical checkout and exact reviewed NKB3 checkout;
provide a fresh output from reproduce_nkb3_review.py or archived .json.xz.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import lzma
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .nkb3_source_candidate import reviewed_manifest

PKG = 'experiments.knowledge_core_unification.purple_hmt_native_qualification_p367'
REL = Path(*PKG.split('.'))
TIMINGS = frozenset(('aggregate_seconds','raw_seconds','median_seconds','prepare_ns','timings_ns','capture_settle_speedup_vs_always','capture_speedup_vs_always'))
EXPECTED_SUITES = {'blue_native_credit':8,'source_margin_credit':6,'purple_context_v27':6,'blue_hardened_credit':10,'blue_phase_credit':2}


def without_timings(value):
    if isinstance(value,dict):
        return {k:without_timings(v) for k,v in value.items() if k not in TIMINGS}
    if isinstance(value,list):
        return [without_timings(v) for v in value]
    return value


def verify_results(data, manifest):
    if set(data) != {'historical','current'}:
        raise ValueError('review needs both complete source lines')
    clean = {}
    for mode, line in data.items():
        suites = line['suites']
        if len(suites)!=len(EXPECTED_SUITES) or {r['family']:r['tests'] for r in suites} != EXPECTED_SUITES or any(r['status']!='pass' for r in suites):
            raise ValueError('missing or failed native consumer family')
        d=without_timings(line['mesh']['audit_factorized_dynamics']);s=without_timings(line['mesh']['audit_factorized_settlement'])
        qual=manifest['changed_source']['cortex/moe_cortex.py']['old' if mode=='historical' else 'new']
        if d.pop('qualification_sha256')!=qual or d['endpoint_parity_runs']!=18 or d['frame_parity_ticks']!=768:
            raise ValueError('wrong dynamics source or incomplete parity')
        if s['active_runtime_hooks'] or s['actual_physical_ticks_skipped'] or len(s['rows'])!=3:
            raise ValueError('non-independent or incomplete native settlement')
        if not all(r['ticks']==128 and r['all_owner_decoder_frames_exact'] and r['no_capture_no_mesh_update'] and r['wrong_clock_and_repeat_rejected'] for r in s['rows']):
            raise ValueError('native settlement contract failed')
        clean[mode]=(d,s)
    if clean['historical']!=clean['current']:
        raise ValueError('new native source changes non-timing Mesh evidence')
    return {'native_consumer_tests_per_line':32,'mesh_endpoint_runs_per_line':18,'mesh_frame_ticks_per_line':768,'mesh_settlement_ticks_per_line':384,'non_timing_mesh_exact':True,'native_no_skipped_ticks':True}


def run(cmd,root):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(root))
    return subprocess.run(cmd,cwd=root,env=env,capture_output=True,text=True)


def refuse_inputs(historical,current):
    """Tamper actual reviewed inputs in isolated copies and require no writes."""
    def refused(h,c,cons,dest,reason):
        out=run([sys.executable,'-m',f'{PKG}.nkb3_source_candidate','--historical',str(h),'--current',str(c),'--consumers',str(cons),'--dest',str(dest)],c)
        if out.returncode==0 or dest.exists() or dest.is_symlink() or reason not in out.stderr:
            raise RuntimeError(f'expected fail-closed {reason}: {out.stderr[-2000:]}')
    # Copy only the exact inputs required (successful replay uses full original inputs).
    m=reviewed_manifest()
    with tempfile.TemporaryDirectory(prefix='nkb3-tamper-') as name:
        root=Path(name); c=root/'c'; c.mkdir(); (c/REL).mkdir(parents=True)
        shutil.copytree(current/'ziwago',c/'ziwago',ignore=shutil.ignore_patterns('__pycache__'))
        for f in ('__init__.py','nkb3_source_candidate.py','NKB3_SOURCE_REVIEW.json','HMT12_SOURCE_REVIEW.json'):
            shutil.copyfile(current/REL/f,c/REL/f)
        for family in ('consumer_files','mesh_files','helpers'):
            for f in m[family]:
                dst=c/f;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(current/f,dst)
        def changed(path,fn):
            raw=path.read_bytes();path.write_bytes(raw+b'\n# tamper\n')
            try:fn()
            finally:path.write_bytes(raw)
        changed(c/'ziwago/memory/native_knowledge_port.py',lambda:refused(historical,c,c,root/'bad-source','unreviewed exact runtime package'))
        changed(c/'experiments/knowledge_core_unification/next_native/position_writer_guard.py',lambda:refused(historical,c,c,root/'bad-consumer','changed reviewed input'))
        changed(c/REL/'NKB3_SOURCE_REVIEW.json',lambda:refused(historical,c,c,root/'bad-manifest','changed reviewed input'))
        changed(c/REL/'HMT12_SOURCE_REVIEW.json',lambda:refused(historical,c,c,root/'bad-old-manifest','changed reviewed input'))
        refused(c,c,c,root/'bad-historical','unreviewed exact runtime package')
        good=root/'good';out=run([sys.executable,'-m',f'{PKG}.nkb3_source_candidate','--historical',str(historical),'--current',str(c),'--consumers',str(c),'--dest',str(good)],c)
        if out.returncode or (good/'CANDIDATE_MANIFEST.json').read_bytes()!=(current/REL/'NKB3_CANDIDATE_OUTPUTS.json').read_bytes():raise RuntimeError('fresh candidate bytes mismatch: '+out.stderr[-2000:])
        # Runtime no-session seam and independent generated namespace.
        check='''import torch
from ziwago.memory import native_knowledge_port as p
x=torch.tensor([1.,2.,3.]); owner=object()
assert p._SESSION.get() is None and p._WINDOW.get() is None
assert p.local_afferent(owner,0,x,1) is x
with p.knowledge_window(owner,x,0) as w:
 assert w is None and p.local_afferent(owner,0,x,1) is x
assert p._SESSION.get() is None and p._WINDOW.get() is None
import tools.probes.zano_research_nkb3_candidate
'''
        out=run([sys.executable,'-c',check],good)
        if out.returncode:raise RuntimeError('no-session or import qualification failed: '+out.stderr[-2000:])
        # The generated namespace itself must fail to import on source tamper,
        # not merely the generator rejecting it before writes.
        target=good/'ziwago/memory/native_knowledge_port.py'
        raw=target.read_bytes();target.write_bytes(raw+b'\n# changed after materialization\n')
        out=run([sys.executable,'-c','import tools.probes.zano_research_nkb3_candidate'],good)
        if out.returncode==0 or 'unreviewed current NKB3 native package/consumer bytes' not in out.stderr:raise RuntimeError('generated import guard failed to refuse')
        target.write_bytes(raw)
    return {'preflight_tamper_refusals':5,'generated_import_tamper_refusals':1,'exact_candidate_output_manifest':True,'no_session_identity':True}


def main():
    p=argparse.ArgumentParser();p.add_argument('--historical',type=Path,required=True);p.add_argument('--current',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True);q=p.parse_args()
    raw=q.results.read_bytes();data=json.loads(lzma.decompress(raw) if q.results.suffix=='.xz' else raw)
    m=reviewed_manifest(); summary=verify_results(data,m);summary.update(refuse_inputs(q.historical.resolve(),q.current.resolve()));summary['historical_runtime']=m['historical_runtime'];summary['current_runtime']=m['current_runtime'];summary['raw_results_sha256']=hashlib.sha256(lzma.decompress(raw) if q.results.suffix=='.xz' else raw).hexdigest();summary['scope']='detached NKB3 current-source research review; not Wave42 admission or deployment'
    with q.out.open('x') as out:json.dump(summary,out,indent=2,sort_keys=True);out.write('\n')
    print(json.dumps(summary,indent=2,sort_keys=True))

if __name__=='__main__':main()
