"""M416: unchanged historical pinned consumers of the *old* runtime.
This is isolated alternative-layout research. Do not run this as CI preparation,
change source qualification, or reinterpret results as admission of HMT2.
"""
from __future__ import annotations
import argparse,hashlib,json,os,re,subprocess,sys,tarfile
from pathlib import Path
from .materialize_native_candidate import runtime_digest,REVIEWED
from .materialize_detached_hmt2 import SHARED

BASE='experiments/knowledge_core_unification/'
DIRS=('next_native','relation_native','blue_hardened_credit','blue_phase_credit','blue_facet','blue_credit_candidate','blue_read_geometry','blue_slack_credit','blue_native_credit','purple_context_v27','native_pilot','core','chart','next_index','vendored_frontier','relation_panel','pole_writer','pole_witness','pole_reader','context_transport','relation_fact_proposal','relation_edge_index','fact_trace_bank','native_bridge','source_lineage','operator_routing','native_trajectory')
PATHS=(BASE+'global_merge/smoke.py',*(BASE+n for n in DIRS),'experiments/relational_fiber','experiments/multidimensional_knowledge/fabric')

def check(root,dest):
    if runtime_digest(dest)!=REVIEWED:raise ValueError('only exact prior runtime comparator; no new HMT2 runtime is admitted')
    entries=subprocess.check_output(['git','ls-tree','-r','-z',SHARED,'--',*PATHS],cwd=root).split(b'\0');count=0
    for val in entries:
        if not val:continue
        meta,name=val.split(b'\t',1);mode,kind,pin=meta.split();p=dest/os.fsdecode(name)
        if kind!=b'blob' or mode not in (b'100644',b'100755') or p.is_symlink()or not p.is_file():raise ValueError('nonregular or missing pinned consumer input')
        data=p.read_bytes();actual=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest().encode()
        if actual!=pin:raise ValueError('consumer input changed: '+str(p.relative_to(dest)))
        count+=1
    return count

def audit(root,dest,deps):
    root=Path(root).resolve(strict=True);dest=Path(dest).resolve(strict=True);deps=Path(deps).resolve(strict=True)
    if root==dest or root in dest.parents or dest in root.parents:raise ValueError('separate source layout required')
    if runtime_digest(dest)!=REVIEWED:raise ValueError('prior runtime digest required')
    if not (dest/'experiments').exists():
        with subprocess.Popen(['git','archive',SHARED,*PATHS],cwd=root,stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout,mode='r|*') as tar:tar.extractall(dest,filter='data')
            if proc.wait():raise RuntimeError('pinned source archive failed')
    count=check(root,dest);B=dest/BASE;R=dest
    # Same SHARED paths as pinned smoke.py; add only local dependency root.
    FAB=R/'experiments/multidimensional_knowledge/fabric';REL=R/'experiments/relational_fiber'
    shared=(R,B/'core',B/'chart',B/'next_index',B/'vendored_frontier',REL,FAB,FAB/'integrated',B/'relation_panel',B/'pole_writer',B/'pole_witness',B/'pole_reader',B/'native_pilot',B/'native_pilot/stable_address',B/'context_transport',B/'relation_fact_proposal',B/'relation_edge_index',B/'fact_trace_bank',B/'native_bridge',B/'source_lineage',B/'operator_routing',B/'native_trajectory')
    blue=('blue_hardened_credit','next_native','blue_facet','blue_credit_candidate','blue_read_geometry','blue_slack_credit','blue_native_credit','relation_native')
    output=[]
    for name,folder,pattern,extra in [('purple-p27-wave4','purple_context_v27','test_*.py',tuple(f'purple_context_v{i}'for i in range(19,38))+('relation_native','next_native')),('blue-hardened-credit','blue_hardened_credit','test_*.py',blue),('blue-phase-credit','blue_phase_credit','test_phase.py',blue)]:
        d=B/folder;env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(d,*(B/i for i in extra),*shared,deps))),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        p=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(d),'-p',pattern,'-v'],cwd=d,env=env,text=True,capture_output=True,timeout=240)
        m=re.search(r'^Ran (\d+) tests? in ',p.stderr,re.M);output.append(dict(suite=name,returncode=p.returncode,n=int(m[1])if m else 0,stdout=p.stdout,stderr=p.stderr))
    assert check(root,dest)==count and runtime_digest(dest)==REVIEWED
    return dict(scope='historical pinned consumers on explicitly isolated prior runtime; not HMT2 qualification or changed source gate',source_sha=SHARED,exact_archived_files=count,runtime=list(REVIEWED),suites=output,current_runtime_qualified=False,wave42_consumer_qualified=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--detached',type=Path,required=True);p.add_argument('--deps',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args(); r=audit(Path(__file__).resolve().parents[3],a.detached,a.deps);a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print([(v['suite'],v['n'],v['returncode'])for v in r['suites']]);raise SystemExit(any(v['returncode']for v in r['suites']))
