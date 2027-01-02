"""Portable offline A/C root regression, plus downloaded Kaggle source proofs.
No new cloud runs, no modifications to frozen receipts. D10 runner unchanged."""
from pathlib import Path
import argparse,hashlib,json,re,sys
from lab_runner import ROOT,check_manifest,subprocess_run
GROUPS=('anchors_a08','anchors_a09','interaction_a10','interaction_a11','transport_a13','metric_a14','tangent_a15','contrast_a16','budget_a17','precision_a18')
EARLY=('active_anchors','multipath_a06','witness_a07','clique_c02','witness_c03','operator_a12')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source_assertions():
    out=[]
    for mf in sorted(ROOT.glob('**/*source.sha256')):
        expect,rel=mf.read_text().strip().split(None,1)
        p=(ROOT.parent/rel if rel.startswith(ROOT.name+'/') else mf.parent/rel).resolve()
        if not p.is_relative_to(ROOT):raise ValueError('outside source scope')
        d=mf.parent/('kaggle_router_result' if mf.parent==ROOT else 'kaggle_result')
        evidence=[]
        for f in d.glob('*'):
            if f.suffix not in {'.json','.log'}:continue
            if expect in f.read_text(encoding='utf-8'):evidence.append(f.name)
        complete=True
        actual_device=None
        if mf.parent.name=='operator_a12':
            meta=json.loads((d/'result.json').read_text(encoding='utf-8'))['meta']
            actual_device=meta.get('gpu')
            if 'cuda' not in meta.get('devices',[]) or not actual_device:raise ValueError('A12 GPU allocation unverified')
        out.append(dict(manifest=str(mf.relative_to(ROOT)),source=str(p.relative_to(ROOT)),ok=sha(p)==expect,download_evidence=evidence,expected_completed=complete,actual_device=actual_device))
    return out
def main():
    a=argparse.ArgumentParser();a.add_argument('--receipt',type=Path);a.add_argument('--verify-only',action='store_true');p=a.parse_args()
    if p.receipt and p.receipt.exists():a.error('receipt already exists')
    manifests=[dict(directory=d,**check_manifest(d,'SHA256SUMS')) for d in GROUPS+EARLY]
    src=source_assertions()
    failed=not all(x['ok'] for x in manifests) or not all(x['ok'] and (not x['expected_completed'] or x['download_evidence']) for x in src)
    groups=[]
    if not p.verify_only and not failed:
        for directory,module in [('.','root_smoke')]+[(g,'test_experiment') for g in GROUPS]:
            if directory in ('.','contrast_a16','budget_a17','precision_a18'):
                code,out,seconds=subprocess_run(directory,'tests',(module,),180)
                match=re.search(r'Ran (\d+) tests? in',out)
                skip=re.search(r'skipped=(\d+)',out)
                n=int(match.group(1)) if match else 0
                ok=code==0 and match is not None and skip is None
            else:
                code,out,seconds=subprocess_run(directory,'example',(module+'.py',),180)
                match=re.search(r'(\d+)/(\d+) (?:tests|checks) pass',out,re.I)
                n=int(match.group(2)) if match else 0
                ok=code==0 and match is not None and match.group(1)==match.group(2)
            groups.append(dict(directory=directory,module=module,tests=n,ok=ok,seconds=seconds,output=out))
            failed|=not ok
            print(directory,n,'PASS' if ok else 'FAIL')
    receipt=dict(python=sys.version.split()[0],platform=sys.platform,manifests=manifests,kaggle_sources=src,groups=groups,
                 total_tests=sum(g['tests'] for g in groups),passed_tests=sum(g['tests'] for g in groups if g['ok']),failed=failed,
                 scope='detached component tests only; no native/gpu inference from files')
    print('TOTAL',receipt['passed_tests'],'/',receipt['total_tests'],'manifest entries',sum(x['entries'] for x in manifests),
          'Kaggle completed source receipts',sum(bool(x['download_evidence']) for x in src),'failure',failed)
    if failed:
        print(json.dumps({k:receipt[k] for k in ['manifests','kaggle_sources','groups']},ensure_ascii=False)[:10000])
    if p.receipt:
        with p.receipt.open('x',encoding='utf-8')as f:json.dump(receipt,f,indent=2,ensure_ascii=False)
    return int(failed)
if __name__=='__main__':raise SystemExit(main())
