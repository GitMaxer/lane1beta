"""Reproducible evidence inventory, no conflation of phases with production features."""
from pathlib import Path
import argparse,collections,hashlib,json,re,subprocess
from urllib.parse import urlparse
P=re.compile(r'^HDC(\d+)_')
def git(*args):return subprocess.check_output(['git',*args],text=True).strip()
def phase(p):m=P.match(p.name);return int(m.group(1))if m else None
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def run(root,base,shared,main,tracked_only=False):
    # At cutoff do not accidentally count an uncommitted in-flight native
    # report as published evidence. A caller may still inventory the worktree.
    root=root.resolve()
    files=sorted(root.iterdir())
    if tracked_only:
      repo=Path(git('rev-parse','--show-toplevel')).resolve()
      rel=root.relative_to(repo)
      names=set(git('ls-tree','-r','--name-only','HEAD','--',str(rel)).splitlines())
      files=[p for p in files if str(p.relative_to(repo)) in names]
      dirty=git('status','--porcelain','--untracked-files=no','--',str(rel))
      if dirty:raise RuntimeError('tracked evidence differs from HEAD; commit or restore before frozen inventory')
    prereg={phase(p)for p in files if p.name.endswith('_PREREG.md')and phase(p)is not None}
    reports={phase(p)for p in files if p.name.endswith('_REPORT.md')and phase(p)is not None}
    results={phase(p)for p in files if ('_RESULTS' in p.name or '_NATIVE_'in p.name)and p.suffix=='.json'and phase(p)is not None}
    native=[]
    for p in files:
      if '_NATIVE_' not in p.name or p.suffix!='.json'or p.name.endswith('_VERIFIED.json'):continue
      try:x=json.loads(p.read_bytes())
      except (OSError,ValueError):continue
      if not isinstance(x,dict)or 'status'not in x:continue
      status=x['status'];failure=x.get('failure');rootrest=x.get('root_restored')
      # Some historical probe wrappers save failure on the active arm, not
      # the outer status, which may remain 'in_progress' after strict abort.
      if status!='complete' and not failure:
        failure=any(isinstance(a,dict)and a.get('failure') for group in ('arms','B_arms') for a in x.get(group,{}).values())
      category='failed'if failure or status in('failed','refused_cold_root')else'complete_root_verified'if status=='complete'and rootrest is True else'complete_other_scope'if status=='complete'else'partial'
      native.append(dict(file=p.name,phase=phase(p),seed=x.get('seed'),status=status,root_restored=rootrest,qualification=x.get('qualification'),category=category,sha256=sha(p)))
    tests=[]
    for p in files:
      if not p.name.endswith('.txt')or 'TEST'not in p.name and 'SUITE'not in p.name:continue
      s=p.read_text(errors='replace');m=re.findall(r'Ran (\d+) tests? in ([\d.]+)s',s)
      if m:tests.append(dict(file=p.name,tests=int(m[-1][0]),seconds=float(m[-1][1]),passed=bool(re.search(r'^OK(?: \(skipped=\d+\))?$',s,re.M)) and 'FAILED ('not in s))
    urls=set()
    for p in files:
      if p.suffix!='.md' or p.name=='RESEARCH_LINK_INDEX.md':continue
      for u in re.findall(r'https?://[^\s<>\])"]+',p.read_text(errors='replace')):urls.add(u.rstrip('.,;:'))
    domains=collections.Counter(urlparse(u).netloc for u in urls)
    changed=git('diff','--name-only','--no-renames',base,'HEAD').splitlines()
    return dict(status='inventory',tracked_head_only=tracked_only,base_orange=base,head_orange=git('rev-parse','HEAD'),verified_shared=shared,verified_main=main,commit_count_since_base=int(git('rev-list','--count',base+'..HEAD')),changed_files_since_base=len(changed),changed_production_ziwago_files=sum(z.startswith('ziwago/')for z in changed),phase_prereg_count=len(prereg),phase_report_count=len(reports),phase_result_file_count=len(results),phase_records_union=len(prereg|reports|results),native_report_counts=dict(collections.Counter(z['category']for z in native)),native_reports=native,test_logs=tests,largest_passed_full_suite=max([z['tests']for z in tests if z['passed']and 'SUITE'in z['file']]or[0]),distinct_reference_urls=len(urls),reference_domains=dict(sorted(domains.items())),not_unique_production_features=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--base',required=True);p.add_argument('--shared',required=True);p.add_argument('--main',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tracked-only',action='store_true');a=p.parse_args();a.out.write_text(json.dumps(run(a.root,a.base,a.shared,a.main,a.tracked_only),indent=2,ensure_ascii=False)+'\n')
