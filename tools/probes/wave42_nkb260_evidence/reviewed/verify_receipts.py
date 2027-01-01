"""Verify independent NKB260 candidate receipts, not source admission."""
import collections, hashlib, json, lzma
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SOURCE_DELTA=json.loads((ROOT/'LOCAL_NKB260_CANDIDATE.json').read_text())['source_delta']['cortex/moe_cortex.py']
TIMING_FIELDS={
 'audit_factorized_dynamics':{'prepare_ns','aggregate_seconds','median_seconds','raw_seconds'},
 'audit_factorized_settlement':{'timings_ns','capture_settle_speedup_vs_always','capture_speedup_vs_always'},
 'audit_recorded_projection':{'full_ns','cached_ns'},
 'audit_compiled_recorded_projection':{'compute_ns','prepare_ns','endpoint_ns','compile_ns','aggregate_median_endpoint_ns'},
 'delayed_credit':set(),
 'matched_delayed_learning':{'train_ns','probe_ns','cumulative_train_ns','elapsed_ns'},
}
def data(mode,name):
 p=ROOT/mode/(name+'.json')
 if p.is_file():return json.loads(p.read_bytes())
 with lzma.open(str(p)+'.xz','rb') as f:return json.load(f)
def exact(a,b,name):
 excluded=collections.Counter()
 def visit(a,b,path=()):
  if type(a)!=type(b):raise AssertionError(('type mismatch',path))
  if isinstance(a,dict):
   assert a.keys()==b.keys(),('key mismatch',path)
   for k in sorted(a):visit(a[k],b[k],path+(k,))
  elif isinstance(a,list):
   assert len(a)==len(b),('list length mismatch',path)
   for i,(x,y) in enumerate(zip(a,b)):visit(x,y,path+(str(i),))
  elif a!=b:
   timing=next((k for k in path if k in TIMING_FIELDS[name]),None)
   if timing is None:
    if path[-1] in {'qualification_sha256','native_source_sha256','source'} and a==SOURCE_DELTA['old'] and b==SOURCE_DELTA['new']:timing='explicit_old_to_new_pinned_moe_sha'
    else:raise AssertionError(('non-timing value mismatch',path,a,b))
   excluded[timing]+=1
 visit(a,b);return dict(excluded)
def main():
 expected=(ROOT/'SHA256SUMS').read_text().splitlines(); paths=[]
 for line in expected:
  h,p=line.split('  ',1);p=Path(p); assert not p.is_absolute() and '..' not in p.parts
  assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p; paths.append(p.as_posix())
 assert set(paths)=={x.relative_to(ROOT).as_posix() for x in ROOT.rglob('*') if x.is_file()and x.name!='SHA256SUMS'},'manifest inventory mismatch'
 result=json.loads((ROOT/'COMPARISON.json').read_text())['results']
 for name in TIMING_FIELDS:
  exc=exact(data('history',name),data('candidate',name),name);assert exc==result[name]['excluded_differences'],name
  print(name,'non-timing exact; excluded',sum(exc.values()))
 import ast
 h=data('history','credit_suites');c=[ast.literal_eval(line)for line in (ROOT/'nkb260_credit_test.log').read_text().splitlines()];assert h==c and sum(x['tests']for x in c)==32 and all(x['status']=='pass'for x in c)
 h=data('history','public_physical');c=data('candidate','public_physical');assert h==c and len(c['rows'])==6 and sum(x['ticks']for x in c['rows'])==48 and all(x['anchor']==x['after']for x in c['rows'])
 assert '39 passed' in (ROOT/'nkb260_physical_test.log').read_text()
 l=data('candidate','matched_delayed_learning');assert len(l)==12 and sum(x['receipt_count']for x in l)==576 and sum(x['zero_matched_visits']for x in l)==0
 print('32/32 credit suites each line; 39/39 focused candidate; six public panels / 48 physical ticks ordered receipts and restore exact; 576 learning visits exact.')
 print('Evidence archive verified. Not an approved Wave42 source record.')
if __name__=='__main__':main()
