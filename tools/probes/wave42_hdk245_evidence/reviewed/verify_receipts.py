"""Verify evidence inventory and exact raw receipt comparisons, not source admission."""
import collections, hashlib, json, lzma
from pathlib import Path
ROOT=Path(__file__).resolve().parent
TIMING_FIELDS={
 'audit_factorized_dynamics':{'prepare_ns','aggregate_seconds','median_seconds','raw_seconds'},
 'audit_factorized_settlement':{'timings_ns','capture_settle_speedup_vs_always','capture_speedup_vs_always'},
 'audit_recorded_projection':{'full_ns','cached_ns'},
 'audit_compiled_recorded_projection':{'compute_ns','prepare_ns','endpoint_ns','compile_ns','aggregate_median_endpoint_ns'},
 'delayed_credit':set(),
 'matched_delayed_learning':{'train_ns','probe_ns','cumulative_train_ns','elapsed_ns'},
}
def data(mode,name,r):
 m=r[mode];p=ROOT/mode/m['archive_file'];arch=p.read_bytes();assert hashlib.sha256(arch).hexdigest()==m['archive_sha256'];raw=lzma.decompress(arch) if p.suffix=='.xz' else arch
 assert len(raw)==m['uncompressed_bytes'] and hashlib.sha256(raw).hexdigest()==m['uncompressed_sha256']
 return json.loads(raw),raw

def exact(a,b,name):
 excluded=collections.Counter();changes=[]
 def walk(a,b,p=()):
  if type(a)!=type(b):changes.append([list(p),'type',str(a)[:200],str(b)[:200]]);return
  if isinstance(a,dict):
   if a.keys()!=b.keys():changes.append([list(p),'dict keys']);return
   for k in sorted(a):walk(a[k],b[k],p+(k,))
  elif isinstance(a,list):
   if len(a)!=len(b):changes.append([list(p),'list lengths',len(a),len(b)]);return
   for i,(x,y) in enumerate(zip(a,b)):walk(x,y,p+(str(i),))
  elif a!=b:
   t=next((k for k in p if k in TIMING_FIELDS[name]),None)
   if t is not None:excluded[t]+=1
   else:changes.append([list(p),'non-timing',str(a)[:200],str(b)[:200]])
 walk(a,b);return {'excluded_differences':dict(excluded),'unexplained_changes':changes,'exact_non_timing':not changes}

def main():
 paths=[]
 for line in (ROOT/'SHA256SUMS').read_text().splitlines():
  h,p=line.split('  ',1);p=Path(p);assert not p.is_absolute() and '..' not in p.parts
  assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,p;paths.append(p.as_posix())
 assert set(paths)=={x.relative_to(ROOT).as_posix() for x in ROOT.rglob('*') if x.is_file() and x.name!='SHA256SUMS'},'manifest inventory mismatch'
 c=json.loads((ROOT/'COMPARISON.json').read_bytes());r=c['results'];review=json.loads((ROOT/'SOURCE_REVIEW.json').read_bytes())
 assert len([p for p in review['original_current_file_sha256'] if p.startswith('ziwago/') and p.endswith('.py')])==review['current_runtime'][1]
 for name in TIMING_FIELDS:
  a,_=data('history',name,r[name]);b,_=data('candidate',name,r[name]);got=exact(a,b,name)
  assert all(r[name][k]==v for k,v in got.items()),name
  assert got['exact_non_timing'],(name,got['unexplained_changes'][:3])
  print(name,'non-timing exact; excluded',sum(got['excluded_differences'].values()))
 assert '39 passed' in (ROOT/'focused_tests.log').read_text() and r['focused_tests']==39
 h=json.loads((ROOT/'history/credit_suites.json').read_bytes());cand=json.loads((ROOT/'candidate/credit_suites.json').read_bytes())
 assert sum(x['tests']for x in h)==32 and all(x['status']=='pass'for x in h)
 if c['name']=='hmce238':
  assert [x['family'] for x in cand]==[x['family'] for x in h]
  assert [x['family'] for x in cand if x['status']=='pass']==['source_margin_credit'] and all('unreviewed native local writer' in x['reason'] for x in cand if x['status']!='pass')
  local=json.loads((ROOT/'candidate/local_writer_diagnostic_credit_suites.json').read_bytes());assert local==h and 'secondary_writer_diagnostic' in review
  print('HMCE aggregate candidate: source-writer guard refusals preserved; secondary local method-reviewed default-off diagnostic 32/32.')
 else:assert cand==h; print('HDK detached candidate credit suites 32/32')
 a,ar=data('history','public_physical',r['public_physical']);b,br=data('candidate','public_physical',r['public_physical']);assert a==b and ar==br and len(b['rows'])==6 and sum(x['ticks']for x in b['rows'])==48 and all(x['anchor']==x['after']for x in b['rows']);assert r['public_physical']['byte_identical']
 l,_=data('candidate','matched_delayed_learning',r['matched_delayed_learning']);assert len(l)==12 and sum(x['receipt_count']for x in l)==576 and sum(x['zero_matched_visits']for x in l)==0
 print('39/39 focused candidate; six public panels / 48 physical ticks ordered receipts and restore exact; 576 learning visits exact.')
 print('Evidence archive verified. Not an approved Wave42 source record.')
if __name__=='__main__':main()
