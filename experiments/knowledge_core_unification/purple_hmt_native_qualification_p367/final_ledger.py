"""Count only completed actual Flat evidence and separately direct Mesh oracle.
No synthetic trials, projected/omitted Wave42 ticks, log-only interrupted arms,
or raw checkpoint artifacts counted as physical execution. Partial sealed
journal evidence is counted exactly once only when no complete result exists.
"""
import argparse,hashlib,json,re
from pathlib import Path
PATTERNS={
 'P367_stock':r'(historical|hmt2|staged)-\d+\.json',
 'P368_morph':r'morph-\d+\.json',
 'P370_staged':r'(pa|hmt3-pa)-\d+\.json',
 'P372_P373_P377_HMT3':r'hmt3-(live|prospective|dose)-\d+\.json',
 'P379_P384_stock':r'(hmt3-requal|hmt3-fallback|p262-historical)-\d+\.json',
 'P381_diagnostic':r'pa-failure-[a-z]+\.json',
 'P383_curriculum':r'curriculum-\d+-(stock|diverse)\.json',
 'P382_P385_P389_new_context':r'(new-context|guarded-context|isolated-context)(-fallback)?-\d+\.json',
 'P386_rank1':r'rank1-receiver-rank1-(learned|zero|swap)\.json',
 'P387_temporal':r'temporal-receiver-(dwell-stock|temporal-learned|temporal-zero|temporal-swap)\.json'}
def run(root):
 groups={};total=0
 for name,pattern in PATTERNS.items():
  rows=[]
  for f in sorted(root.glob('*.json')):
   if not re.fullmatch(pattern,f.name):continue
   raw=f.read_bytes();r=json.loads(raw);ticks=r.get('physical_ticks',r.get('result',{}).get('physical_ticks'));assert type(ticks)is int and ticks>=0
   rows.append(dict(file=f.name,physical_ticks=ticks,sha256=hashlib.sha256(raw).hexdigest(),complete=True))
  if name=='P382_P385_P389_new_context':
   for f in sorted(root.glob('*-PARTIAL.json')):
    if f.with_name(f.name.replace('-PARTIAL','')).exists():continue
    raw=f.read_bytes();r=json.loads(raw);ticks=r['physical_ticks'];assert type(ticks)is int and ticks>=0
    rows.append(dict(file=f.name,physical_ticks=ticks,sha256=hashlib.sha256(raw).hexdigest(),complete=False,sealed_wave=r['sealed_wave']))
  subtotal=sum(r['physical_ticks']for r in rows);groups[name]=dict(rows=rows,physical_ticks=subtotal);total+=subtotal
 mesh=[]
 for f in sorted(root.glob('mesh-*.json')):
  raw=f.read_bytes();r=json.loads(raw);mesh.append(dict(file=f.name,native_integrate_ticks=sum(x['native_ticks']for x in r['rows']),sha256=hashlib.sha256(raw).hexdigest()))
 return dict(actual_flat_physical_ticks=total,native_component_integrate_ticks=sum(x['native_integrate_ticks']for x in mesh),groups=groups,component_oracles=mesh,scope='sealed actual physical CPU work only; incomplete log-only arms and compressed Wave42 paths excluded')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.write_text(json.dumps(run(a.root),indent=2,sort_keys=True)+'\n')
