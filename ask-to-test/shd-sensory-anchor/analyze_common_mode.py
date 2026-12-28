"""Audit matched raw/mean-centered actual event identities and reuse independent selection analyzer."""
import argparse,gzip,json,sys,tempfile,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('input',type=Path);a=p.parse_args()
with (gzip.open(a.input,'rt') if str(a.input).endswith('.gz') else open(a.input))as f:rs=[json.loads(l)for l in f]
by={mode:[r for r in rs if r['preprocess']==mode]for mode in ('raw','mean_center')}
assert [r['fixed_ids']for r in by['raw']if r['stage']=='inventory']==[r['fixed_ids']for r in by['mean_center']if r['stage']=='inventory']
assert [{k:v for k,v in r.items()if k!='preprocess'}for r in by['raw']if r['stage']=='actual_event_snapshot']==[{k:v for k,v in r.items()if k!='preprocess'}for r in by['mean_center']if r['stage']=='actual_event_snapshot']
output={}
with tempfile.TemporaryDirectory() as tmp:
 for mode,rows in by.items():
  f=Path(tmp)/f'{mode}.jsonl'
  f.write_text('\n'.join(json.dumps(r)for r in rows)+'\n')
  output[mode]=json.loads(subprocess.check_output([sys.executable,str(Path(__file__).with_name('analyze_shd_sensory.py')),str(f)]))
print(json.dumps({'matched_actual_input_inventory':True,'preprocess':output},indent=2))
