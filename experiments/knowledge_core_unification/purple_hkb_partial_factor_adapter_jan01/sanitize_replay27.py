"""Publish exact replay rows/timings without the two misnamed auxiliary fields."""
import json
from pathlib import Path
from experiments.knowledge_core_unification.hkb.contract import encode,require
tele={(x['seed'],x['phase']):x for x in json.loads(Path('numeric-reuse-telemetry.json').read_bytes())}
for p in sorted(Path('.').glob('final-*.json')):
 w=json.loads(p.read_bytes())
 for z in w['phases']:
  z.pop('update_record',None);z.pop('follow_record',None)
  k=(w['seed'],z['phase'])
  if k in tele:
   require(tele[k]['manifest_sha']==z['manifest_sha'],'telemetry source state mismatch');z['numeric_reuse_telemetry_ref']=k
 Path('verified-'+p.name).write_bytes(encode(w))
