"""Verify delivered compact remote actual evidence. Full underlying raw hash is recorded, not independently fetched."""
import gzip,json,hashlib
from pathlib import Path
p=Path(__file__).parent;r=json.load(open(p/'report.json'));data=(p/'role-gpu-parity.jsonl.gz').read_bytes();assert hashlib.sha256(data).hexdigest()==r['experiment']['sha256'] and r['complete_transfer'] and r['cleanup']=='deleted' and r['active_runtimes_after_cleanup']==0
j=json.loads(gzip.decompress(data));assert j['format']=='actual-paired-native-compact-v1';a=j['start'];assert a['cpu']['runtime']==a['cuda']['runtime'] and a['cpu']['torch']==a['cuda']['torch'] and a['cpu']['geometry']==a['cuda']['geometry']==[8,512] and a['cpu']['cases']==a['cuda']['cases'];assert j['initial']['cpu']['before']==j['initial']['cuda']['before']
t=j['training'];assert all(x['schedule']==y['schedule']for x,y in zip(t['cpu'],t['cuda']));c=j['comparisons'];first={k:next((z['i']for z in c if z.get(k)is False),None)for k in j['first_differences']};assert first==j['first_differences']
for i,pair in j['selected_actual_receipts'].items():
 x,y=[pair[d]for d in ('cpu','cuda')];z=next(q for q in c if q['i']==int(i));assert x['learn']['target']==z['targets'][0] and y['learn']['target']==z['targets'][1]
 if z['qualified']:
  assert (x['learn']['frames']==y['learn']['frames'])==z['frames_exact']
  if z['projector_both']:
   a,b=x['projector'],y['projector']
   for field,key in (('W_before','W_before_exact'),('W_after','W_after_exact'),('feature_sha','feature_exact'),('error_sha','error_exact')):assert (a[field]==b[field])==z[key]
print(json.dumps({'cpu_free':0,'gpu_free':0,'eval_ticks':0,'train_ticks':sum(z['ticks']for rr in t.values()for z in rr),'updates':sum(z['updates']for rr in t.values()for z in rr),'partial_ticks':sum(z['physical_ticks_completed']for z in j['failures']),'completed':j['terminal'],'native_learn_calls':j['native_learn_calls'],'projector_calls':j['projector_calls'],'first_differences':first,'comparisons':c,'full_raw_sha256':j['full_raw_sha256'],'full_raw_independently_verified':False,'compact_payload_verified':True,'cleanup':r['cleanup'],'guard':r['experiment']['guard'],'exit_code':r['experiment']['exit_code']},indent=2))
