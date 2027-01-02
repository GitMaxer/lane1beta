import json,gzip,hashlib
from pathlib import Path
p=Path(__file__).parent;r=json.load(open(p/'report.json'));data=(p/'role-gpu-parity.jsonl.gz').read_bytes();assert hashlib.sha256(data).hexdigest()==r['experiment']['sha256'] and r['complete_transfer'] and r['cleanup']=='deleted' and r['active_runtimes_after_cleanup']==0
j=json.loads(gzip.decompress(data));assert j['format']=='actual-native-matched-draw-v1';a=j['start'];assert a['capture']['runtime']==a['stock']['runtime']==a['replay']['runtime'] and a['capture']['torch']==a['stock']['torch']==a['replay']['torch'];assert all(x['geometry']==[8,512] and x['cases']==a['capture']['cases']for x in a.values());assert all(x['before']==j['initial']['capture']['before']for x in j['initial'].values())
cmp={}
for m in ('stock','replay'):
 x={(z['stage'],z['learn_i']):z for z in j['first_two_actual']['capture']};y={(z['stage'],z['learn_i']):z for z in j['first_two_actual'][m]};out=[]
 for key in sorted(set(x)&set(y)):
  a,b=x[key],y[key];assert a['target']==b['target'];row={'stage':key[0],'i':key[1]}
  if key[0]=='learn':row.update(frames_exact=a['frames']==b['frames'],same_updated=a['updated']==b['updated'],same_winner=a['predicted_before_update']==b['predicted_before_update'])
  else:row.update(W_before_exact=a['W_before']==b['W_before'],W_after_exact=a['W_after']==b['W_after'],feature_exact=a['feature_sha']==b['feature_sha'],error_exact=a['error_sha']==b['error_sha'],gain_exact=a['gain']==b['gain'],max_feature_delta=max(abs(x-y)for x,y in zip(a['feature'],b['feature']))if a['feature']is not None and b['feature']is not None else None)
  out.append(row)
 cmp[m]=out
print(json.dumps({'cpu_free':0,'gpu_free':0,'eval_ticks':0,'train_ticks':sum(z['ticks']for v in j['training'].values()for z in v),'updates':sum(z['updates']for v in j['training'].values()for z in v),'partial_ticks':sum(z.get('physical_ticks_completed',0)for z in j['failures']if z['stage']=='train_failure'),'draw_counts':j['draw_count'],'draw_comparison':j['draw_comparison'],'draw_terminal':j['draw_terminal'],'first_two_comparison':cmp,'train':j['training'],'terminal':j['terminal'],'failures':j['failures'],'full_raw_independently_verified':False,'compact_payload_verified':True,'cleanup':r['cleanup'],'guard':r['experiment']['guard'],'exit_code':r['experiment']['exit_code']},indent=2))
