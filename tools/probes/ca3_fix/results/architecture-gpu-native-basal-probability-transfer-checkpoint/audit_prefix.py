"""Partial transfer checkpoint only; no full gzip EOF/remote hash, no ledger tally."""
import json,zlib,hashlib,collections
from pathlib import Path
p=Path(__file__).parent;r=json.loads((p/'report.json').read_text());data=(p/'role-gpu-parity.jsonl.partial').read_bytes();d=zlib.decompressobj(31);s=d.decompress(data).decode();assert not d.eof and len(data)<r['experiment']['compressed_bytes'] and r['cleanup']=='deleted' and r['active_runtimes_after_cleanup']==0
dec=json.JSONDecoder();runs={};complete={}
for m in ('cpu_stock','gpu_stock','cpu_common','gpu_common'):
 i=s.index('"'+m+'":')+len(m)+3
 try:a,j=dec.raw_decode(s,i);complete[m]=True
 except ValueError:
  assert s[i]=='[';i+=1;a=[];complete[m]=False
  while i<len(s):
   try:z,j=dec.raw_decode(s,i);a.append(z);i=j+1
   except ValueError:break
 runs[m]=a
def delta(a,b):
 if isinstance(a,dict)and isinstance(b,dict):
  assert a['shape']==b['shape'] and a['dtype']==b['dtype']
  q=[abs(x-y)for x,y in zip(a['values'],b['values'])];return {'count':len(q),'different':sum(v!=0 for v in q),'max_abs':max(q,default=0),'hash_equal':a['sha']==b['sha']}
 return {'equal':a==b,'cpu':a,'gpu':b}
comparison={}
for mode in ('stock','common'):
 x={z['zone']:z for z in runs['cpu_'+mode]if z['stage']=='basal'};y={z['zone']:z for z in runs['gpu_'+mode]if z['stage']=='basal'};rows=[]
 for zone in sorted(set(x)&set(y)):
  a,b=x[zone],y[zone];assert a['tick']==b['tick']==1 and a['uniform']['sha']==b['uniform']['sha']
  rows.append({'zone':zone,'tick':a['tick'],'input_deltas':{k:delta(a['inputs'][k],b['inputs'][k])for k in a['inputs']},'actual_original_counts':[sum(a['original']['values']),sum(b['original']['values'])],'original_sample_delta':delta(a['original'],b['original']),'common_sample_counts':[sum(a['counterfactual_common']['values']),sum(b['counterfactual_common']['values'])],'common_sample_delta':delta(a['counterfactual_common'],b['counterfactual_common']),'delivered_delta':delta(a['delivered'],b['delivered'])})
 comparison[mode]=rows
print(json.dumps({'partial_transfer':True,'ledger_excluded':True,'partial_local_sha256':hashlib.sha256(data).hexdigest(),'received_bytes':len(data),'expected_bytes':r['experiment']['compressed_bytes'],'full_remote_sha256_not_verified':r['experiment']['sha256'],'gzip_eof':d.eof,'complete_array':complete,'parsed_actual_rows':{k:len(v)for k,v in runs.items()},'parsed_stages':{k:dict(collections.Counter(z['stage']for z in v))for k,v in runs.items()},'actual_first_basal_comparisons_from_prefix':comparison,'cleanup':r['cleanup'],'active_after_cleanup':0},indent=2))
