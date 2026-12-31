import json,argparse
from pathlib import Path
from hashlib import sha256
def audit(original,candidate):
 ordered=[]
 for name,path in [('original',original),('corrected',candidate)]:
  raw=path.read_bytes();data=json.loads(raw);v=data['seeds']['11867'];rows=[]
  for group in ('new','newheld'):
   onset=[r for r in v['rows'] if r['group']==group and r['pos']==0]
   for a,b in [('red','blue'),('green','yellow')]:
    p=[r for r in onset if r['label']==a];q=[r for r in onset if r['label']==b];assert len(p)==len(q)==2
    for x,y in zip(p,q):
     assert x['event'] and y['event'];f=lambda r:tuple((z['tick'],z['source'],z['raster']) for z in r['frames'])
     row=dict(group=group,a=x['source'],b=y['source'],exact_frame_source_raster=f(x)==f(y),identical={k:x['value_hashes'].get(k)==y['value_hashes'].get(k) for k in ('raw_source','query','presented','mesh','spikes','pattern','history','binding','population','features')},logits_equal=x['logit_sha']==y['logit_sha']);rows.append(row)
  assert len(rows)==8;ordered.append(dict(name=name,pin=v['pin'],runtime=data['runtime'],file_sha256=sha256(raw).hexdigest(),pairs=rows,exact_frames=sum(r['exact_frame_source_raster'] for r in rows),identical={k:sum(r['identical'][k] for r in rows) for k in rows[0]['identical']},logits_equal=sum(r['logits_equal'] for r in rows)))
 assert ordered[0]['pin']==ordered[1]['pin'];return dict(scope='P269_receipt_audit_no_new_ticks',physical_ticks=0,arms=ordered)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('original',type=Path);p.add_argument('candidate',type=Path);p.add_argument('out',type=Path);a=p.parse_args();d=audit(a.original,a.candidate);a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');print([(x['name'],x['exact_frames'],x['identical'],x['logits_equal']) for x in d['arms']])
