"""Independent stdlib audit of native P01 compact receipts, not physical replay."""
import argparse,hashlib,itertools,json,math,struct
from collections import Counter
from pathlib import Path
MODES=('off','context','sham')
VECTOR_KEYS=('selected','raw_q','residual')
def fp32_digest(obj):
 values=obj['v'];shape=tuple(obj['shape']);assert len(values)==math.prod(shape) and all(math.isfinite(x)for x in values)
 data=struct.pack('<%df'%len(values),*values);b=str(('torch.float32',shape)).encode('ascii')+b'\0'+hashlib.sha256(data).digest()
 return hashlib.sha256(b'ziwago.trainer-handoff.data.v1\0'+b't'+struct.pack('>Q',len(b))+b).hexdigest()
def diff(a,b):return math.sqrt(sum((x-y)**2 for x,y in zip(a['v'],b['v'])))
def norm(a):return math.sqrt(sum(x*x for x in a['v']))
def cos(a,b):return sum(x*y for x,y in zip(a['v'],b['v']))/(norm(a)*norm(b))
def token_frames(row,k):return [z[k]for z in row['frames'][row['prefill']:]]
def stages(a,b):
 ca,cb=a['capture'],b['capture']
 return dict(row_same=a['selected_row']==b['selected_row'],selected_same=a['selected']['sha']==b['selected']['sha'],residual_same=a['residual']['sha']==b['residual']['sha'],before_same=ca['before']['sha']==cb['before']['sha'],mix_same=ca['mixed']['sha']==cb['mixed']['sha'],encoded_same=ca['encoded']['sha']==cb['encoded']['sha'],presented_same=a['read']['presented']==b['read']['presented'],router_same=token_frames(a,'router')==token_frames(b,'router'),mesh_same=token_frames(a,'mesh')==token_frames(b,'mesh'),spikes_same=token_frames(a,'spikes')==token_frames(b,'spikes'),read_same=a['read']['read']['sha']==b['read']['read']['sha'],score_same=a['read']['scores_sha']==b['read']['scores_sha'],winner_same=a['read']['top2'][0][0]==b['read']['top2'][0][0],both_eventful=a['read']['eventful']and b['read']['eventful'],mixed_distance=diff(ca['mixed'],cb['mixed']),encoded_distance=diff(ca['encoded'],cb['encoded']),read_distance=diff(a['read']['read'],b['read']['read']))
def verify(d):
 assert d['seed'] in (4011,4013) and d['source_only'] and not d['release'] and d['geometry']==[4,256]
 p=d['panel'];n=d['negatives'];assert len(p)==18 and len(n)==2 and len(d['writes'])==2
 assert len({x['owner']for x in p+n})==len({x['W']for x in p+n})==len({x['bank']for x in p+n})==1
 assert sum(x['ticks']for x in p+n)==d['ticks']
 a=Counter()
 for z in p+n:
  assert z['restored'] and z['ca3_trace_ablation'] and z['read']['vocab']==50257 and z['read']['presented']==z['capture']['encoded']['sha']
  assert len(z['frames'])==z['ticks'] and 0<z['prefill']<z['ticks']
  assert [f['tick']for f in z['frames']]==list(range(z['frames'][0]['tick'],z['frames'][0]['tick']+z['ticks']))
  for v in [*(z[k]for k in VECTOR_KEYS),*(z['capture'][k]for k in ('before','mixed','encoded')),z['read']['read']]:
   assert fp32_digest(v)==v['sha'];a['typed_vectors']+=1
  c=z['capture'];assert abs(norm(c['before'])-c['norm_before'])<2e-6 and abs(norm(c['mixed'])-c['norm_after'])<2e-6
  assert abs(cos(c['before'],c['mixed'])-c['angle_cos'])<2e-6
  if z in p and z['mode']!='off':
   assert c['authorized'] and c['applied'] and abs(cos(c['before'],c['mixed'])-math.cos(d['angle']))<2e-6
  else:
   assert not c['applied'] and c['before']['sha']==c['mixed']['sha']
  a['eventful']+=z['read']['eventful'];a['ticks']+=z['ticks']
 assert all(not x['capture']['authorized']for x in n)
 assert n[0]['read']==n[1]['read']and n[0]['frames']==n[1]['frames']
 assert d['unknown']=='no_current_witnessed_row'
 lookup={(x['key'],x['mode']):x for x in p}
 assert len(lookup)==18
 pairs=[]; effects=[]
 for k in range(2):
  ids={tag:f"{d['seed']}:{k}:{tag}"for tag in ('same','new','new_wrap')}
  for tag in ids:
   off,ctx,sham=[lookup[ids[tag],m]for m in MODES]
   assert len({x['selected_row']for x in (off,ctx,sham)})==1
   assert len({x['selected']['sha']for x in (off,ctx,sham)})==1
   assert len({x['capture']['before']['sha']for x in (off,ctx,sham)})==1
   assert off['frames'][:off['prefill']]==ctx['frames'][:ctx['prefill']]==sham['frames'][:sham['prefill']]
   for m,z in [('context',ctx),('sham',sham)]:
    effects.append(dict(seed=d['seed'],key=k,tag=tag,mode=m,**stages(off,z)))
  for m in MODES:
   for label,x,y in [('partner','same','new'),('wrapper','new','new_wrap')]:
    a0,b0=lookup[ids[x],m],lookup[ids[y],m]
    s=stages(a0,b0)
    assert s['row_same'] and s['selected_same']
    pairs.append(dict(seed=d['seed'],key=k,mode=m,contrast=label,**s))
 return dict(seed=d['seed'],raw_counts=dict(a),pairs=pairs,effects=effects,unknown=d['unknown'])
def main():
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 result=[]
 for seed in (4011,4013):
  f=a.raw/f'{seed}.json';d=json.loads(f.read_text());r=verify(d);r['raw_sha256']=hashlib.sha256(f.read_bytes()).hexdigest();result.append(r)
 summary={}
 pairs=list(itertools.chain.from_iterable(r['pairs']for r in result));effect=list(itertools.chain.from_iterable(r['effects']for r in result))
 for name,rows in [('pairs',pairs),('effects',effect)]:
  stats={}
  for m in MODES:
   for c in ('partner','wrapper') if name=='pairs' else ('effect',):
    s=[r for r in rows if r['mode']==m and (name=='effects'or r['contrast']==c)]
    if not s:continue
    stats[m+':'+c]={'n':len(s),'same':{k:sum(r[k]for r in s)for k in s[0] if k.endswith('_same')},'both_eventful':sum(r['both_eventful']for r in s),'mean_distances':{k:sum(r[k]for r in s)/len(s)for k in ('mixed_distance','encoded_distance','read_distance')}}
  summary[name]=stats
 out=dict(status='SOURCE_ONLY_READ_DIAGNOSTIC',releases=False,source_only=True,seeds=result,ticks=sum(r['raw_counts']['ticks']for r in result),typed_vectors=sum(r['raw_counts']['typed_vectors']for r in result),eventful=sum(r['raw_counts']['eventful']for r in result),summary=summary)
 a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
