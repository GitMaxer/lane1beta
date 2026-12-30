"""Independent exact recorded G8 native source/CA3/score collision audit."""
import argparse,base64,collections,gzip,hashlib,json,lzma
from pathlib import Path
import numpy as np
SEEDS=(4001,4003,4007)
def sha(b):return hashlib.sha256(b).hexdigest()
def array(x):
 b=base64.b64decode(x['b64'],validate=True);assert sha(b)==x['sha256'];return np.frombuffer(b,dtype=np.dtype(x['dtype'])).reshape(x['shape'])
def audit(raw):
 rows=[json.loads(l)for l in raw.splitlines()];start=rows[0];seed=start['seed'];assert seed in SEEDS and rows[-1]['status']=='A_GATE_NOT_ACCEPTED' and rows[-1]['B_started'] is False
 panels={(x['tag'],x['key']):x for x in rows if x['stage']=='panel'};train=[x for x in rows if x['stage']=='training'];writes=[x for x in rows if x['stage']=='ca3_write'];assert len(train)==3 and len(writes)==72 and sum(t['physical_ticks']for t in train)==720 and len(panels)==16
 for x in panels.values():
  for r in x['ranks']:
   assert r['eventful'] and r['full_vocabulary_count']==50257
   raw_scores=base64.b64decode(r['score_f32_b64'],validate=True);assert sha(raw_scores)==r['score_f32_sha256'];scores=np.frombuffer(raw_scores,dtype='<f4');assert len(scores)==50257 and int(np.argmax(scores))==r['winner']
 groups=collections.defaultdict(collections.Counter)
 for w in writes:
  array(w['q']);array(w['pole_after']);groups[w['selected']].update(w['response_content_ids'])
 assert groups[0]==groups[5]==collections.Counter({2266:9,25706:9})
 result={'seed':seed,'raw_sha256':sha(raw),'train_ticks':sum(t['physical_ticks']for t in train),'teacher_scored':sum(t['scored']for t in train),'teacher_positions':sum(t['expected_positions']for t in train),'ca3_writes':len(writes),'writer_groups':{str(k):dict(v)for k,v in sorted(groups.items())},'fresh_exact':sum(x['exact']for (t,k),x in panels.items()if t=='fresh-A'),'acquired_exact':sum(x['exact']for (t,k),x in panels.items()if t=='acquired-A'),'eval_ticks':sum(x['actual']['physical_ticks']for x in panels.values()),'terminal':rows[-1],'paired':[]}
 for tag in ('fresh-A','acquired-A'):
  for v in (0,2):
   a,b=[panels[(tag,f'A-{i}-{v}')]for i in(0,1)]
   physical=lambda z:[e for e in z['events']if e['stage']=='physical'];pa,pb=physical(a),physical(b);assert pa==pb
   f=lambda z:next(e for e in z['events']if e['stage']=='primary_filter')['selected'];sa,sb=f(a),f(b);assert sa!=sb and 25706 in sa and 2266 in sb
   aa,bb=[next(e for e in z['events']if e['stage']=='ca3_cleanup')for z in(a,b)]
   hashes=[([r['score_f32_sha256']for r in z['ranks']],[r['winner']for r in z['ranks']])for z in(a,b)];assert hashes[0]==hashes[1]
   if tag=='acquired-A':assert aa['top_index']==bb['top_index'] and aa['pole']['sha256']==bb['pole']['sha256'] and aa['q']['sha256']!=bb['q']['sha256']
   result['paired'].append(dict(tag=tag,variant=v,primary_a=sa,primary_b=sb,ca3_index=aa['top_index'],query_a=aa['q']['sha256'],query_b=bb['q']['sha256'],selected_pole=None if aa['pole']is None else aa['pole']['sha256'],physical_pair_frames=len(pa),score_hashes=hashes[0][0],winners=hashes[0][1]))
 assert result['acquired_exact']==6 and result['fresh_exact']==0
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',nargs=3,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();rows=[audit(gzip.decompress(x.read_bytes())if x.suffix=='.gz'else lzma.decompress(x.read_bytes())if x.suffix=='.xz'else x.read_bytes())for x in a.raw];assert tuple(r['seed']for r in rows)==SEEDS;a.out.write_text(json.dumps(dict(scope='same-source actual native G8 A gate only; no B treatment',rows=rows),indent=2)+'\n');print([(r['seed'],r['teacher_scored'],r['eval_ticks'],r['acquired_exact'])for r in rows])
