"""Observer-only audit of all 12 prior exposed-seed arms, no new physical ticks."""
import argparse,hashlib,json
from pathlib import Path
MODES=('stock','content_only','eos_only','freeze','count_matched','norm_matched')
TARGET=11376
RIVALS=(5897,3108)
def run(raw):
 results=[]
 for seed in (302,304):
  for mode in MODES:
   path=raw/f'fresh_{seed}_{mode}.json';doc=json.loads(path.read_text());r=doc['result']
   assert r['seed']==seed and r['mode']==mode
   for cue in ('off','factor'):
    for i in range(3):
     row=dict(seed=seed,mode=mode,cue=cue,form=i,archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),stages={})
     for stage in ('before','after'):
      a,b=[next(q for q in r[stage] if q['source_mode']==cue and q['i']==j) for j in (i,i+3)]
      assert a['history']==b['history'] and a['expected'][0]==TARGET and b['expected'][0]==RIVALS[0]
      x,y=[q['distributions'][0] for q in (a,b)]
      assert x['pos']==y['pos']==0 and x['prefix']==y['prefix']==[] and x['vocab_size']==y['vocab_size']==50257
      def margin(z,rival):return z['logits'][z['ids'].index(TARGET)]-z['logits'][z['ids'].index(rival)]
      row['stages'][stage]=dict(fresh=[x['fresh'],y['fresh']],m_short=[margin(x,v) for v in RIVALS],m_long=[margin(y,v) for v in RIVALS],delta=[margin(x,v)-margin(y,v) for v in RIVALS],logit_sha=[x['full_logit_sha'],y['full_logit_sha']],argmax=[x['decision_argmax'],y['decision_argmax']],rank=[x['rank'],y['rank']])
     results.append(row)
 return results
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 r=run(a.raw);a.out.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print('archived pairs',len(r),'all eventful',sum(all(z['fresh']) for t in r for z in t['stages'].values()),'of',len(r)*2)
 for seed in (302,304):
  for f in (0,1,2):
   xs=[t for t in r if t['seed']==seed and t['form']==f and all(all(z['fresh']) for z in t['stages'].values())]
   print(seed,f,len(xs),'quiet sign flips',sum(t['stages']['before']['delta'][0]>0>t['stages']['after']['delta'][0] for t in xs),'path worsens',sum(t['stages']['after']['delta'][1]<t['stages']['before']['delta'][1] for t in xs))
