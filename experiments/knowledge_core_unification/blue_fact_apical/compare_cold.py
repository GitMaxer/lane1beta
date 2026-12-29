"""Actual paired cold/learned physical and W receipt comparison across arms."""
import argparse,json,collections
from pathlib import Path
def read(f):
 waves=collections.defaultdict(list);wr=collections.defaultdict(list);wave=0
 for line in f.open():
  r=json.loads(line)
  if r['stage']=='wave_begin':wave=r['wave']
  if r['stage']=='relation_token_result':waves[wave].append(r)
  if r['stage']=='writer':wr[wave].append(r)
 return waves,wr
def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 base,bw=read(a.directory/'shared_fact.jsonl');d={}
 for f in sorted(a.directory.glob('*.jsonl')):
  arm=f.stem
  if arm=='shared_fact':continue
  ra,wa=read(f);d[arm]={}
  for wave in (1,2,3):
   b=base[wave];v=ra[wave];assert len(b)==len(v)==len(bw[wave])==len(wa[wave])==48
   assert all((x['source'],x['pos'],x['prefix'])==(y['source'],y['pos'],y['prefix'])for x,y in zip(b,v))
   d[arm][wave]=dict(positions=48,presented_same=sum(x['actual_presented']==y['actual_presented'] for x,y in zip(b,v)),score_same=sum(x['score_f32_sha256']==y['score_f32_sha256']for x,y in zip(b,v)),winner_same=sum(x['raw_winner']==y['raw_winner']for x,y in zip(b,v)),W_same=sum(x['receipt']['w_after']==y['receipt']['w_after']for x,y in zip(bw[wave],wa[wave])))
  assert all(d[arm][1][k]==48 for k in ('presented_same','score_same','winner_same','W_same'))
 a.out.write_text(json.dumps(d,indent=2,allow_nan=False));print(d)
if __name__=='__main__':main()
