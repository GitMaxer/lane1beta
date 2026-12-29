"""Actual native output metrics: no re-ranking, no inferred correct tokens."""
import argparse,json
from pathlib import Path
G,Q,P,EOS=11376,5897,3108,50256
def calc(d):
 out={}
 for cue in ('off','factor'):
  rows=[q for q in d['after'] if q['source_mode']==cue]
  assert len(rows)==13 and sorted(q['i'] for q in rows)==list(range(13))
  known=[q for q in rows if q['i']<6];held=[q for q in known if q['i'] not in (0,3)];neg=[q for q in rows if q['kind']=='negative']
  assert all(q['owner'] is None for q in neg)
  def score(x,t):return x['logits'][x['ids'].index(t)]
  contrasts=[]
  for i in range(3):
   a,b=known[i],known[i+3];assert a['expected'][0]==G and b['expected'][0]==Q
   def m(r,v):return score(r,G)-score(r,v)
   contrasts.append(dict(form=i,fresh=[a['fresh'],b['fresh']],ranks=[a['rank'],b['rank']],garden_quiet=m(a,Q)-m(b,Q),garden_path=m(a,P)-m(b,P),garden_quiet_common_mode=.5*(m(a,Q)+m(b,Q)),garden_quiet_joint_separation_clearance=min(m(a,Q),-m(b,Q)),garden_absolute_margin_vs_quiet=m(a,Q),garden_absolute_margin_vs_path=m(a,P),quiet_absolute_margin_vs_garden=-m(b,Q),quiet_absolute_margin_vs_path=score(b,Q)-score(b,P)))
  out[cue]=dict(known_complete=sum(q['byte_complete'] for q in known),heldout_complete=sum(q['byte_complete'] for q in held),first_correct=sum(q['fresh'] and q['argmax']==q['expected'][0] for q in known),role_eventful=sum(q['fresh'] for q in known),negatives_emit=sum(any(t!=EOS for t in q['decoder']) for q in neg),negative_n=len(neg),contrasts=contrasts,known_decisions=[q['decoder'] for q in known])
 return dict(seed=d['seed'],mode=d['mode'],physical_ticks=d['physical_ticks'],sll=d['sll'],panel_ticks=d['panel_ticks'],known_owner_unchanged=d['pre_state']['owners_sha']==d['post_state']['owners_sha'],vocab_unchanged=d['pre_state']['vocab_sha']==d['post_state']['vocab_sha'],negative_owner_count=d['negative_owner_count'],literal_complete=sum(q['complete'] for q in d['controls']),literal_decisions=[q['decisions'] for q in d['controls']],cues=out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);a=p.parse_args()
 rs=[calc(json.loads((a.dir/f'{seed}_{mode}.json').read_text())) for seed in (302,304) for mode in ('stock','guard','sham')]
 (a.dir/'behavior.json').write_text(json.dumps(rs,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
 for d in rs:print(d['seed'],d['mode'],'ticks',d['physical_ticks'],'SLL',d['sll'],'literal',d['literal_complete'],[(k,v['known_complete'],v['heldout_complete'],v['first_correct'],v['negatives_emit'],[round(z['garden_quiet'],3) for z in v['contrasts']]) for k,v in d['cues'].items()])
