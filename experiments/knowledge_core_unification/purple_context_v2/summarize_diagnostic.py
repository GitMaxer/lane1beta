"""Publish scalar contrast summary only, never raw owner data."""
import argparse,json,math
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('local_diag',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
r=json.loads(a.local_diag.read_text());assert r['initial_match'] and all(r['native_lesson_matches']) and len(r['native_lesson_matches'])==4
assert len(r['stages'])==5 and len(r['changes'])==4
s=[]
for x in r['stages']:
 assert len(x['cases'])==4 and all(z['eventful']for z in x['cases'])
 s.append(dict(step=x['step'],exact=x['exact'],first=x['first'],eos_first=x['eos_first'],partner_cosine_min=min(x['partner_read_cosines']),partner_cosine_max=max(x['partner_read_cosines']),eventful=sum(z['eventful']for z in x['cases']),target_eos_margin_min=min(z['target_minus_eos']for z in x['cases']),target_eos_margin_max=max(z['target_minus_eos']for z in x['cases'])))
# First acquired case before and after the second (other partner) lesson.
first=r['changes'][0]['trained_case'];second=r['changes'][1]['trained_case'];assert first!=second
x,y=r['stages'][1]['cases'][first],r['stages'][2]['cases'][first]
assert x['exact'] and not y['exact'] and y['first_is_eos']
cells=[c for c in r['changes'][1]['cells']if c['case']==first]
assert {c['rival_kind']for c in cells}=={'EOS','taught'} and all(math.isfinite(c['realized_delta'])for c in cells)
summary=dict(seed=r['seed'],mode=r['mode'],verified_initial_receipt=True,verified_native_lesson_receipts=4,physical_ticks=r['ticks'],sll_updates=r['updates'],free_calls=r['free_calls'],stages=s,first_acquired_then_lost=dict(before=dict(rank=x['rank'],target_minus_eos=x['target_minus_eos']),after=dict(rank=y['rank'],target_minus_eos=y['target_minus_eos']),crossed_scalar_contrasts=[{k:v for k,v in c.items()if k!='case'}for c in cells]))
a.out.write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
print(summary['first_acquired_then_lost'])
