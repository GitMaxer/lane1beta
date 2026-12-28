"""Independent exact arithmetic checker for the public synthetic matched-drift receipts."""
import json,statistics,math,sys,gzip
from fractions import Fraction
path=sys.argv[1]
with (gzip.open(path,'rt') if path.endswith('.gz') else open(path)) as f:d=json.load(f)
assert d
active=set(d[0]['summary'])-{'zero','trace_off'}
n=0;ep=0
for c in d:
 f=Fraction(1,c['grid'])
 for i,r in enumerate(c['receipts']):
  assert r['index']==i
  vals=[]
  for m,a in r['arms'].items():
   n+=1
   paid=a['paid'];q=paid['matched_quanta']
   assert q==sum(z['quanta'] for z in paid['zones'])
   assert Fraction(paid['actual_l1'])==2*f*q
   assert Fraction(paid['cost'])==Fraction(c['price'])*Fraction(paid['actual_l1'])
   assert Fraction(paid['disposable_atp_debit'])==Fraction(paid['cost'])
   assert paid['cost']==sum(z['cost'] for z in paid['zones'])
   for z in a['paid']['zones']:
    assert Fraction(z['before'])-Fraction(z['after'])==Fraction(z['debit'])==Fraction(z['cost'])
    assert z['cost']<=z['limit']+1e-12
   if m in active:vals.append((paid['actual_l1'],paid['disposable_atp_debit'],q))
   else:assert paid['actual_l1']==0 and paid['cost']==0
  assert len(vals)==len(active) and len(set(vals))==1 and vals[0][2]==r['matched_quanta']
  ep+=1
 for m,s in c['summary'].items():
  assert math.isclose(s['balanced_accuracy'],sum(s[k]['accuracy'] for k in ('a_acquisition','b_acquisition','a_unique_retention'))/3,abs_tol=1e-12)
  assert math.isclose(s['balanced_margin'],sum(s[k]['margin'] for k in ('a_acquisition','b_acquisition','a_unique_retention'))/3,abs_tol=1e-12)
  assert sum(r['arms'][m]['paid']['actual_l1'] for r in c['receipts'])==s['cumulative_actual_l1']
  assert sum(r['arms'][m]['paid']['disposable_atp_debit'] for r in c['receipts'])==s['cumulative_atp_debit']
result=dict(fixtures=len(d),visits=ep,arm_episodes=n,active_modes=len(active),mean={m:{v:statistics.mean(c['summary'][m][v] for c in d) for v in ('balanced_accuracy','balanced_margin')} for m in d[0]['summary']})
if 'history' in active and 'native_budget' in active:
 result['history_over_native_margin_wins']=sum(c['summary']['history']['balanced_margin']>c['summary']['native_budget']['balanced_margin'] for c in d)
print(json.dumps(result,indent=2))
