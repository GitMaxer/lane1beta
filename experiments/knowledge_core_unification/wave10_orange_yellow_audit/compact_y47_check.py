"""Cross-check compact donor Y47/Y58/Y60 joins, not independent owner raw replay."""
from pathlib import Path
import json,sys,hashlib
D=Path(sys.argv[1]);Y=D/'yellow';A={a['arm']:a for a in map(lambda p:json.loads(p.read_bytes()),(Y/'y47/evidence').glob('3781-*.audit.json'))};Q={a['arm']:a for a in json.loads((Y/'y58/results.json').read_bytes())};Z={a['arm']:a for a in json.loads((Y/'y60/results.json').read_bytes())};J={a['arm']:a for a in json.loads((Y/'y47/evidence/credit_joins_3781.json').read_bytes())}
assert set(A)==set(Q)==set(Z)==set(J)=={'stock','gain25','gain0'}
assert len({a['initial_owner']for a in A.values()})==1 and all(a['training_ticks']==1080 for a in A.values())
base=set(Z['stock']['correct']);out={}
for arm,a in A.items():
 q,z,j=Q[arm],Z[arm],J[arm];m=a['metrics'];assert a['raw_sha256']==q['raw_sha256']==z['raw_sha256'] and a['seed']==q['seed']==z['seed']==j['seed']==3781
 assert m['all']==m['old']+m['new']==len(set(z['correct'])) and m['eventful']==m['learned_EOS']==36
 assert len(base&set(z['correct']))==z['stock_correct_retained']==19 and len(set(z['correct'])-base)==z['new_correct']
 n=z['negative'];assert len(n)==6 and all(not v['authority']for v in n.values());assert sum(v['blank_eos']for v in n.values())==z['negative_blank_eos'] and sum(v['score_checks']for v in n.values())==z['negative_full_vocab_checks']
 assert q['common_positions']==194 and q['common_onsets']==106 and q['stats']['cross']['n']==468 and q['stats']['cross']['negative']==416
 assert q['actual_scored_total']==j['actual_ordered_onset_credit_joins']+j['actual_ordered_stop_credit_joins']
 out[arm]=dict(raw_sha=a['raw_sha256'],exact=m['all'],old=m['old'],new=m['new'],stock_retained=z['stock_correct_retained'],negative_content=sum(bool(v['content'])for v in n.values()),negative_blank_EOS=z['negative_blank_eos'],cross_negative_count=q['stats']['cross']['negative'],cross_negative_cos=q['stats']['cross']['mean_negative_cos'],cross_negative_dot=q['stats']['cross']['mean_negative_dot'],qualified_onset_credit=j['actual_ordered_onset_credit_joins'],qualified_stop_credit=j['actual_ordered_stop_credit_joins'])
result=dict(scope='compact donor receipt join and arithmetic only; raw not replayed',arms=out,negative_cos_ratio={a:b['cross_negative_cos']/out['stock']['cross_negative_cos']for a,b in out.items()},same_initial_owner=True,training_ticks_total=sum(a['training_ticks']for a in A.values()))
(D/'compact_y47_check.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
