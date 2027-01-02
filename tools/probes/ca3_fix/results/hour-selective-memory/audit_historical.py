"""Exact per-identity historical raw parity, mode difference surfaced."""
import json,sys,math
from pathlib import Path
new=Path(sys.argv[1]);old=Path(sys.argv[2])
def load(p):return [json.loads(l)for l in p.read_text().splitlines()]
a=load(new);b=load(old);h={(v['label'],v['case']):v['row']for v in b if v['stage']=='free' and v.get('arm')=='control'}
z={'start_owner_exact':a[0]['owner']==b[0]['owner'],'runtime_exact':a[0]['runtime']==b[0]['runtime'],'panels':{}}
for v in a:
 if v['stage']!='free' or v.get('arm')!='control' or (v['label'],v['case']) not in h:continue
 r=v['row'];o=h[v['label'],v['case']];p=r['prep'][0];q=o['prep'][0]
 dist=math.sqrt(sum((x-y)**2for x,y in zip(p['chosen']['values'],q['chosen']['values'])))
 z['panels'].setdefault(v['label'],[]).append({'case':v['case'],'raw_exact':r==o,'decision_exact':r['decision_ids']==o['decision_ids'],'chosen_sha_exact':p['chosen']['sha']==q['chosen']['sha'],'raw_query_exact':p['raw']['sha']==q['raw']['sha'],'pole_exact':[x['sha']for x in p['poles']]==[x['sha']for x in q['poles']],'query_l2':dist,'mode':p['mode'],'historical_mode':q['mode']})
z['counts']={k:{'n':len(v),**{f:sum(x[f]for x in v)for f in ('raw_exact','decision_exact','chosen_sha_exact','raw_query_exact','pole_exact')},'mean_chosen_l2':sum(x['query_l2']for x in v)/len(v)} for k,v in z['panels'].items()}
print(json.dumps(z,indent=2))
