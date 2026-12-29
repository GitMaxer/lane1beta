"""Detached audit of actual native primary retrieval and final deduplication."""
import gzip,json,hashlib,math
from pathlib import Path
out={};root=Path(__file__).parent
for s in (2203,2213):
 p=root/f'{s}-stock-results'/f'{s}-stock-main.jsonl.gz'
 n=[json.loads(l)for l in gzip.open(p,'rt')];pairs=[]
 for r in [z['row']for z in n if z['stage']=='free'and z['label']=='after_A360']:
  u=[z for z in r['cleanup']if z['path']=='primary'];assert len(u)==2
  a,b=u;v,w=a['actual']['output']['values'],b['actual']['output']['values']
  cos=sum(x*y for x,y in zip(v,w))/(sum(x*x for x in v)*sum(x*x for x in w))**.5
  sa=set(a['sdr']['active']);sb=set(b['sdr']['active'])
  pairs.append({'case':r['case_id'],'cosine':cos,'distinct_top_ids':a['actual']['top_id']!=b['actual']['top_id'],'distinct_source_sdr':sa!=sb,'final_single':len(r['prep'][0]['poles'])==1,'top_ids':[a['actual']['top_id'],b['actual']['top_id']],'scores':[a['actual']['top_resonance'],b['actual']['top_resonance']],'source_jaccard':len(sa&sb)/len(sa|sb)})
 assert len(pairs)==16
 out[str(s)]={'receipt_sha':hashlib.sha256(p.read_bytes()).hexdigest(),'pairs':pairs,'qualifying':sum(z['cosine']>.88 and z['distinct_top_ids'] and z['distinct_source_sdr'] and z['final_single']for z in pairs)}
print(json.dumps(out,indent=2))
