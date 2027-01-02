"""Cross-check writer observation against witness before native owner dispatch."""
from strict import strict_graph

def validated_witness(rows,witness):
 good={}
 for r in rows:
  s=r['stores'][0];eid=s.get('eid')
  if not s['accepted'] or r['planned_chronology'] is None or eid not in witness:continue
  w=witness[eid]
  if (len(w.get('hashes',()))==5 and list(w['hashes'][:4])==s['stored_hashes']
      and w['hashes'][4]==r['query']['resolved_sha'] and s['stored_hashes']==r['query']['hashes']):
   good[eid]=w
 return good
def writer_graph(h,run,rows,witness):
 return strict_graph(h,run,rows,validated_witness(rows,witness))
