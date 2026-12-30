"""Actual source-bound return vs independently witnessed exact slot metadata."""
import json,sys,hashlib
from pathlib import Path
import panel as rp
from native_flat_scope import require
from source_bound_sbc import rank
from verify_native_source_history import expected_fact
from bpe_input import BPECodec
def run(path,assets):
 raw=path.read_bytes();x=json.loads(raw);require(x['status']=='complete'and x['root_restored'],'complete actual rank source fork')
 p={q.source_id:q for q in rp.source_panel()};facts=rp.observed_facts();codec=BPECodec(assets);source={}
 for l in x['lessons']:
  q=p[l['sid']];w=l['actual_source_write_witnesses'][0];s=w['source'];require(w['status']=='witnessed_historical_write'and s['raw_sha']==hashlib.sha256(q.raw).hexdigest()and s['source_bpe']==list(codec.tokens(q.raw)[0])and s['fact_evidence']==expected_fact(q,facts),'independent historical source witness')
  source[w['episode_id']]=q.key+(q.context.literal,q.operation)
 loaded=x.get('historical_address_roster');rows=None
 if loaded is not None:
  rows=[{**r,'codes':tuple(tuple(c)for c in r['codes']),'key':tuple(r['key'])}for r in loaded];require(set(source)=={r['episode_id']for r in rows}and all(source[r['episode_id']]==r['key']for r in rows),'exact observed source metadata roster')
 out=[]
 for r in x['arms']['cue_token_bound']['actual_retrieval']:
  if not r['research_override']:continue
  q=p[r['source']];k=q.key+(q.context.literal,q.operation);slot=sorted(i for i,v in source.items()if v==k)
  require(r.get('slot_ids')==slot,'independent current role/context/operation slot membership')
  structural=sorted(r['returned'])==slot
  z=dict(source=r['source'],slot=slot,actual_bound=r['returned'],same_exact_slot_set=structural,independent_score_reproduced=False)
  if rows is not None:
   raw_query=tuple(tuple(c)for c in r['raw_query']);within=rank(raw_query,[v for v in rows if v['key']==k],len(raw_query[0]),x['geometry'][2]);ids=[i for i,_ in within];scores=[round(s/x['geometry'][0],4)for _,s in within]
   z.update(direct_raw_ids=ids,direct_raw_scores=scores,actual_bound_scores=r['returned_scores'],independent_score_reproduced=ids==r['returned']and scores==r['returned_scores'])
  out.append(z)
 return dict(status='complete',seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),rows=out,all_raw_roster_available=rows is not None,no_native_return=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2))
