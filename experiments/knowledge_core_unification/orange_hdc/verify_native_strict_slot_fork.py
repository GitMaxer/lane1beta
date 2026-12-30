"""Independent actual strict-source-return metric and negative veto."""
import json,sys,hashlib
from pathlib import Path
from native_flat_scope import require
from source_bound_sbc import rank
from verify_native_source_dht_fork import run as base
def run(path,assets):
    raw=path.read_bytes();x=json.loads(raw);base_result=base(path,assets,'cue_token_position'in x['arms'],True,'cue_token_predecision'in x['arms']);arm=x['arms']['cue_token_strict'];b=x['arms']['cue_token_bound']
    require(x['negative_strict']==x['negative']and all(not v['research_override']for v in x['negative_strict_retrieval']),'exact negative original path')
    table=[{**r,'codes':tuple(tuple(c)for c in r['codes']),'key':tuple(r['key'])}for r in x['historical_address_roster']];rows=[]
    for r in arm['actual_retrieval']:
        if not r['research_override']:continue
        slot=r['slot_ids'];rows0=[v for v in table if v['episode_id']in slot];q=tuple(tuple(c)for c in r['raw_query']);want=rank(q,rows0,x['geometry'][1],x['geometry'][2]);pairs=[(i,round(s/x['geometry'][0],4))for i,s in want]
        require(pairs==list(zip(r['returned'],r['returned_scores']))and r['research_scored_rows']==len(slot)and r['research_full_roster_rows']==len(table)and r['research_original_stock_called'],'exact current strict raw metric, no cost conflation')
        rows.append(dict(source=r['source'],scored=len(slot),full=len(table),exact=True))
    return dict(status='complete',seed=x['seed'],source_sha=hashlib.sha256(raw).hexdigest(),base=base_result,strict_rows=rows,negative_exact=True,strict_correct=arm['correct'],geometric_correct=b['correct'],no_performance_claim=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[3])),indent=2))
