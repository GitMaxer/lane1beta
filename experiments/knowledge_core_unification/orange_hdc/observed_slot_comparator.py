"""Detached exact observed-source slot lookup and raw within-slot physical scores."""
import json,sys,time,hashlib
from pathlib import Path
import panel as rp
from native_flat_scope import require
from source_bound_sbc import rank,transform

def audit(rows,queries,n,bl):
    t=time.perf_counter();index={}
    for r in rows:index.setdefault(r['key'],[]).append(r)
    build=time.perf_counter()-t;out=[]
    for q,key,ids,slot,tag in queries:
        t=time.perf_counter();subset=index.get(key,());meta_s=time.perf_counter()-t
        require(set(slot)=={r['episode_id']for r in subset},'independently witnessed exact slot roster')
        t=time.perf_counter();within=rank(q,subset,n,bl);score_s=time.perf_counter()-t
        whole=rank(q,rows,n,bl);whole_ids=[a for a,_ in whole];positive=[a for a,_ in within]
        out.append(dict(tag=tag,roster=[r['episode_id']for r in subset],candidate_count=len(subset),positive_ids=positive,raw_full_ids=whole_ids,
            metadata_slot=bool(subset),within_positive_slot=bool(positive),within_positive_source=bool(set(positive)&set(ids)),raw_full_slot=bool(set(whole_ids)&set(slot)),raw_full_source=bool(set(whole_ids)&set(ids)),exact_source_target_count=len(ids),lookup_s=meta_s,within_raw_score_s=score_s,positive_scores=within,no_authority=True))
    return dict(status='complete',rows=out,index_build_s=build)
def run(path):
    raw=path.read_bytes();x=json.loads(raw);p={q.source_id:q for q in rp.source_panel()}
    h=x['current_history_lifecycle'];require(x['status']=='complete'and x['root_restored']and h['address_geometry']['status']=='complete'and h['owner_exact'],'qualified historical actual roster')
    g=h['address_geometry'];rows=[{**r,'codes':tuple(tuple(c)for c in r['codes']),'key':tuple(r['key'])}for r in g['rows']];n,bl=g['geometry'][1:]
    live=[]
    for name,a in h['phase_probe']['arms'].items():
        for r in a['live_query_shadow']['rows']:
            q=p[r['source']];k=q.key+(q.context.literal,q.operation)
            live.append((tuple(tuple(c)for c in r['query']),k,r['exact_source_ids'],r['declared_slot_ids'],r['source']))
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),live=audit(rows,live,n,bl),no_native_return=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2))
