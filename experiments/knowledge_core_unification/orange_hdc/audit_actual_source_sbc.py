"""Actual archived live raw queries and qualified current historical source geometry."""
import sys,json,hashlib
from pathlib import Path
import panel as rp
from native_flat_scope import require
from source_bound_sbc import transform,rank
from collision_aware_sbc import audit as rarity
from receipt_serialization import equal

def run(path,verified):
    raw=path.read_bytes();x=json.loads(raw);v=json.loads(verified.read_bytes());require(x['status']=='complete'and x['root_restored']and v['source_sha']==hashlib.sha256(raw).hexdigest(),'exact terminal source/run evidence')
    h=x['current_history_lifecycle'];require(h['status']=='complete'and h['owner_exact']and h['retention_permission']is False,'observed actual lifecycle candidate only')
    g=h['address_geometry'];require(g['status']=='complete'and g['no_retention_authority'],'actual raw stored code receipt')
    rows=[{**r,'codes':tuple(tuple(c)for c in r['codes']),'key':tuple(r['key'])}for r in g['rows']]
    n,bl=g['geometry'][1:];p={q.source_id:q for q in rp.source_panel()};ids={r['episode_id']for r in rows};source=v['source_table']
    require(ids==set(map(int,source))and all(tuple(source[str(r['episode_id'])]['key'])+(source[str(r['episode_id'])]['context'],source[str(r['episode_id'])]['operation'])==r['key']for r in rows),'independent current historical source roster')
    phase=h['phase_probe'];stock=phase['arms']['stock'];require(phase['status']=='complete'and phase['root_restored']and phase['no_gate_override']and all(equal(x['actual_free_eval'][s],stock['evaluations'][s])for s in phase['source_panel']),'original stock actual read exact')
    live=[{**r,'arm':name}for name,a in phase['arms'].items()for r in a['live_query_shadow']['rows']]
    for r in live:
        q=p[r['source']];k=q.key+(q.context.literal,q.operation)
        expected=sorted(i for i,s in source.items()if s['source']==r['source'])
        require(sorted(map(int,expected))==r['exact_source_ids']and sorted(row['episode_id']for row in rows if row['key']==k)==r['declared_slot_ids']and r['resident_count']==len(rows),'independent actual phase live source slot join')
    results=[]
    for seed in(13101,13103,13105,13107):
        encoded=[{**r,'codes':transform(r['codes'],r['key'],n,bl,seed)}for r in rows];cases=[]
        for r in live:
            q=p[r['source']];raw_code=tuple(tuple(c)for c in r['query']);k=q.key+(q.context.literal,q.operation)
            rr=[i for i,_ in rank(raw_code,rows,n,bl)]
            bb=[i for i,_ in rank(transform(raw_code,k,n,bl,seed),encoded,n,bl)]
            source_ids=set(r['exact_source_ids']);slot_ids=set(r['declared_slot_ids'])
            cases.append(dict(source=r['source'],tick=r['tick'],raw=rr,bound=bb,native=r['native'],native_exact=r['exact'],exact_sources=sorted(source_ids),declared_slots=sorted(slot_ids),raw_slot_top1=bool(rr and rr[0]in slot_ids),bound_slot_top1=bool(bb and bb[0]in slot_ids),raw_slot_top5=bool(set(rr)&slot_ids),bound_slot_top5=bool(set(bb)&slot_ids),raw_source_hit=bool(set(rr)&source_ids),bound_source_hit=bool(set(bb)&source_ids),metadata_slot_oracle=bool(slot_ids)))
        results.append(dict(seed=seed,cases=cases))
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),native_stock_parity=True,actual_live_queries=len(live),geometry=results,rarity=rarity(rows,n,bl,live),no_native_return=True)
if __name__=='__main__':Path(sys.argv[3]).write_text(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
