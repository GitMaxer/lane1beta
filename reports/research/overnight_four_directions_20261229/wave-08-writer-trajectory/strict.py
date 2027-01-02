"""Fresh actual trainer-receipt gate before native address and trajectory check."""
from byte_window import digest
from ledger import replay_ledger,key
from direct import build_graph,path,replay_native

def strict_graph(h,run,rows,witness):
    replay_ledger(run,rows)
    good={}
    attempts={}
    for r in rows:
        s=r['stores'][0]
        if r['certified'] and s['accepted'] and r['planned_chronology'] is not None:
            eid=s['eid']
            if eid in attempts:raise ValueError('duplicate authoritative ID')
            attempts[eid]=(r,s)
    for ep in h.episodes:
        if len(ep)<6 or not isinstance(ep[5],dict):continue
        pl=ep[5];eid=pl.get('dht_episode_id')
        if type(eid) is not int or eid not in attempts or eid not in witness:continue
        r,s=attempts[eid];w=witness[eid]
        if (w.get('occurrence')!=r['occurrence'] or w.get('chronology')!=r['planned_chronology']
                or w.get('receipt')!=s['stored_receipt'] or pl.get('learning_receipt')!=s['stored_receipt']
                or pl.get('target_ids')!=r['targets'] or not isinstance(pl.get('key'),str)
                or digest(pl['key'].encode())!=s['key_sha']):
            continue
        good[eid]=w
    return build_graph(h,good)
def dispatch(h,run,rows,witness,ids,direction,limit=4):
    if not ids:return replay_native(h.vsa_dht,ids,direction,witness)
    fresh=strict_graph(h,run,rows,witness)
    if path(fresh,ids[0],direction,limit)!=ids:raise ValueError('writer receipt/owner/route changed')
    return replay_native(h.vsa_dht,ids,direction,witness)
