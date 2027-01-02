"""Detached directed DHT replay over verified resident chronology, no default change."""
from collections import Counter,defaultdict
import hashlib,json
from ziwago.memory.hippocampus import _episode_chronology,_chronology_key,_chronology_conflicts,_provenance_adjacent

def digest(x):return hashlib.sha256(x).hexdigest()
def thash(x):return digest(x.detach().cpu().contiguous().numpy().tobytes())
def prefix_key(rows):return tuple(tuple(r['ids']) for r in rows)

def build_graph(h,witness):
    """Reuse native strict chronology; additionally bind it to a captured owner.
    No PPR edges are reclassified as causal; chronology is independently attested.
    Witness is a controlled snapshot; not an authenticated durable ledger.
    """
    live=h.vsa_dht.episodes_vsa
    rows=h.episodes
    recs=[_episode_chronology(ep) for ep in rows]
    counts=Counter(_chronology_key(r) for r in recs if r is not None)
    conflicts=_chronology_conflicts(recs)
    claims=defaultdict(list)
    for i,ep in enumerate(rows):
        if len(ep)>5 and isinstance(ep[5],dict):
            eid=ep[5].get('dht_episode_id')
            if type(eid) is int:claims[eid].append(i)
    candidates=[]
    for eid,indices in claims.items():
        if len(indices)!=1 or eid not in live or eid not in witness:continue
        i=indices[0]; ep=rows[i]; r=recs[i]; w=witness[eid]
        if r is None or counts[_chronology_key(r)]!=1 or _chronology_key(r)[:2] in conflicts or r!=w['chronology']:continue
        if ep[5].get('query_context') is None or ep[5].get('query') is None:continue
        try:
            actual=[thash(t.flatten()) for t in [*ep[:3],ep[5]['query_context'],ep[5]['query']]]
        except (AttributeError,TypeError,ValueError,RuntimeError,IndexError):
            continue
        if actual!=w['hashes']:continue
        if tuple(tuple(c) for c in h.vsa_dht.episode_slot_codes.get(eid,()))!=tuple(tuple(c) for c in w['codes']):continue
        candidates.append((i,ep,eid))
    checked=h.check_language_owner_addresses(candidates)
    unique={_chronology_key(recs[i]):eid for i,ep,eid in candidates if checked.get(i,False)}
    owners={eid:i for i,ep,eid in candidates if checked.get(i,False)}
    nxt={};prev={}
    for key,eid in unique.items():
        j=unique.get((*key[:2],key[2]+1))
        if j is not None and _provenance_adjacent(recs[owners[eid]],recs[owners[j]],1,counts,conflicts):
            nxt[eid]=j;prev[j]=eid
    return dict(owners=owners,next=nxt,prev=prev,conflicts={str(k):v for k,v in conflicts.items()})

def count_prefixes(witness):
    # Count-only: no episode identifiers in the registry.
    return Counter(tuple(tuple(x) for x in w['prefix']) for w in witness.values())

def admit_seed(returned,observations,witness,graph,multiplicity):
    key=prefix_key(observations)
    if not key or multiplicity.get(key)!=1:return None
    ids=[i for i in dict.fromkeys(returned) if i in graph['owners'] and i in witness and tuple(tuple(x) for x in witness[i]['prefix'])==key]
    return ids[0] if len(ids)==1 else None

def path(graph,seed,direction,limit=3):
    if direction not in ('forward','reverse') or type(limit) is not int or limit<1:raise ValueError('invalid route controls')
    if seed not in graph['owners']:return []
    edges=graph['next' if direction=='forward' else 'prev']
    ids=[seed]
    while len(ids)<limit and ids[-1] in edges:
        j=edges[ids[-1]]
        if j in ids or j not in graph['owners']:raise ValueError('invalid directed graph')
        ids.append(j)
    return ids

def replay_native(dht,ids,direction,witness):
    # No replay of an invalid seed. Check native unbinding against actual capture.
    if direction not in ('forward','reverse') or len(ids)!=len(set(ids)):
        raise ValueError('invalid replay selection')
    # Preflight the complete selection before any gamma counter mutation.
    for eid in ids:
        if eid not in dht.episodes_vsa or eid not in witness:raise ValueError('stale directed selection')
        bound,_=dht.episodes_vsa[eid]
        codes=tuple(tuple(c) for c in witness[eid]['codes'])
        stored=dht.episode_slot_codes.get(eid)
        if stored!=codes or len(bound)!=len(codes) or len(codes)!=dht.n_shards:
            raise ValueError('stale address receipt')
        if any(dht.unbind(b,role)!=c for b,role,c in zip(bound,dht.role_codes,codes)):
            raise ValueError('corrupt bound address')
    before=dht.gamma_tick_counter;good=total=0
    for eid in ids:
        for _ in range(5):
            out=dht.two_clock_replay_step(eid,reverse=direction=='reverse')
            assert out['episode_id']==eid
            for s,f in zip(out['recovered_shard_indices'],out['recovered_fillers']):
                good+=tuple(f)==tuple(witness[eid]['codes'][s]);total+=1
    assert dht.gamma_tick_counter-before==5*len(ids)
    return dict(gamma_steps=5*len(ids),fillers=total,correct=good)

def replay_revalidated(h,ids,direction,witness,limit=3):
    # Rebuild a fresh snapshot at dispatch; no concurrency protection here.
    if not ids:return replay_native(h.vsa_dht,ids,direction,witness)
    fresh=build_graph(h,witness)
    if path(fresh,ids[0],direction,limit)!=ids:
        raise ValueError('resident trajectory changed since selection')
    return replay_native(h.vsa_dht,ids,direction,witness)
