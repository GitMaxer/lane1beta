"""Exact edit-aligned continuation role; no candidate outside native horizon."""
from native_flat_scope import require
EOS=50256
def positions(prefix,sequence):
    require(type(prefix)is tuple and type(sequence)is tuple and len(prefix)<=64 and 0<len(sequence)<=65 and all(type(t)is int and 0<=t<=EOS for t in prefix+sequence) and sequence[-1]==EOS and EOS not in sequence[:-1],'bounded exact native prefix and terminal sequence')
    if EOS in prefix:return (),None
    # j consumes historical content only; EOS remains a legitimate next position.
    target=sequence[:-1];row=list(range(len(target)+1))
    for i,a in enumerate(prefix,1):
        nextrow=[i]
        for j,b in enumerate(target,1):
            nextrow.append(min(row[j]+1,nextrow[-1]+1,row[j-1]+(a!=b)))
        row=nextrow
    best=min(row)
    return tuple(i for i,v in enumerate(row)if v==best),best
def conservative(prefix,observed,native_votes):
    """observed rows: (actual episode ID, original stored sequence, native strength)."""
    if not observed:return dict(status='no_native_positive_votes',positions=[],votes={})
    pos=len(prefix);out={};struct=[];all_tokens=set()
    for eid,seq,strength in observed:
        require(type(eid)is int and eid>=0 and 0<strength<=1,'actual positive native strength')
        js,cost=positions(prefix,seq);tokens={seq[j]for j in js}
        item=dict(episode_id=eid,positions=list(js),cost=cost,tokens=sorted(tokens));struct.append(item)
        if not js or len(tokens)!=1 or any(j<pos or j>=pos+16 for j in js):
            return dict(status='ambiguous_or_outside_native_horizon',positions=struct,votes={})
        tok=next(iter(tokens));all_tokens.add(tok)
        val=max(strength*.85**(j-pos)for j in js)
        require(tok in native_votes and val<=native_votes[tok],'only already-observed native horizon evidence')
        out[tok]=max(out.get(tok,0.),val)
    if len(all_tokens)!=1:return dict(status='competing_episode_positions',positions=struct,votes={})
    return dict(status='qualified_position_role',positions=struct,votes=out)
