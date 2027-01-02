"""Research adapter: current position of already-positive native continuation evidence.
No source/target lookup, forced logits, or EOS special case. Native recalled owner and
positive comparison receipt only. Invalid/stale/prefix recovery evidence contributes zero.
"""
import math
from collections import defaultdict
from literal_ledger import snapshot

def head_votes(h,prefix,votes,diagnostics):
    if any(type(x) is not int or x<0 for x in prefix):return {},{}
    try:resident,_=snapshot(h)
    except (TypeError,ValueError,KeyError,IndexError):return {},{}
    by_owner=diagnostics.get('vote_owner_episode_ids',{})
    valid=[];seen=set()
    for r in diagnostics.get('episode_comparisons',()):
        eid=r.get('dht_episode_id')
        if type(eid) is not int or eid in seen or r.get('status')!='positive' or not r.get('prefix_match') or eid not in resident:continue
        i,ep=resident[eid];seen.add(eid)
        if i!=r.get('episode_idx'):continue
        targets=ep[5].get('target_ids',())
        if len(targets)<=len(prefix) or tuple(targets[:len(prefix)])!=tuple(prefix):continue
        token=targets[len(prefix)]
        if type(token) is not int or token not in votes or eid not in by_owner.get(token,()):continue
        strength=r.get('strength',0.)
        if not isinstance(strength,(float,int)) or not math.isfinite(strength) or strength<=0 or strength>votes[token]+1e-8:continue
        valid.append((eid,i,ep,token,float(strength)))
    ok=h.check_language_owner_addresses([(i,ep,eid) for eid,i,ep,_,_ in valid])
    result={};owners=defaultdict(list)
    for eid,i,_,token,strength in valid:
        if not ok.get(i,False):continue
        result[token]=max(result.get(token,0.),strength);owners[token].append(eid)
    return result,{t:sorted(set(v)) for t,v in owners.items()}
