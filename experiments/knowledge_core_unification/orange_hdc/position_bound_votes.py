"""Exact native temporal-role projection of already observed episodic evidence."""
import math
from native_flat_scope import require
from ziwago.memory.hippocampus import _language_token_identity,valid_language_replay_payload

def projection(votes,diag,prefix,payloads):
    """No target outside the current historical native payload; prove full baseline first."""
    require(type(votes)is dict and type(diag)is dict and type(payloads)is dict,'observed native vote receipt')
    pos=len(tuple(_language_token_identity(t)for t in prefix));full={};projected={};owners={};winners={};posowners={}
    for c in diag.get('episode_comparisons',()):
        if c.get('status')!='positive':continue
        eid=c['dht_episode_id'];s=c['strength']
        require(type(eid)is int and eid in payloads and isinstance(s,(int,float))and not isinstance(s,bool)and math.isfinite(s)and 0<s<=1,'positive native source strength')
        payload=payloads[eid];require(valid_language_replay_payload(payload) and payload.get('dht_episode_id')==eid,'actual canonical native language payload')
        tokens=tuple(_language_token_identity(t)for t in payload['target_ids']);require(pos<len(tokens),'actual continuation position')
        require(c['prefix_mismatch_count']==sum(a!=b for a,b in zip(tokens[:pos],prefix)),'native observed prefix mismatch receipt')
        for offset,tok in enumerate(tokens[pos:pos+16]):
            v=s*(.85**offset);prior=full.get(tok,0.)
            full[tok]=max(prior,v);owners.setdefault(tok,set()).add(eid)
            if v>prior:winners[tok]={eid}
            elif v==prior:winners.setdefault(tok,set()).add(eid)
            if offset==0:
                projected[tok]=max(projected.get(tok,0.),v);posowners.setdefault(tok,set()).add(eid)
    def canon(x):return {t:sorted(z)for t,z in x.items()}
    require(full==votes and canon(owners)==diag.get('vote_owner_episode_ids') and canon(winners)==diag.get('vote_winning_episode_ids'),'exact original native horizon and ancestry proof')
    require(all(t in votes and 0<v<=votes[t]for t,v in projected.items()),'projection only narrows observed native evidence')
    return projected,canon(posowners)
