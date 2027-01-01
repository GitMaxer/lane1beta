"""Actual current native source-row proof during a research read scope."""
import hashlib
from native_flat_scope import require,t_sha
from ziwago.organism.trainer_handoff import data_sha256
def exact_current_payloads(adapter,positive,proof):
    a=adapter;core=a.core;bridge=a.bridge;ep=core.life.hippo.episodic
    q=bridge.declared[proof['source_id']];key=q.key+(q.context.literal,q.operation)
    out={};witness={w['episode_id']:w for w in adapter.witnesses}
    for i in positive:
        require(i in witness and i in a.roster and a.roster[i]['key']==key,'all positive recall belongs to actual same semantic slot')
        w=witness[i];s=w['source'];sid=s['source_id'];src=bridge.declared[sid];cue,ctx=bridge.query[sid]
        require(bridge.query_registry.current(cue) and bridge.query_registry.current(ctx) and cue.revision==s['revision'] and hashlib.sha256(src.raw).hexdigest()==s['raw_sha'] and list(core.encode_text(src.prompt))==s['source_bpe'],'historical source remains current')
        status,f=bridge.fact_registry.qualify(bridge.query_registry,cue,ctx,src.operation)
        require(status=='QUALIFIED' and f is not None,'current independent row fact')
        try:
            require(bridge.fact_registry.current(f,bridge.query_registry,cue,ctx,src.operation) and f.evidence_digest==s['fact_evidence']==proof['fact_evidence'] and f.fact_epoch==s['fact_epoch']==proof['fact_epoch'],'exact current fact and source identity')
        finally:bridge.fact_registry.release(f)
        rows=[(j,r,i)for j,r in enumerate(ep.episodes)if len(r)>5 and isinstance(r[5],dict)and r[5].get('dht_episode_id')==i]
        require(len(rows)==1 and ep.check_language_owner_addresses(rows)=={rows[0][0]:True},'actual unique physical owner row')
        _,r,_=rows[0];payload=r[5]
        require(data_sha256(payload)==w['payload_sha'] and data_sha256(r[:5])==w['physical_row_sha'] and t_sha(payload['query'].detach().float().flatten())==s['selected_sha'],'exact historical physical payload')
        out[i]=payload
    a.verify_rows(ep.vsa_dht);require(a.current()==proof,'exact active query at positional evidence boundary')
    return out
