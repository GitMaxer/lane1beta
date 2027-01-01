"""Read-only post-behavior requalification, explicitly not retention permission."""
import hashlib
from native_flat_scope import require,pin,t_sha
from ziwago.organism.trainer_handoff import data_sha256
import panel as rp

def candidate(core,bridge,w):
    if w.get('status')!='witnessed_historical_write':return dict(status='no_historical_witness',retention_permission=False)
    s=w['source'];eid=w['episode_id'];sid=s['source_id'];q=bridge.declared[sid];cue,ctx=bridge.query[sid]
    ep=core.life.hippo.episodic;d=ep.vsa_dht
    def reject(why):return dict(source=sid,episode_id=eid,status=why,retention_permission=False)
    if core is not bridge.core or bridge.active is not None:return reject('foreign_or_active_owner')
    if not(bridge.query_registry.current(cue)and bridge.query_registry.current(ctx)and cue.revision==s['revision'] and hashlib.sha256(q.raw).hexdigest()==s['raw_sha']and list(core.encode_text(q.prompt))==s['source_bpe']):return reject('stale_source')
    status,f=bridge.fact_registry.qualify(bridge.query_registry,cue,ctx,q.operation)
    if f is None:return reject('fact_'+status)
    try:
        if not bridge.fact_registry.current(f,bridge.query_registry,cue,ctx,q.operation)or f.evidence_digest!=s['fact_evidence']or f.fact_epoch!=s['fact_epoch']:return reject('stale_fact')
        rows=[(i,r,eid)for i,r in enumerate(ep.episodes)if len(r)>5 and isinstance(r[5],dict)and r[5].get('dht_episode_id')==eid]
        if len(rows)!=1 or eid not in d.episodes_vsa or eid not in d.episode_slot_codes:return reject('missing_actual_resident')
        i,row,_=rows[0];payload=row[5]
        if ep.check_language_owner_addresses(rows)!={i:True}:return reject('owner_address_changed')
        hashes=dict(payload_sha=data_sha256(payload),physical_row_sha=data_sha256(row[:5]),context_sha=data_sha256(payload.get('query_context')),
                    language_receipt_sha=data_sha256(payload.get('learning_receipt')),original_slots_sha=data_sha256(d.episode_slot_codes[eid]),bound_slots_sha=data_sha256(d.episodes_vsa[eid]))
        if any(hashes[k]!=w[k]for k in hashes)or t_sha(payload['query'].detach().float().flatten())!=s['selected_sha']:return reject('historical_payload_changed')
        return dict(source=sid,episode_id=eid,status='current_candidate',fact_evidence=f.evidence_digest,fact_epoch=f.fact_epoch,query_epoch=bridge.query_registry.epoch,retention_permission=False)
    finally:bridge.fact_registry.release(f)

def audit(core,bridge,lessons):
    before=pin(core);w=[z for l in lessons for z in l['actual_source_write_witnesses']if z.get('status')=='witnessed_historical_write']
    require(w and len({z['episode_id']for z in w})==len(w),'historical actual source roster')
    phase_probe=None
    try:
        from native_dht_phase_admission import run as phase_run
        phase_probe=phase_run(core,bridge,lessons)
    except (ValueError,RuntimeError,TypeError,KeyError,AttributeError,OSError)as e:
        phase_probe=dict(status='refused_or_failed',reason=str(e))
    baseline=[candidate(core,bridge,z)for z in w]
    address_geometry=None
    try:
        from source_bound_sbc import audit as address_audit
        d=core.life.hippo.episodic.vsa_dht;rows=[]
        for original,current in zip(w,baseline):
            if current['status']!='current_candidate':continue
            eid=original['episode_id'];q=bridge.declared[original['source_id']]
            codes=tuple(tuple(c)for c in d.episode_slot_codes[eid])
            require(data_sha256(d.episode_slot_codes[eid])==original['original_slots_sha']and data_sha256(d.episodes_vsa[eid])==original['bound_slots_sha'],'exact current historical native code SHA')
            rows.append(dict(episode_id=eid,source=q.source_id,key=q.key+(q.context.literal,q.operation),codes=codes,salience=d.episodes_vsa[eid][1]))
        address_geometry=dict(status='complete',rows=rows,geometry=(d.n_shards,d.n_blocks,d.block_len),results=address_audit(rows,d.n_blocks,d.block_len),no_retention_authority=True)
    except (ValueError,RuntimeError,TypeError,KeyError,AttributeError)as e:
        address_geometry=dict(status='refused_or_failed',reason=str(e),no_retention_authority=True)
    first=w[0]['source_id'];cue,ctx=bridge.query[first];bridge.query_registry.revoke(cue.occurrence_id)
    source_revoked=[candidate(core,bridge,z)for z in w]
    # Choose the last historical source slot, not the first revoked query.
    last=w[-1]['source_id'];q=bridge.declared[last];facts=rp.observed_facts()
    matching=[x for x in facts if x.context.literal==q.context.literal and getattr(x,q.cue.role).literal==q.cue.literal]
    require(len(matching)>=2,'independent fact source roster');f=matching[0]
    # Revocation of the actual independently declared fact occurrence invalidates that witness.
    occurrence_id=f'{f.source_id}:giver:{f.giver.start}';bridge.fact_sources.revoke(occurrence_id)
    fact_revoked=[candidate(core,bridge,z)for z in w]
    require(pin(core)==before,'post-behavior registry-only lifecycle audit altered physical owner')
    require(next(z for z in source_revoked if z['source']==first)['status']=='stale_source','revoked actual source must refuse')
    require(next(z for z in fact_revoked if z['source']==last)['status'] in ('fact_INSUFFICIENT','fact_UNKNOWN','stale_fact'),'revoked independent factual evidence must refuse')
    return dict(status='complete',baseline=baseline,source_revoked=source_revoked,fact_revoked=fact_revoked,query_revoked=first,fact_revoked_source=f.source_id,fact_target=last,owner_exact=True,retention_permission=False,phase_probe=phase_probe,address_geometry=address_geometry)
