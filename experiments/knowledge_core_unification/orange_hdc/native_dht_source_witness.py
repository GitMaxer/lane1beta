"""Passive source-write evidence from actual native hippocampal owner; no retention authority."""
import hashlib
from contextlib import contextmanager
from unittest.mock import patch
from proposal import SourceScope
from ziwago.memory.hippocampus import Hippocampus
from ziwago.organism.trainer_handoff import data_sha256
from native_flat_scope import require,t_sha

def source_proof(core,bridge,binding):
    if binding is None:return None
    src,p,selected,call=binding
    try:
        if bridge.core is not core or bridge.active is not call or call.proposal is not p or call.selected is not selected:return None
        if src.declaration.source_id!=call.source_id or p.qualification!='source_only' or not src.validate_current(core,p)or src.resolve_selected(core,selected)is not p:return None
        q=bridge.declared[call.source_id];cue,ctx=bridge.query[call.source_id]
        status,f=bridge.fact_registry.qualify(bridge.query_registry,cue,ctx,q.operation)
        if status!='QUALIFIED'or f is None:return None
        try:
            if not bridge.fact_registry.current(f,bridge.query_registry,cue,ctx,q.operation):return None
            return dict(source_id=q.source_id,revision=cue.revision,raw_sha=hashlib.sha256(q.raw).hexdigest(),
                        source_bpe=list(core.encode_text(q.prompt)),selected_sha=t_sha(selected.detach().float().flatten()),
                        fact_evidence=f.evidence_digest,fact_epoch=f.fact_epoch)
        finally:bridge.fact_registry.release(f)
    except (ValueError,RuntimeError,LookupError,AttributeError):return None

def stored_witness(ep,before_next,proof):
    """Read only one actual fresh native committed address and payload."""
    d=ep.vsa_dht
    require(type(before_next)is int and d.next_ep_id==before_next+1 and before_next in d.episodes_vsa,
            'exact actual single allocator transition')
    linked=[(i,r,before_next)for i,r in enumerate(ep.episodes)if len(r)>5 and isinstance(r[5],dict)and r[5].get('dht_episode_id')==before_next]
    require(len(linked)==1,'one actual current stored language payload')
    i,row,eid=linked[0];payload=row[5]
    require(ep.check_language_owner_addresses(linked)=={i:True},'actual native linked address verified')
    require(proof is not None,'current observed source and independently qualified fact absent')
    key=list(map(int,payload['key'].split(':')))
    require(key.count(-1)==1,'actual native source/response key delimiter')
    split=key.index(-1)
    require(key[:split]==proof['source_bpe'] and key[split+1:]==payload['target_ids'],'exact observed source BPE and actual native stored target receipt')
    require(t_sha(payload['query'].detach().float().flatten())==proof['selected_sha'],'actual native stored query is observed selected source')
    receipt=payload.get('learning_receipt')
    require(isinstance(receipt,dict)and receipt.get('target_position')==len(payload['target_ids'])-1
            and receipt.get('target_token_id')==payload['target_ids'][-1]
            and receipt.get('prefix_ids')==payload['target_ids'][:-1],'exact actual terminal teacher credit receipt')
    return dict(status='witnessed_historical_write',episode_id=eid,source=proof,
                payload_sha=data_sha256(payload),physical_row_sha=data_sha256(row[:5]),
                context_sha=data_sha256(payload.get('query_context')),
                language_receipt_sha=data_sha256(receipt),original_slots_sha=data_sha256(d.episode_slot_codes[eid]),
                bound_slots_sha=data_sha256(d.episodes_vsa[eid]),owner_address_verified=True,
                retention_permission=False)

class DHTSourceWitness:
    def __init__(self,core,bridge):
        require(core is bridge.core,'exact source/physical owner')
        self.core=core;self.bridge=bridge;self.rows=[]
    @contextmanager
    def scope(self):
        core=self.core;bridge=self.bridge;ep=core.life.hippo.episodic
        old_bind=SourceScope.bind_selected;old_store=Hippocampus.store_episode;binding=None
        def bind(src,owner,p,selected):
            nonlocal binding
            result=old_bind(src,owner,p,selected)
            if owner is core:binding=(src,p,selected,bridge.active)
            return result
        def store(owner,*args,**kwargs):
            if owner is not ep:return old_store(owner,*args,**kwargs)
            call=bridge.active;before=owner.vsa_dht.next_ep_id
            proof=source_proof(core,bridge,binding)
            # Original store executed unchanged. Do not infer native state from
            # source parser or interfere with a refused/failed store.
            accepted=old_store(owner,*args,**kwargs)
            record=dict(source_id=None if call is None else call.source_id,before_next=before,
                        after_next=owner.vsa_dht.next_ep_id,accepted=bool(accepted),
                        tick=core.chemistry.tick)
            if accepted:
                post=source_proof(core,bridge,binding)
                try:
                    require(proof is not None and proof==post,'current source/fact changed across native write')
                    record.update(stored_witness(owner,before,proof))
                except (ValueError,RuntimeError,TypeError,KeyError,AttributeError)as e:
                    record.update(status='unqualified_historical',reason=str(e),retention_permission=False)
            else:record.update(status='native_refused',retention_permission=False)
            self.rows.append(record)
            return accepted
        with patch.object(SourceScope,'bind_selected',bind),patch.object(Hippocampus,'store_episode',store):
            yield self
