"""Actual P58/P64 source-only Bank vs actual P60 native fact-read component.
Two owner schemas remain separate. Only same exact enrolled occurrence witness joins.
"""
import argparse,json,os,sys
from pathlib import Path
from dataclasses import replace
import torch
from ziwago.app.tokenizer import _init_bpe_worker,_worker_bpe_state
# Explicit source paths are the exact sealed sibling experiments.
for key in ('P58_DIR','P64_DIR','P60_DIR'):
    sys.path.insert(0,os.environ[key])
import registration as reg
from pending import Registrar
from writer import Bank
from pilot_scope import Registry
from reader import ReadLease
from trace_bank import FactTraceBank
from relation_token import TokenFrame
from ziwago.organism.trainer_handoff import data_sha256
import component as p60
import relation_preflight as prep
from bridge import EvidenceJoin,verify_helpers

def source_register(core,w,receipt,pending=False):
    bank=Bank();bank.sdr_column_usage.fill_(1.0);bank.apical_min_resonance=.25
    s=reg.Session(bank,w.registry,reg.Tokenizer(*_worker_bpe_state()),core.vsa)
    p=s.packet(receipt)
    if pending:
        r=Registrar(s);stage=r.begin(bank,p);return s,bank,p,r,stage
    status,e=s.register(bank,(p,))
    assert status=='APPEND'and e.row==0
    return s,bank,p,e

def acquisitions(q):
    cue=q.writer.cues[q.event.source_id];row=q.selected.receipt.row
    return q.writer.fact_bank._facts.get((row,cue.fact),())

def frame(q,p,prop,prefix):
    return TokenFrame(p,data_sha256(p),tuple(prefix),len(prefix),prop,q.event.source_id,0)

def evaluate(s,bank,pkt,entry,q=None,fr=None,syntax=None,ctx=None,e=None):
    before=s.snapshot()
    result=EvidenceJoin(s,bank,pkt,entry,q,fr,syntax,ctx,e).check()
    assert s.snapshot()==before
    assert not result.execution_permitted and not result.recovery_permitted and not result.acquisition_permitted
    return result

def run(a,repo):
    verify_helpers()
    p60.verify_pins(repo)
    torch.set_num_threads(1);_init_bpe_worker(str(a/'vocab.json'),str(a/'merges.txt'))
    core,w,m=p60.owner(a,prep.TRAIN)
    rows=[];negative=[]
    try:
        # Four independently acquired actual *component* native trace events,
        # registered by exact original Native.register_episode_trace callback.
        assert w.fact_bank.counts()['events']==4
        for i,sid in enumerate(prep.HELD):
            q,p,prop=p60.query(core,w,sid)
            try:
                assert q.selected is not None
                prefix=tuple(m[sid]['response_ids']);assert len(prefix)==1
                ctx=q.fact_context(core,prop,p,prefix,len(prefix));assert ctx['trace_status']=='unique'
                fr=frame(q,p,prop,prefix)
                es=acquisitions(q);assert len(es)==1
                acquired=es[0]
                before=p60.snapshot(w)
                if i%2==0:
                    s,bank,pkt,entry=source_register(core,w,q.receipt)
                    mode='P58_immediate'
                else:
                    s,bank,pkt,registrar,stage=source_register(core,w,q.receipt,pending=True)
                    pending=evaluate(s,bank,pkt,stage,q,fr,p,ctx,acquired)
                    assert not pending.valid
                    negative.append(dict(kind='pending_source_stage_not_committed',source=sid,reason=pending.reason))
                    entry=registrar.commit(bank,stage,authorize=True);mode='P64_committed'
                # Source-only row cannot become fact receipt with same hash or row number.
                missing=evaluate(s,bank,pkt,entry)
                assert not missing.valid
                negative.append(dict(kind='committed_source_row_alone',source=sid,reason=missing.reason))
                no_acq=evaluate(s,bank,pkt,entry,q,fr,p,ctx,None)
                assert not no_acq.valid and 'ACQUISITION' in no_acq.reason
                negative.append(dict(kind='current_native_row_but_no_acquisition_object',source=sid,reason=no_acq.reason))
                # Direct cross-owner use of genuine source Bank read lease must refuse.
                with ReadLease(bank,s.scope,s.rows) as lease:
                    decision=lease.cleanup(bank,pkt.receipt.raw.decode(),pkt.receipt,s.anchor(pkt),bank._compute_cortical_sdr2048(list(pkt.selected_ids)))
                    assert decision.authority and not decision.execution_permitted and decision.receipt is not None
                    try:
                        with w.fact_bank.read_scope(w.ro,lease):pass
                    except (ValueError,RuntimeError) as err:
                        negative.append(dict(kind='direct_foreign_source_bank_lease_to_native_fact_reader',source=sid,reason=str(err)))
                    else:raise AssertionError('foreign source-only lease granted native fact scope')
                try:FactTraceBank(bank,w.index)
                except (ValueError,RuntimeError)as err:
                    negative.append(dict(kind='source_bank_not_native_trace_owner_type',source=sid,reason=str(err)))
                else:raise AssertionError('source Bank promoted to native trace owner')
                # Exact same source occurrence and independent issued acquired native event
                # only. Source Bank index or vector is NOT used to resolve native row.
                result=evaluate(s,bank,pkt,entry,q,fr,p,ctx,acquired)
                assert result.valid,result
                repeat_join=EvidenceJoin(s,bank,pkt,entry,q,fr,p,ctx,acquired)
                assert repeat_join.check().valid
                replay=repeat_join.check();assert not replay.valid and replay.reason=='DUPLICATE_WITNESS_CHECK'
                negative.append(dict(kind='same_witness_check_object_replay',source=sid,reason=replay.reason))
                rows.append(dict(source=sid,mode=mode,source_row=result.source_row,native_row=result.native_row,
                    source_witness=result.source_witness,actual_acquisition_event_id=result.acquisition_event_id,
                    acquisition_source_occurrence=acquired.cue.anchor.occurrence_id,query_occurrence=pkt.receipt.occurrence_id,
                    same_exact_query_occurrence=pkt.receipt is q.receipt,same_registry=s.registry is w.registry,
                    separate_owner=bank is not w.ro,separate_scope=s.scope is not w.scope,source_anchor_equals_native_selected=torch.equal(s.anchor(pkt),q.selected.vector),
                    execution_permitted=result.execution_permitted,recovery_permitted=result.recovery_permitted,acquisition_permitted=result.acquisition_permitted))
                for kind,kwargs in [
                    ('copied_source_packet',dict(packet=replace(pkt))),
                    ('copied_source_entry',dict(entry=replace(entry))),
                    ('copied_actual_native_acquisition',dict(acquired=replace(acquired))),
                    ('foreign_actual_acquisition_same_native_row_other_fact',dict(acquired=next(e for e in w.fact_bank._events.values()if e.row==acquired.row and e.cue.fact!=acquired.cue.fact))),
                    ('copied_equal_native_selected_tensor',dict(fr=TokenFrame(p.clone(),data_sha256(p),prefix,len(prefix),prop,sid,0))),
                    ('wrong_committed_prefix',dict(fr=frame(q,p,prop,(0,) if prefix!=(0,)else(1,)))),
                    ('exhausted_learned_prefix',dict(fr=frame(q,p,prop,prefix+(50256,)))),
                ]:
                    v=dict(packet=pkt,entry=entry,fr=fr,acquired=acquired);v.update(kwargs)
                    bad=evaluate(s,bank,v['packet'],v['entry'],q,v['fr'],p,ctx,v['acquired'])
                    assert not bad.valid,(kind,bad)
                    negative.append(dict(kind=kind,source=sid,reason=bad.reason))
                # Distinct Registry with byte-identical receipt and same witness hash;
                # no scope/owner identity may be minted from that hash.
                other_registry=Registry();other_receipt=replace(q.receipt);other_registry.add(other_receipt)
                other_bank=Bank();other_bank.sdr_column_usage.fill_(1.0);other_bank.apical_min_resonance=.25
                other_session=reg.Session(other_bank,other_registry,reg.Tokenizer(*_worker_bpe_state()),core.vsa)
                other_packet=other_session.packet(other_receipt);_,other_entry=other_session.register(other_bank,(other_packet,))
                assert other_packet.witness==pkt.witness and other_receipt is not q.receipt
                bad=evaluate(other_session,other_bank,other_packet,other_entry,q,fr,p,ctx,acquired)
                assert not bad.valid and bad.reason=='EXACT_SHARED_OCCURRENCE_REGISTRY'
                negative.append(dict(kind='same_source_witness_hash_foreign_registry',source=sid,reason=bad.reason,identical_hash=True))
                other_session.scope.close()
                # Same actual Registry but different independently enrolled literal
                # query occurrence, even if related fact/row exists.
                other_sid=next(z for z in prep.HELD if z!=sid)
                osess,obank,opkt,oentry=source_register(core,w,w.receipts[other_sid][0])
                bad=evaluate(osess,obank,opkt,oentry,q,fr,p,ctx,acquired)
                assert not bad.valid and bad.reason=='EXACT_SHARED_OCCURRENCE_REGISTRY'
                negative.append(dict(kind='current_wrong_literal_occurrence_same_registry',source=sid,reason=bad.reason))
                osess.scope.close()
                assert p60.snapshot(w)==before,'native facts/bank/permits mutated by witness join'
                s.scope.close()
                bad=evaluate(s,bank,pkt,entry,q,fr,p,ctx,acquired)
                assert not bad.valid;negative.append(dict(kind='closed_source_bank_scope',source=sid,reason=bad.reason))
            finally:q.end_query()
        # Real stale/obsolete query lease; preserve same source occurrence packet.
        for mode,sid in [('native_lease_closed',prep.HELD[0]),('obsolete_native_query',prep.HELD[1]),('revoked_independent_fact_source',prep.HELD[2]),('revoked_current_source',prep.HELD[3])]:
            q,p,prop=p60.query(core,w,sid)
            try:
                prefix=tuple(m[sid]['response_ids']);ctx=q.fact_context(core,prop,p,prefix,1)
                fr=frame(q,p,prop,prefix);es=acquisitions(q);assert len(es)==1
                s,bank,pkt,entry=source_register(core,w,q.receipt)
                if mode=='native_lease_closed':q.lease.close()
                elif mode=='obsolete_native_query':q.end_query()
                elif mode=='revoked_current_source':w.registry.revoke(pkt.receipt.occurrence_id)
                else:
                    ev=w.events[sid]
                    found=[o for o in w.fact_registry._obs.values() if o.giver.identity==ev.cue.literal and o.context.identity==ev.context.literal]
                    assert found
                    for o in found:w.fact_registry.sources.revoke(o.giver.occurrence_id)
                r=evaluate(s,bank,pkt,entry,q,fr,p,ctx,es[0])
                assert not r.valid;negative.append(dict(kind=mode,source=sid,reason=r.reason));s.scope.close()
            finally:q.end_query()
    finally:w.close()
    # Genuine current acquisition event still exists, but an explicitly supplied
    # negative fixture annotation makes the native edge CONFLICT; source Bank
    # registration and independent fact qualifier alone cannot override it.
    core,w,m=p60.owner(a,prep.TRAIN)
    try:
        sid=prep.HELD[0];q,p,prop=p60.query(core,w,sid)
        try:
            prefix=tuple(m[sid]['response_ids']);ctx=q.fact_context(core,prop,p,prefix,1)
            fr=frame(q,p,prop,prefix);es=acquisitions(q);assert len(es)==1
            acquired=es[0];s,bank,pkt,entry=source_register(core,w,q.receipt)
            cue=w.cues[sid]
            assert w.index.observe(w.ro,cue,q.lease,q.selected,'p83-explicit-negative-fixture','negative')
            edge=w.index.read(w.ro,cue,q.lease,q.selected);assert edge.status=='CONFLICT'
            r=evaluate(s,bank,pkt,entry,q,fr,p,ctx,acquired)
            assert not r.valid and r.reason=='NATIVE_EDGE_CONFLICT',r
            negative.append(dict(kind='conflicting_current_edge_despite_existing_acquisition',source=sid,reason=r.reason,actual_edge=edge.status,explicit_negative_fixture=True))
            s.scope.close()
        finally:q.end_query()
    finally:w.close()
    # Withheld context has known native row and independent qualified fact but
    # no actual observed edge or acquisition. Source registration cannot fill it.
    core,w,m=p60.owner(a,prep.TRAIN[:-1])
    try:
        sid=prep.HELD[-1];q,p,prop=p60.query(core,w,sid)
        try:
            assert q.selected is not None
            v,permit=w.qualify_fact(sid);assert v=='QUALIFIED' and permit is not None;w.fact_registry.release(permit)
            edge=w.index.read(w.ro,w.cues[sid],q.lease,q.selected);assert edge.status=='UNKNOWN'
            assert not acquisitions(q)
            prefix=tuple(m[sid]['response_ids']);fr=frame(q,p,prop,prefix)
            s,bank,pkt,entry=source_register(core,w,q.receipt)
            bad=evaluate(s,bank,pkt,entry,q,fr,p,{'trace_status':'unique','pole_idx':q.selected.receipt.row},None)
            assert not bad.valid
            negative.append(dict(kind='known_native_row_qualified_fact_unknown_edge_no_acquisition',source=sid,reason=bad.reason,actual_edge=edge.status))
            wrong=next(iter(w.fact_bank._events.values()))
            bad=evaluate(s,bank,pkt,entry,q,fr,p,{'trace_status':'unique','pole_idx':q.selected.receipt.row},wrong)
            assert not bad.valid
            negative.append(dict(kind='unknown_edge_cannot_borrow_other_native_acquisition',source=sid,reason=bad.reason,actual_edge=edge.status))
            s.scope.close()
        finally:q.end_query()
    finally:w.close()
    return dict(scope='actual isolated source Bank registration + independent native Readout/source/lease/fact/edge/trace component, read-only witness join; no Flat acquisition or transferred row authority',positive=rows,refusals=negative,release=False)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(a.assets,a.repo),sort_keys=True,indent=2,allow_nan=False)+'\n')
