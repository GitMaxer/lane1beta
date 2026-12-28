"""V.19 current-version admission at the real native SWR language writer.

Does not resample or replace the native SWR window, create episodes, or
force sleep in production. Selection attempts are charged even if the
language writer abstains; native provenance-only CA3 transition policy is
retained. A sleep-window count is not a physical organism tick count.
"""
from __future__ import annotations
import math
from types import SimpleNamespace
import torch
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism_core import ZiwagoOrganism
from ziwago.memory.dual_hippocampus import DualHippocampus
from .memory import VersionLedger
from .native_revision import NativeRevisionJournal
from .versioned_routes import capture_native_version_binding


class VersionedReplayGate:
    def __init__(self,owner,journal,writer,*,valid_at,known_at,policy='current',allow_ids=()):
        if (type(owner) is not DualHippocampus or type(journal) is not NativeRevisionJournal or not callable(writer)
                or type(valid_at) is not int or type(known_at) is not int or policy not in ('current','all','matched','current_seeded','matched_seeded')
                or type(allow_ids) not in (tuple,list) or any(type(i) is not int for i in allow_ids)
                or len(set(allow_ids))!=len(allow_ids) or (policy not in ('matched','matched_seeded') and allow_ids)):
            raise ValueError('invalid native replay gate configuration')
        journal.validate_owner(owner)
        self.owner=owner;self.journal=journal;self.writer=writer;self.policy=policy;self.allow=set(allow_ids);self.seen=set();self.rows=[]
        self.rows_by_id={b.native_episode_id:(r,b) for r,b in zip(journal.versions,journal.bindings,strict=True)}
        ledger=VersionLedger()
        for r in journal.versions:ledger.append(r)
        self.resolutions={r.semantic_key:ledger.lookup(r.semantic_key,valid_at=valid_at,known_at=known_at) for r in journal.versions}

    def __call__(self,payload,error):
        if not isinstance(payload,dict) or not math.isfinite(float(error)):
            raise ValueError('invalid native SWR callback payload')
        eid=payload.get('dht_episode_id');h=self.owner.episodic
        # Real SWR callback carries the resident payload object, not just an
        # externally asserted ID or matching answer. Refuse aliases/copies.
        if (type(eid) is not int or eid in self.seen or eid not in self.rows_by_id
                or sum(len(ep)>5 and ep[5] is payload for ep in h.episodes)!=1):
            raise ValueError('unbound or repeated native SWR callback')
        row,binding=self.rows_by_id[eid]
        if capture_native_version_binding(h,row)!=binding:
            raise ValueError('stale native SWR owner binding')
        res=self.resolutions[row.semantic_key];reason=res['status']
        current=reason=='current' and res['version_ids']==(row.version_id,)
        if reason=='current' and not current:reason='superseded_or_out_of_scope'
        allowed=current if self.policy in ('current','current_seeded') else self.policy=='all' or eid in self.allow
        self.seen.add(eid)
        if allowed:self.writer(payload,error)
        self.rows.append(dict(native_episode_id=eid,version_id=row.version_id,current=current,scope_status=reason,
                              writer_called=allowed,td_weight=float(error)))


@torch.no_grad()
def run_native_sleep_window(core,journal,*,valid_at,known_at,policy='current',allow_ids=(),adenosine=.9,ach=.2):
    """One direct controlled native sleep window, actual production writer.

    No physical chemistry clock/REM transition is fabricated. A bounded
    CPU research receiver only; whole core rollback if any callback or
    binding fails. No default-path patch or external writer.
    """
    hippo=core.life.hippo;ro=core.dendritic_plateau_readout
    if (type(hippo) is not DualHippocampus or hippo.episodic.w_ca3.device.type!='cpu'
            or hippo.episodic.cfg.n_ca3>256 or len(hippo.episodic.episodes)>128
            or len(ro.col_to_tok)>64 or core._evaluation_depth or not core.learning_enabled):
        raise ValueError('bounded isolated native replay receiver required')
    before=core.export_runtime_state();before_sha=data_sha256(before)
    protected=data_sha256([ro.w_dend_out,ro.w_core_dend_out,core.spiking_language_loop.w_projector])
    stats=dict(episodes_seen=0,episodes_written=0,apical_replay_updates=0,apical_replay_rows=0,apical_replay_skipped=0,locators=[],locator_status_counts={})
    writer=ZiwagoOrganism._swr_language_replay_writer(SimpleNamespace(core_organism=core),stats)
    gate=VersionedReplayGate(hippo,journal,writer,valid_at=valid_at,known_at=known_at,policy=policy,allow_ids=allow_ids)
    transitions={};clock=core.chemistry.tick;seed_receipt={'mode':'native_priority'}
    # Opt-in research intervention on the native seed PRIORITY only. Keep the
    # actual native contiguous SWR window, clock gate, RNG and writes.
    h=hippo.episodic;name='_prepare_swr_replay';native=getattr(h,name);had=name in vars(h);prior=vars(h).get(name)
    if policy in ('current_seeded','matched_seeded'):
        def prepare(learn):
            populations,errs,epochs,interleaved,probs,k=native(learn)
            current_ids={eid for eid,(r,b) in gate.rows_by_id.items()
                         if gate.resolutions[r.semantic_key]['status']=='current' and gate.resolutions[r.semantic_key]['version_ids']==(r.version_id,)}
            mask=torch.tensor([ep[5].get('dht_episode_id') in current_ids for ep in h.episodes],dtype=torch.bool)
            if not bool(mask.any()):
                seed_receipt.update(mode='no_current_resident_native_attempt',eligible_seeds=0)
                return populations,errs,epochs,interleaved,probs,k
            adjusted=probs*mask;total=adjusted.sum()
            if not torch.isfinite(total) or float(total)<=0:raise RuntimeError('invalid current-version SWR seed mass')
            seed_receipt.update(mode='current_version_seed',eligible_seeds=int(mask.sum()),prior_mass=float(total))
            return populations,errs,epochs,interleaved,adjusted/total,k
        setattr(h,name,prepare)
    try:
        report=hippo.sleep_cycle(adenosine=adenosine,ach=ach,rem=False,language_replay_write=gate,
                                 transition_policy='provenance_only',transition_report=transitions)
        journal.validate_owner(hippo)
        ids=[hippo.episodic.episodes[i][5]['dht_episode_id'] for i in report['replayed']]
        if (ids!=[r['native_episode_id'] for r in gate.rows] or stats['episodes_seen']!=sum(r['writer_called'] for r in gate.rows)
                or (policy in ('matched','matched_seeded') and gate.allow!=set(r['native_episode_id'] for r in gate.rows if r['writer_called']))
                or data_sha256([ro.w_dend_out,ro.w_core_dend_out,core.spiking_language_loop.w_projector])!=protected
                or core.chemistry.tick!=clock):raise RuntimeError('native sleep receipt, protected weights or physical clock mismatch')
    except BaseException:
        core.load_runtime_state(before,remove_missing_attributes=True)
        if data_sha256(core.export_runtime_state())!=before_sha:raise RuntimeError('native sleep rollback failed')
        raise
    finally:
        if policy in ('current_seeded','matched_seeded'):
            if had:setattr(h,name,prior)
            elif name in vars(h):delattr(h,name)
    return dict(policy=policy,selected_ids=ids,attempted=len(ids),writer_calls=stats['episodes_seen'],rows=gate.rows,
                stats=stats,transitions=transitions,seed_receipt=seed_receipt,gate_open=report['swr_gate_open'],skip_reason=report['swr_skipped_reason'],
                physical_organism_ticks=0,protected_weights_unchanged=True,release_permitted=False)
