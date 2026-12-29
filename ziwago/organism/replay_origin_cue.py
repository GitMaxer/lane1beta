"""Wave76: origin-qualified live transmission and local episode competition.

The frozen research certificate labels actual native writes; it is NOT a
durable memory lookup, attribution of net FF mass, or an answer selector.
"""
import math
import hashlib

ORIGIN_MODES=("cue_origin_pool","cue_origin_compete","cue_origin_matched")
MAX_ORIGIN_MV=1.


def contrast(top,runner):
    if not (math.isfinite(top) and math.isfinite(runner) and top>=runner>=0):
        raise ValueError("Invalid episode evidence")
    return (top-runner)/top if top>0 else 0.


class EpisodeOriginPlan:
    def __init__(self,clearance,journal):
        import torch
        from ..scco.compartment_journal import CompartmentReplayJournal
        from .replay_excitability import _require
        from .trainer_handoff import data_sha256
        _require(isinstance(journal,CompartmentReplayJournal) and journal.track_presentations
                 and not journal.active and journal is clearance._source_journal and journal.core is clearance.core
                 and int(journal.core.chemistry.tick)==clearance.start_tick,
                 "Wave76 requires the same closed replay journal")
        _require(journal.presentation_cells==sum(r["post_contacts"] for r in journal.writes if r["cohort"]=="fresh")
                 and journal.presentation_ids=={pid for _,pid,_,_ in journal.presentation_writes},
                 "Wave76 incomplete capture occurrence ledger")
        self.clearance=clearance
        self.transport_valid=None
        self.entries={}
        rows=[]
        for sid,(cid,syn,mask,*_) in clearance.columns.items():
            slow,_,first,_=clearance.endpoints[sid]
            total=slow.double()-first.double()
            ids=sorted({pid for c,pid,_,_ in journal.presentation_writes if c==cid})
            keys={pid:i for i,pid in enumerate(ids)}
            flat=mask.flatten().nonzero().flatten()
            _require(ids and len(ids)*flat.numel()<=journal.max_cells,"Wave76 episode matrix bound")
            parts=torch.zeros((len(ids),flat.numel()),dtype=torch.float64,device=flat.device)
            for c,pid,index,delta in journal.presentation_writes:
                if c!=cid:continue
                loc=torch.searchsorted(flat,index)
                safe=loc.clamp(max=flat.numel()-1)
                on=(loc<flat.numel())&(flat[safe]==index)
                parts[keys[pid]].index_add_(0,loc[on],delta[on])
            fresh=journal.fast[cid]["by_origin"]["fresh_post"]["slow"][mask]
            _require(bool(torch.equal(parts.sum(0),fresh)),"Wave76 incomplete actual presentation attribution")
            # Opposing episode contributions cannot be resolved by signed
            # closed-origin mass alone. Do not assign those contacts.
            valid=((parts==0)|(parts*total.unsqueeze(0)>0)).all(0)
            fractions=torch.where(valid.unsqueeze(0),parts.abs()/total.abs().unsqueeze(0),0.)
            _require(bool(torch.isfinite(fractions).all() and (fractions>=0).all()
                          and (fractions.sum(0)<=1.+1e-12).all()),"Wave76 invalid origin fractions")
            self.entries[sid]=(syn,mask.nonzero(as_tuple=True),slow.clone(),first.clone(),fractions)
            rows.append({"column_id":cid,"contacts":int(flat.numel()),"qualified_contacts":int(valid.sum()),
                "opposing_episode_contacts":int((~valid).sum()),"episodes":len(ids),
                "episode_sha256":[hashlib.sha256(pid.encode("utf-8")).hexdigest() for pid in ids],
                "episode_qualified_slow_l1":[float(v.abs().sum()) for v in parts[:,valid]],
                "shared_qualified_contacts":int(((parts[:,valid]!=0).sum(0)>1).sum()),
                "mixed_qualified_contacts":int((valid & (fresh.abs()<total.abs())).sum()),
                "fractions_sha256":data_sha256(fractions),
                "fresh_slow_l1":float(fresh.abs().sum()),"qualified_fresh_slow_l1":float(fresh[valid].abs().sum())})
        self.receipt={"columns":rows,"qualified_contacts":sum(r["qualified_contacts"] for r in rows),
            "tracked_write_occurrences":journal.presentation_cells,"unique_presentations":len(journal.presentation_ids),
            "max_shift_mv":MAX_ORIGIN_MV,"semantics":"exact_live_slow_endpoint_qualified_presentation_fraction_not_net_ff_origin"}

    def signal(self,syn,term,raw):
        """Actual positive native terms, apportioned by certified slow writes.

        Current slow must equal the recorded intact value; at exact reversal
        or any unrecognized state the local certificate provides no evidence.
        """
        import torch
        from .replay_excitability import _require
        e=self.entries.get(id(syn))
        if e is None:
            return raw.new_zeros((raw.shape[0],0,raw.shape[1]),dtype=torch.float64),{
                "retained_contacts":0,"reversed_contacts":0,"unrecognized_contacts":0,"origin_positive_term_l1":0.}
        owner,(ri,ci),after,first,parts=e
        _require(owner is syn and term.shape==(raw.shape[0],ri.numel())
                 and raw.shape[0]*parts.shape[0]*(ri.numel()+raw.shape[1])<=1048576,
                 "Wave76 origin evidence bound or owner mismatch")
        current=syn.w_slow[ri,ci]
        retained=current==after
        reversed_=current==first
        if self.transport_valid is not None:
            va,vb=self.transport_valid[id(syn)]
            retained &= va
            reversed_ &= vb
        weighted=term[:,None,:]*parts[None,:,:]*retained[None,None,:]
        pos=raw.new_zeros((raw.shape[0],parts.shape[0],raw.shape[1]),dtype=torch.float64)
        pos.index_add_(2,ri,weighted)
        raw64=raw.double()[:,None,:]
        share=torch.where(raw64>0,pos/raw64.clamp_min(torch.finfo(torch.float64).tiny),0.)
        # Maintain the per-row cap jointly across episodes (signed cancellation).
        share=share/share.sum(1,keepdim=True).clamp_min(1.)
        _require(bool(torch.isfinite(share).all() and (share>=0).all()),"Wave76 invalid live share")
        return share,{"retained_contacts":int(retained.sum()),"reversed_contacts":int(reversed_.sum()),
            "unrecognized_contacts":int((~(retained|reversed_)).sum()),"origin_positive_term_l1":float(pos.sum())}


def proposals(episode_share,direct,eligible):
    """Winner-vs-runner contrast, with a same nominal pooled-dose control."""
    import torch
    from .replay_excitability import _require,DRIVE_HALF
    from .cue_dendritic import EVIDENCE_HALF
    _require(episode_share.ndim==3 and direct.ndim==2 and eligible.shape==direct.shape
             and episode_share.shape[0]==direct.shape[0] and episode_share.shape[2]==direct.shape[1]
             and eligible.dtype==torch.bool and bool(torch.isfinite(episode_share).all()
             and torch.isfinite(direct).all() and (direct>=0).all() and (episode_share>=0).all()
             and (episode_share.sum(1)<=1.+1e-12).all()),"Wave76 invalid proposal geometry")
    d=direct.double(); live=eligible&(d>0); drive=torch.where(live,d/(d+DRIVE_HALF),0.)
    shares=episode_share.double()
    pooled=shares.sum(1)*drive
    def saturate(e):return MAX_ORIGIN_MV*e/(e+EVIDENCE_HALF)
    pool=saturate(pooled)
    scores=(shares*drive[:,None,:]).sum(2)
    if scores.shape[1]:
        top,idx=scores.max(1)
        if scores.shape[1]>1:
            runner=scores.scatter(1,idx[:,None],0.).max(1).values
        else:runner=torch.zeros_like(top)
        confidence=torch.where(top>0,(top-runner)/top.clamp_min(torch.finfo(torch.float64).tiny),0.)
        winner=shares.gather(1,idx[:,None,None].expand(-1,1,d.shape[1])).squeeze(1)
        winner=torch.where(confidence[:,None]>0,winner,0.)
        idx=torch.where(confidence>0,idx,-1)
    else:
        top=runner=confidence=torch.zeros(d.shape[0],dtype=d.dtype,device=d.device)
        idx=torch.full((d.shape[0],),-1,dtype=torch.long,device=d.device)
        winner=torch.zeros_like(d)
    selected=saturate(winner*drive)*confidence[:,None]
    total=selected.sum(1,keepdim=True)
    matched=pool*(total/pool.sum(1,keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)).clamp(0.,1.)
    _require(bool((selected<=pool+1e-12).all() and (matched<=pool+1e-12).all()
                 and torch.allclose(selected.sum(1),matched.sum(1),rtol=0.,atol=1e-10)),
             "Wave76 mismatched same-frame competition budget")
    return dict(zip(ORIGIN_MODES,(pool,selected,matched),strict=True)),{
        "scores":scores,"winner_index":idx,"top":top,"runner":runner,"confidence":confidence,
        "pooled_share":shares.sum(1),"winner_share":winner}
