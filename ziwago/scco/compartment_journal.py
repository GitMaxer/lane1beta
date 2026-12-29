"""Wave67: paired actual replay writes and certified endpoint interventions.

Only qualified native capture writes are recorded. The alive fast compartment can
drift between captures: paired reversal then fails closed on that contact.
No delayed no-replay history, virtual spike or target-conditioned actuation.
"""
from contextlib import contextmanager
import torch

from .replay_write_journal import ReplayWriteJournal,FRESH_POST,FRESH_SUPPORT,CARRIED

ORIGINS={"fresh_post":FRESH_POST,"fresh_support":FRESH_SUPPORT,"carried":CARRIED}
MODES=("intact","all_slow","all_fast","paired_slow","paired_fast","paired_both")


def _mass(t):
    return float(t.double().abs().sum())


def _signed(t):
    return float(t.double().sum())


def _effective(syn,slow,fast):
    # Same dtype and ordered operations as GenesisSynapse._effective_weight.
    # This is a local snapshot calculation, never a second drive/cache write.
    return slow.clone().add_(fast).mul_(syn.mask).mul_(syn.u_syn).mul_(syn.stp_gain)


class CompartmentReplayJournal(ReplayWriteJournal):
    def __init__(self,core,*,max_cells=262144,track_presentations=False):
        super().__init__(core,max_cells=max_cells)
        self.fast={}
        self.pair_writes=[]
        if type(track_presentations) is not bool:
            raise ValueError("Invalid Wave76 presentation tracking")
        self.track_presentations=track_presentations
        self.presentation_writes=[]
        self.presentation_cells=0
        self.presentation_ids=set()

    @torch.no_grad()
    def capture(self,cid,syn,cue,factor,fn,*,cohort,post_mask,tick,presentation_id,return_stats=True):
        from ..organism.trainer_handoff import data_sha256
        # The superclass validates ownership, limits, actual slow transfer,
        # selected cohort/partition and the original native capture stats.
        if (self.active or syn is not self._syn(cid) or getattr(self.core,"_evaluation_depth",0)
                or cid not in self.columns and self.cells+syn.w_slow.numel()>self.max_cells):
            raise RuntimeError("Invalid Wave67 capture boundary or cell budget exceeded")
        slow0=syn.w_slow.clone(); fast0=syn.w_fast.clone()
        total0=slow0+fast0
        effective0=_effective(syn,slow0,fast0)
        result=super().capture(cid,syn,cue,factor,fn,cohort=cohort,post_mask=post_mask,
                               tick=tick,presentation_id=presentation_id,return_stats=True)
        slow,fast=syn.w_slow,syn.w_fast
        touched=slow!=slow0
        if bool(((fast!=fast0)&~touched).any()):
            raise RuntimeError("Fast replay write escaped its native slow transfer")
        ds=slow.double()-slow0.double(); df=fast.double()-fast0.double()
        if cid not in self.fast:
            self.fast[cid]={"first":torch.zeros_like(fast),"last":torch.zeros_like(fast),
                "seen":torch.zeros_like(touched),"continuous":torch.ones_like(touched),
                "by_origin":{name:{"slow":torch.zeros_like(ds),"fast":torch.zeros_like(df)} for name in ORIGINS}}
        f=self.fast[cid]
        if f["first"].shape!=fast.shape or f["first"].device!=fast.device or f["first"].dtype!=fast.dtype:
            raise RuntimeError("Wave67 fast geometry changed")
        fresh=touched & ~f["seen"]; repeat=touched & f["seen"]
        f["continuous"][repeat] &= fast0[repeat]==f["last"][repeat]
        f["first"][fresh]=fast0[fresh]; f["last"][touched]=fast[touched]
        f["seen"] |= touched
        partitions={"carried":touched} if cohort=="carried" else {
            "fresh_post":touched & post_mask.to(touched.device),
            "fresh_support":touched & ~post_mask.to(touched.device)}
        by_origin={}
        for name,mask in partitions.items():
            f["by_origin"][name]["slow"][mask]+=ds[mask]
            f["by_origin"][name]["fast"][mask]+=df[mask]
            by_origin[name]={"contacts":int(mask.sum()),"slow_l1":_mass(ds[mask]),
                "fast_l1":_mass(df[mask]),"slow_signed":_signed(ds[mask]),"fast_signed":_signed(df[mask]),
                "pair_residual_l1":_mass(ds[mask]+df[mask])}
        if self.track_presentations and cohort=="fresh":
            # Only actual represented slow writes on the native post partition.
            mask=partitions["fresh_post"]
            n=int(mask.sum())
            if n:
                if (not isinstance(presentation_id,str) or not presentation_id
                        or self.presentation_cells+n>self.max_cells
                        or len(self.presentation_ids|{presentation_id})>64):
                    raise RuntimeError("Wave76 bounded presentation journal exceeded")
                self.presentation_cells+=n
                self.presentation_ids.add(presentation_id)
                self.presentation_writes.append((cid,presentation_id,mask.flatten().nonzero().flatten().clone(),ds[mask].clone()))
        total1=slow+fast
        effective1=_effective(syn,slow,fast)
        if bool(((effective1!=effective0)&~touched).any()):
            raise RuntimeError("Replay changed effective conductance outside actual capture")
        self.pair_writes.append({**self.writes[-1],"fast_moved_contacts":int((fast!=fast0).sum()),
            "slow_signed":_signed(ds),"fast_signed":_signed(df),"fast_l1":_mass(df),
            "pair_residual_l1":_mass(ds+df),"native_sum_delta_l1":_mass(total1.double()-total0.double()),
            "effective_delta_l1":_mass(effective1.double()-effective0.double()),
            "fast_before_sha256":data_sha256(fast0[touched]),"fast_after_sha256":data_sha256(fast[touched]),
            "by_origin":by_origin})
        return result if return_stats else result["matching_synapses"]

    def _certificates(self,cid):
        s=self.columns[cid]; f=self.fast[cid]
        syn=self._syn(cid)
        w,scert,snet=self._eligible(cid,s,"all_replay_slow")
        if not torch.equal(s["seen"],f["seen"]):
            raise RuntimeError("Unmatched slow/fast capture support")
        fast=syn.w_fast
        if fast.shape!=f["first"].shape or fast.device!=f["first"].device or fast.dtype!=f["first"].dtype:
            raise RuntimeError("Wave67 endpoint fast geometry changed")
        fcert=f["seen"] & f["continuous"] & (fast==f["last"])
        fnet=fcert & (fast!=f["first"])
        common=scert & fcert
        # Fixed identical support across paired arms; include only contacts
        # with both nonzero endpoint shifts to avoid a fast-only null subset.
        paired=common & snet & fnet
        return s,f,syn,scert,snet,fcert,fnet,paired

    @torch.no_grad()
    def endpoint(self):
        base=super().endpoint()
        rows=[]
        for cid in sorted(self.columns):
            s,f,syn,scert,snet,fcert,fnet,paired=self._certificates(cid)
            slow=syn.w_slow; fast=syn.w_fast
            ds=(slow.double()-s["first"].double())[paired]
            df=(fast.double()-f["first"].double())[paired]
            by_origin={}
            for name,d in f["by_origin"].items():
                by_origin[name]={"slow_net_l1":_mass(d["slow"]),"fast_net_l1":_mass(d["fast"]),
                    "slow_signed":_signed(d["slow"]),"fast_signed":_signed(d["fast"])}
            mixed=s["seen"] & ((s["origin"] & (s["origin"]-1))!=0)
            rows.append({"column_id":cid,"fast_discontinuous":int((f["seen"] & ~f["continuous"]).sum()),
                "fast_endpoint_mismatch":int((f["seen"] & f["continuous"] & (fast!=f["last"])).sum()),
                "fast_certified":int(fcert.sum()),"fast_nonzero_net":int(fnet.sum()),
                "fast_certified_zero_net":int((fcert & ~fnet).sum()),
                "all_fast_net_l1":_mass((fast.double()-f["first"].double())[fnet]),
                "paired_certified_contacts":int(paired.sum()),"paired_slow_net_l1":_mass(ds),
                "paired_fast_net_l1":_mass(df),"paired_sum_residual_l1":_mass(ds+df),
                "mixed_origin_contacts":int(mixed.sum()),"signed_observed_by_origin":by_origin,
                "touched_current_slow_l1":_mass(slow[s["seen"]]),"touched_current_fast_l1":_mass(fast[s["seen"]])})
        scalar=("fast_discontinuous","fast_endpoint_mismatch","fast_certified","fast_nonzero_net",
                "fast_certified_zero_net","all_fast_net_l1","paired_certified_contacts","paired_slow_net_l1",
                "paired_fast_net_l1","paired_sum_residual_l1","mixed_origin_contacts",
                "touched_current_slow_l1","touched_current_fast_l1")
        return {**base,"paired_by_column":rows,**{k:sum(r[k] for r in rows) for k in scalar},
            "cumulative_fast_write_l1":sum(r["fast_l1"] for r in self.pair_writes),
            "cumulative_pair_residual_l1":sum(r["pair_residual_l1"] for r in self.pair_writes),
            "cumulative_native_sum_delta_l1":sum(r["native_sum_delta_l1"] for r in self.pair_writes),
            "cumulative_effective_delta_l1":sum(r["effective_delta_l1"] for r in self.pair_writes)}

    @contextmanager
    def intervene_compartments(self,mode):
        from ..organism.trainer_handoff import data_sha256
        if (mode not in MODES or self.active or not self.core.chemistry.is_awake
                or getattr(self.core,"_evaluation_depth",0)):
            raise RuntimeError("Invalid Wave67 compartment endpoint")
        self.active=True; edits=[]; rows=[]
        try:
            with torch.no_grad():
                for cid in sorted(self.columns):
                    s,f,syn,_,snet,_,fnet,paired=self._certificates(cid)
                    mask=snet if mode=="all_slow" else fnet if mode=="all_fast" else paired
                    if mode=="intact" or not bool(mask.any()):continue
                    slow=syn.w_slow; fast=syn.w_fast
                    old_s=slow[mask].clone(); old_f=fast[mask].clone()
                    new_s=s["first"][mask].clone() if mode in ("all_slow","paired_slow","paired_both") else old_s
                    new_f=f["first"][mask].clone() if mode in ("all_fast","paired_fast","paired_both") else old_f
                    eff0=_effective(syn,slow,fast)[mask].clone()
                    edits.append((cid,mask,old_s,old_f,new_s,new_f))
                    slow[mask]=new_s; fast[mask]=new_f
                    eff1=_effective(syn,slow,fast)[mask]
                    rows.append({"column_id":cid,"contacts":int(mask.sum()),"indices_sha256":data_sha256(mask.nonzero()),
                        "slow_undo_l1":_mass(new_s.double()-old_s.double()),
                        "fast_undo_l1":_mass(new_f.double()-old_f.double()),
                        "sum_undo_l1":_mass((new_s+new_f).double()-(old_s+old_f).double()),
                        "effective_undo_l1":_mass(eff1.double()-eff0.double()),
                        "before_sha256":data_sha256((old_s,old_f)),"after_sha256":data_sha256((new_s,new_f))})
            fields=("contacts","slow_undo_l1","fast_undo_l1","sum_undo_l1","effective_undo_l1")
            yield {"mode":mode,"physical_tick":int(self.core.chemistry.tick),"columns":rows,
                   **{k:sum(r[k] for r in rows) for k in fields}}
        finally:
            drift=False
            with torch.no_grad():
                for cid,mask,os,of,ns,nf in reversed(edits):
                    syn=self._syn(cid)
                    drift |= not torch.equal(syn.w_slow[mask],ns) or not torch.equal(syn.w_fast[mask],nf)
                    syn.w_slow[mask]=os; syn.w_fast[mask]=of
            self.active=False
            if drift:raise RuntimeError("Readout altered temporarily intervened replay compartments")
