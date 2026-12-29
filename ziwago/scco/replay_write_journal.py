"""Wave66: opt-in, endpoint-certified slow-weight replay-write journal.

Only the actual qualified_capture boundary supplies before/after values.
Undo is a temporary slow-compartment READOUT intervention, not a reconstruction
of a no-sleep/no-replay trajectory. Fast weights, tags, chemistry and queue
remain at their current values. Mixed-origin contacts are excluded from the
fresh-post-only intervention.
"""
from contextlib import contextmanager
import math
import torch
from .replay_mass import MASS_TOL

FRESH_POST, FRESH_SUPPORT, CARRIED = 1, 2, 4
MODES = ("intact", "all_replay_slow", "fresh_post_slow")


class ReplayWriteJournal:
    def __init__(self, core, *, max_cells=262144):
        if type(max_cells) is not int or not 1<=max_cells<=1048576:
            raise ValueError("Invalid Wave66 memory bound")
        self.core=core
        self.max_cells=max_cells
        self.cells=0
        self.columns={}
        self.writes=[]
        self.native_l1=0.
        self.active=False

    def _syn(self,cid):
        return self.core.moe_cortex.columns[cid].w_ff

    @torch.no_grad()
    def capture(self,cid,syn,cue,factor,fn,*,cohort,post_mask,tick,presentation_id,return_stats=True):
        """Wrap the real write, never change the selected cue/factor or stats."""
        from ..organism.trainer_handoff import data_sha256
        if (self.active or syn is not self._syn(cid) or cohort not in ("fresh","carried")
                or getattr(self.core,"_evaluation_depth",0)
                or (cohort=="fresh")!=(post_mask is not None)
                or (cohort=="fresh")!=(presentation_id is not None)):
            raise RuntimeError("Invalid native write journal boundary")
        w=syn.w_slow
        if post_mask is not None and (post_mask.shape!=w.shape or post_mask.dtype!=torch.bool):
            raise ValueError("Missing physical fresh-post partition")
        if cid not in self.columns:
            if self.cells+w.numel()>self.max_cells:
                raise RuntimeError("Wave66 journal cell budget exceeded")
            self.cells+=w.numel()
            self.columns[cid]={"first":torch.zeros_like(w),"last":torch.zeros_like(w),
                "seen":torch.zeros_like(w,dtype=torch.bool),"continuous":torch.ones_like(w,dtype=torch.bool),
                "origin":torch.zeros_like(w,dtype=torch.uint8)}
        s=self.columns[cid]
        if s["first"].shape!=w.shape or s["first"].dtype!=w.dtype or s["first"].device!=w.device:
            raise RuntimeError("Native replay geometry changed")
        before=w.clone()
        result=fn(syn,cue,factor,return_stats=True)
        after=syn.w_slow
        moved=before!=after
        mass=float((after[moved]-before[moved]).abs().sum())
        native=result["applied_transfer_l1"]
        if not math.isfinite(native) or native<0 or abs(mass-native)>MASS_TOL or int(moved.sum())!=result["matching_synapses"]:
            raise RuntimeError("Journal disagrees with audited actual transfer")
        first=moved & ~s["seen"]
        repeated=moved & s["seen"]
        s["continuous"][repeated] &= before[repeated]==s["last"][repeated]
        s["first"][first]=before[first]
        s["last"][moved]=after[moved]
        s["seen"] |= moved
        bits=torch.full_like(s["origin"],CARRIED)
        if post_mask is not None:
            bits.fill_(FRESH_SUPPORT)
            bits[post_mask.to(bits.device)]=FRESH_POST
        s["origin"][moved]=s["origin"][moved] | bits[moved]
        self.native_l1+=native
        self.writes.append({"tick":int(tick),"column_id":cid,"cohort":cohort,
            "presentation_id":presentation_id,"actual_l1":native,
            "moved_contacts":int(moved.sum()),"post_contacts":int((moved & (bits==FRESH_POST)).sum()),
            "support_contacts":int((moved & (bits==FRESH_SUPPORT)).sum()),
            "indices_sha256":data_sha256(moved.nonzero()),"before_sha256":data_sha256(before[moved]),
            "after_sha256":data_sha256(after[moved])})
        return result if return_stats else result["matching_synapses"]

    def _eligible(self,cid,s,mode):
        w=self._syn(cid).w_slow
        if w.shape!=s["first"].shape or w.dtype!=s["first"].dtype or w.device!=s["first"].device:
            raise RuntimeError("Wave66 endpoint geometry changed")
        cert=s["seen"] & s["continuous"] & (w==s["last"])
        net=cert & (w!=s["first"])
        if mode=="fresh_post_slow":
            net=net & (s["origin"]==FRESH_POST)
        if mode=="intact":
            net=torch.zeros_like(net)
        return w,cert,net

    @torch.no_grad()
    def endpoint(self):
        """Report exact endpoint equality; receipts do not prove no intermediate drift."""
        rows=[]
        for cid,s in sorted(self.columns.items()):
            w,cert,net=self._eligible(cid,s,"all_replay_slow")
            post=net & (s["origin"]==FRESH_POST)
            rows.append({"column_id":cid,"touched":int(s["seen"].sum()),
                "discontinuous":int((s["seen"] & ~s["continuous"]).sum()),
                "endpoint_mismatch":int((s["seen"] & s["continuous"] & (w!=s["last"])).sum()),
                "certified":int(cert.sum()),"certified_zero_net":int((cert & ~net).sum()),
                "all_reversible_contacts":int(net.sum()),
                "all_reversible_net_l1":float((w[net].double()-s["first"][net].double()).abs().sum()),
                "exclusive_fresh_post_contacts":int(post.sum()),
                "exclusive_fresh_post_net_l1":float((w[post].double()-s["first"][post].double()).abs().sum())})
        return {"physical_tick":int(self.core.chemistry.tick),"capture_column_calls":len(self.writes),
                "actual_native_l1":self.native_l1,"tracked_cells":self.cells,
                "by_column":rows,
                **{k:sum(r[k] for r in rows) for k in ("touched","discontinuous","endpoint_mismatch","certified",
                    "certified_zero_net","all_reversible_contacts","all_reversible_net_l1",
                    "exclusive_fresh_post_contacts","exclusive_fresh_post_net_l1")}}

    @contextmanager
    def intervene(self,mode):
        """Apply and undo only exact certified net slow writes, at an awake endpoint."""
        from ..organism.trainer_handoff import data_sha256
        if (mode not in MODES or self.active or not self.core.chemistry.is_awake
                or getattr(self.core,"_evaluation_depth",0)):
            raise RuntimeError("Invalid Wave66 endpoint intervention")
        self.active=True
        edits=[]; rows=[]
        try:
            with torch.no_grad():
                for cid,s in sorted(self.columns.items()):
                    w,_,mask=self._eligible(cid,s,mode)
                    if not bool(mask.any()): continue
                    prior=w[mask].clone(); replacement=s["first"][mask].clone()
                    edits.append((cid,mask,prior,replacement))
                    w[mask]=replacement
                    rows.append({"column_id":cid,"contacts":int(mask.sum()),
                        "undo_net_l1":float((prior.double()-replacement.double()).abs().sum()),
                        "indices_sha256":data_sha256(mask.nonzero()),"intact_sha256":data_sha256(prior),
                        "intervened_sha256":data_sha256(replacement)})
            yield {"mode":mode,"physical_tick":int(self.core.chemistry.tick),"columns":rows,
                   "contacts":sum(r["contacts"] for r in rows),"undo_net_l1":sum(r["undo_net_l1"] for r in rows)}
        finally:
            drift=False
            with torch.no_grad():
                for cid,mask,prior,replacement in reversed(edits):
                    w=self._syn(cid).w_slow
                    drift |= not torch.equal(w[mask],replacement)
                    w[mask]=prior
            self.active=False
            if drift:
                raise RuntimeError("Readout modified temporarily intervened slow contacts")
