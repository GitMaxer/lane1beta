"""Wave63: physical last-active-window pre/post contact receipts, never queue writes."""
import torch
from .fresh_replay import identity
from .replay_qualification import opportunity_profile, qualified_capture
from .replay_mass import MASS_TOL
from .contact_allocation import SUPPORT_SHARE
from .specificity_consolidation import MODE as SPECIFICITY_MODE, LOCAL_SHARE
from ..organism.trainer_handoff import data_sha256


def record_contacts(core, out, record, evidence):
    """Pin only real, admitted fresh records; use each zone's last active frame."""
    pid,tick=identity(record,"wave57")
    if pid in evidence or tick!=int(core.chemistry.tick) or not record["learning_receipt"]["loss_status"]=="scored":
        raise RuntimeError("Invalid contact receipt admission")
    last={}
    for frame in out.zone_event_frames:
        for cid in frame.active_zone_ids:
            last[cid]=frame
    rows={}
    for item in record["columns"]:
        cid=item["id"]; frame=last[cid]
        syn=core.moe_cortex.columns[cid].w_ff; pre=item["pre"]
        post=frame.spikes_by_zone[cid].detach().flatten()
        if (post.numel()!=syn.mask.shape[0] or not bool(torch.isfinite(post).all())
                or not bool(((post==0)|(post==1)).all()) or pre.numel()!=syn.mask.shape[1]):
            raise ValueError("Invalid native pre/post geometry")
        aff=getattr(frame,"zone_afferents",None)
        if aff is not None and not torch.equal(pre,aff[cid].detach().flatten().to(pre)):
            raise RuntimeError("Contact receipt disagrees with native afferent")
        rows[cid]={"tick":int(frame.tick_id),"pre_sha256":data_sha256(pre),
                   "post":post.ne(0).cpu().clone()}
    if set(rows)!=set(last):
        raise RuntimeError("Contact receipt does not cover admitted zones")
    evidence[pid]={"admitted_tick":tick,"columns":rows}
    return {"presentation_id":pid,"admitted_tick":tick,"columns":[
        {"id":cid,"tick":r["tick"],"pre_sha256":r["pre_sha256"],
         "post_sha256":data_sha256(r["post"].to(torch.uint8)),"post_active":int(r["post"].sum())}
        for cid,r in rows.items()]}


class ContactPolicy:
    def __init__(self, core, fresh, evidence, mode, *, concentrate_post=False, preserve_post_rows=False):
        if type(concentrate_post) is not bool or concentrate_post and mode!=SPECIFICITY_MODE:
            raise ValueError("Concentration requires fresh specificity allocation")
        if type(preserve_post_rows) is not bool or preserve_post_rows and not concentrate_post:
            raise ValueError("Row coverage requires active fresh concentration")
        self.concentrate_post=concentrate_post
        self.preserve_post_rows=preserve_post_rows
        if mode not in ("observe","strict","fallback",*SUPPORT_SHARE,SPECIFICITY_MODE) or not set(fresh)<=set(evidence):
            raise ValueError("Missing or invalid specialization evidence")
        self.core=core
        self.fresh=dict(fresh)
        self.evidence={pid:evidence[pid] for pid in fresh}
        self.mode=mode
        self.support_share=LOCAL_SHARE if mode==SPECIFICITY_MODE else SUPPORT_SHARE.get(mode)

    def masks(self, columns, record):
        pid,tick=identity(record,"wave57")
        if pid is None:
            return {}
        proof=self.evidence[pid]
        if self.fresh[pid]!=tick or proof["admitted_tick"]!=tick:
            raise RuntimeError("Stale contact provenance")
        masks={}
        for item in record["columns"]:
            cid=item["id"]; row=proof["columns"][cid]
            syn=columns[cid].w_ff
            if row["pre_sha256"]!=data_sha256(item["pre"]) or row["tick"]>tick:
                raise RuntimeError("Replay contact cue changed")
            post=row["post"].to(syn.mask.device)
            if post.shape!=(syn.mask.shape[0],):
                raise ValueError("Replay contact geometry changed")
            masks[cid]=post.unsqueeze(1).expand_as(syn.mask)
        if set(masks)!=set(proof["columns"]):
            raise RuntimeError("Replay contact zones changed")
        return masks

    def scan(self, columns, queue, factor, full):
        masks=[self.masks(columns,r) for r in queue]
        restricted=opportunity_profile(columns,queue,factor,contact_masks=masks)
        effective=[]; effective_masks=[]; selection_masks=[]; policies=[]
        for r,base,post,mask in zip(queue,full,restricted,masks,strict=True):
            pid,_=identity(r,"wave57")
            allocation=pid is not None and self.support_share is not None
            strict=pid is not None and self.mode!="observe" and (
                self.mode in ("strict","capacity_post",SPECIFICITY_MODE) or self.mode=="fallback" and post["positive"]>0)
            effective.append({**base,**post} if strict else base)
            effective_masks.append(mask if strict else {})
            selection_masks.append(mask if strict or allocation else {})
            policies.append(self.mode if allocation else "post" if strict else "carried" if pid is None
                            else "observe" if self.mode=="observe" else "fallback")
            if post["predicted_l1"]>base["predicted_l1"]+MASS_TOL:
                raise RuntimeError("Restricted contact opportunity exceeded full cue")
        def union(indices, masks, profiles):
            unions={}
            for i in indices:
                for item in queue[i]["columns"]:
                    cid=item["id"]; syn=columns[cid].w_ff
                    mask=item["pre"].to(syn.mask.device).ne(0).unsqueeze(0).expand_as(syn.mask)
                    if cid in masks[i]: mask=mask & masks[i][cid]
                    unions[cid]=mask.clone() if cid not in unions else unions[cid]|mask
            u,=opportunity_profile(columns,[{"columns":[{"id":cid,"pre":torch.ones(
                columns[cid].w_ff.n_pre,device=mask.device)} for cid,mask in unions.items()]}],factor,contact_masks=[unions])
            maximum=max((profiles[i]["predicted_l1"] for i in indices),default=0.)
            total=sum(profiles[i]["predicted_l1"] for i in indices)
            mass=u["predicted_l1"]
            if maximum>mass+MASS_TOL or mass>total+MASS_TOL:
                raise RuntimeError("Physical post-contact union disagrees with record previews")
            return {"records":len(indices),"union":u,"max_single_l1":maximum,
                    "sum_candidate_l1":total,"max_fraction_of_union":min(1.,maximum/mass) if mass else None,
                    "sum_to_union_ratio":total/mass if mass else None}
        fresh=[i for i,r in enumerate(queue) if identity(r,"wave57")[0] is not None]
        report={"mode":self.mode,"fresh_full":union(fresh,[{} for _ in queue],full),
                "fresh_post":union(fresh,masks,restricted),
                "effective":union(list(range(len(queue))),effective_masks,effective),
                "fresh_positive_full":sum(full[i]["positive"]>0 for i in fresh),
                "fresh_positive_post":sum(restricted[i]["positive"]>0 for i in fresh),
                "policies":policies}
        if self.support_share is not None:
            # Effective union denotes the physically eligible support set, not
            # simultaneous transfer under the later released allowance.
            report.update(support_share=self.support_share,
                candidate_post_l1=[post["predicted_l1"] if identity(r,"wave57")[0] is not None else None
                                   for r,post in zip(queue,restricted,strict=True)],
                candidate_full_l1=[r["predicted_l1"] for r in full],
                effective_union_semantics=("post_only_ranking_before_budget" if self.mode==SPECIFICITY_MODE
                                           else "eligible_native_factor_before_budget"))
        return effective,selection_masks,report


def guarded_capture(syn,cue,factor,mask,reserve):
    """Audit the write boundary, including tags and optional scaffold, not just mass."""
    if mask is None:
        return qualified_capture(syn,cue,factor,tag_reserve=reserve)
    outside=~mask.to(syn.mask.device)
    names=["w_slow","w_fast","tag"]
    if getattr(syn,"enable_scaffold",False):
        names+=["replay_captures","pnn_maturity"]
    before=[getattr(syn,k)[outside].clone() for k in names]
    result=qualified_capture(syn,cue,factor,tag_reserve=reserve,contact_mask=mask)
    if any(not torch.equal(b,getattr(syn,k)[outside]) for b,k in zip(before,names,strict=True)):
        raise RuntimeError("Specialized capture changed unqualified contact")
    return result
