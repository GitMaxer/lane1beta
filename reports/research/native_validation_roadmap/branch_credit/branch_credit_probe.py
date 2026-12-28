"""Detached native MoE/Coincidence SLL branch-credit bandwidth probe.

No integration or training policy. Uses two native ticks on an intentionally
small owner and two arbitrary token IDs: not a language/Flat skill test.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import torch
from ziwago.core.dendrite import DendriticTree
from ziwago.cortex.column import CorticalColumn
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.spiking_language import without_prediction_credit
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256

PIN = "4aa429014f4a06ddc96b5140081389e98d477b6b"
BLOBS = {
    "ziwago/core/dendrite.py": "23ae5117d1c3cea7679844e1d67bb848ce3231f5",
    "ziwago/cortex/column.py": "64ce13d9dfd95b553329e5f0a063b2dd96874709",
    "ziwago/cortex/moe_cortex.py": "8690738c5bd0667d8a13f23a9f4ca4b4592d9779",
    "ziwago/cortex/spiking_language.py": "47a8148f7b1a797b5cf0828a05d866c5f747cc7f",
    "ziwago/cognition/language/coincidence_sll.py": "031e0d9e87b515c89c327fdcc862af41f7faf107",
}
CRIT_BLOB = "77e290faa9076a5f9808f55561ab3821977e5f56"
N, D, K, Z = 128, 64, 7, 2
IDS = [101, 102]
EPS = (0.001, 0.01)

def blob_sha(payload):
    return hashlib.sha1(("blob %d\0" % len(payload)).encode() + payload).hexdigest()

def qualified_sources():
    # Resolve the actually imported module path, not an arbitrary checkout.
    root = Path(sys.modules[DendriticTree.__module__].__file__).resolve().parents[2]
    observed = {path: blob_sha((root / path).read_bytes()) for path in BLOBS}
    if observed != BLOBS:
        raise RuntimeError(f"unqualified native sources: {observed}")
    criticality = sys.modules.get("ziwago.core.criticality")
    overlay = getattr(criticality, "_qualified_overlay_blob", None)
    if overlay is None:
        criticality_blob = blob_sha((root / "ziwago/core/criticality.py").read_bytes())
    else:
        criticality_blob = overlay
    if criticality_blob != CRIT_BLOB:
        raise RuntimeError("unqualified criticality source")
    return {"pin": PIN, "source_blobs": observed,
            "criticality": criticality_blob, "criticality_overlay": overlay is not None}

def rank_int(rows):
    """Exact algebra rank of <=7-dimensional binary/contrast rows."""
    arr = [[Fraction(x) for x in row] for row in rows]
    if not arr:
        return 0
    k = len(arr[0])
    if not k or any(len(row) != k for row in arr):
        raise ValueError("matrix rows must have consistent nonzero width")
    rank = 0
    for j in range(k):
        pivot = next((i for i in range(rank, len(arr)) if arr[i][j]), None)
        if pivot is None:
            continue
        arr[rank], arr[pivot] = arr[pivot], arr[rank]
        a = arr[rank][j]
        for i in range(rank + 1, len(arr)):
            b = arr[i][j]
            if b:
                arr[i] = [a*v-b*w for v,w in zip(arr[i],arr[rank])]
        rank += 1
        if rank == len(arr):
            break
    return rank

def row_bits(mask):
    assert mask.ndim == 2 and mask.shape[1] == K
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("native historical plateau mask must be binary")
    return [int(sum((1 << j) for j, v in enumerate(row) if v))
            for row in mask.cpu().tolist()]

def exact_oracle(gate_before, error, mask, f_mod, eta):
    if not math.isfinite(f_mod) or f_mod <= 0 or not math.isfinite(eta) or eta < 0:
        raise ValueError("positive qualified teacher modulation expected")
    if (error.ndim != 2 or mask.ndim != 3 or error.shape != mask.shape[:2]
            or gate_before.shape != mask.shape[1:]
            or not bool(torch.isfinite(error).all() and torch.isfinite(gate_before).all())
            or not bool(((mask == 0) | (mask == 1)).all())
            or bool((gate_before.abs() > 1.5).any())):
        raise ValueError("unqualified branch-credit payload")
    lr = float(eta) * max(0.1, min(2.5, float(f_mod)))
    want = lr * .5 * (error.unsqueeze(-1) * mask).mean(0)
    unclipped = gate_before + want
    gate_after = unclipped.clamp(-1.5, 1.5)
    applied = gate_after - gate_before
    if bool((((want > 0) & (applied < 0)) | ((want < 0) & (applied > 0))).any()):
        raise AssertionError("clamp/repr reversed teaching direction")
    if bool(((want == 0) & (applied != 0)).any()):
        raise AssertionError("changed zero-credit gate")
    return want, unclipped, gate_after, applied

def context(t):
    return dict(tick=t, zone_atp=torch.ones(Z), zone_ado=torch.zeros(Z),
                p_release=1., da_phasic=.2, is_sleep_tick=False, learning_enabled=True)

def owner(seed, arm):
    torch.manual_seed(seed)
    m = SparselyGatedCorticalMoE(Z,N,D)
    for c in m.columns:
        c.pyr.cfg.stochastic = False
        if arm != "ordinary":
            # Declared controlled starting physiology, not fabricated post-step
            # masks or learned parameters. Matches Wave35 eventful design.
            c.pyr.cfg.c_m=.1
            c.w_ff.w_slow.fill_(2.)
            c.w_ff.mask.fill_(True)
            c.w_ff.enable_block_sparse=False
            if arm == "all":
                c.dendrite.plateau.fill_(4.)
            elif arm == "staggered":
                a=torch.arange(N).view(N,1)
                b=torch.arange(K).view(1,K)
                c.dendrite.plateau.copy_((2*((a+b)%3)).float().unsqueeze(0))
            else:
                raise ValueError(arm)
    loop=CoincidenceLanguageLoop(m,seed=20)
    loop.ensure_tokens(IDS)
    return m,loop

def digest(m,loop):
    return data_sha256((m.export_state_dict(), loop.export_state_dict(), torch.get_rng_state()))

def snapshot(m,loop):
    return (m.export_state_dict(),loop.export_state_dict(),torch.get_rng_state().clone())
def restore(m,loop,snap):
    m0,l0,rng=snap
    m.load_state_dict(m0,remove_missing_attributes=True)
    loop.load_state_dict(l0,remove_missing_attributes=True)
    torch.set_rng_state(rng)
    assert digest(m,loop) == data_sha256(snap), "exact native export rollback failed"

def observe_window(m, start, stop):
    frames=[]
    drows=[]
    for t in range(start, stop+1):
        out=m.step(torch.ones(D)*3., route_lock_ids=[0,1],learn=False,
                   organism_context=context(t),capture_mesh_eligibility=True)
        for f in out.zone_event_frames:
            assert f.tick_id==t
            frames.append(f)
        drows.append(tuple((c.dendrite._last_on.clone(),c.dendrite._last_branch_act.clone(),
                            c.dendrite._last_somatic_pred.clone()) for c in m.columns))
    out.zone_event_frames=tuple(frames)
    out.language_onset=True  # explicit declared first token, not physical receipt edit
    return out,frames,drows

def frame_fields(frames):
    return [{"tick":f.tick_id,"active": list(f.active_zone_ids),
             "source_nonzeros": int(f.spikes_by_zone.count_nonzero()),
             "final_zonal":int((f.mesh_final_source>=0).sum()),
             "final_recurrent":int((f.mesh_final_source==-2).sum()),
             "final_silent":int((f.mesh_final_source==-1).sum()),
             "frame_sha":data_sha256((f.spikes_by_zone,f.zone_afferents,
                                       f.mesh_final_source,f.mesh_activity,
                                       f.mesh_zonal_eligibility,f.mesh_recurrent_eligibility))} for f in frames]

def record_credit(m,loop,out,frames):
    rows=[]
    col_ids={id(col): z for z,col in enumerate(m.columns)}
    seen=[]
    orig_col=CorticalColumn.learn_apical_gate_for_tick
    orig_tree=DendriticTree.learn_apical_gate
    def col_observer(self,error,f_mod=1.,tick_id=None):
        observed=self._apical_credit_slot(tick_id)
        evidence=None if observed is None else self._apical_branch_evidence(observed)
        seen.append((col_ids[id(self)], tick_id, evidence))
        try:
            return orig_col(self,error,f_mod=f_mod,tick_id=tick_id)
        finally:
            seen.pop()
    def tree_observer(self,error,f_mod=1.,eta=1.5e-3,*,on_evidence=None):
        z,t,evidence=seen[-1]
        assert evidence is not None and on_evidence is not None
        assert torch.equal(evidence[1], on_evidence)
        mask=on_evidence.detach().clone()
        err=error.detach().clone()
        assert tuple(mask.shape)==(1,N,K) and tuple(err.shape)==(1,N)
        before=self.w_apical_gate.clone()
        want,unc,expected,applied=exact_oracle(before,err,mask,f_mod,eta)
        value=orig_tree(self,error,f_mod=f_mod,eta=eta,on_evidence=on_evidence)
        assert torch.equal(expected,self.w_apical_gate)
        assert value == float(want.abs().mean())
        mixed = ((applied>0).any(1)&(applied<0).any(1))
        assert not bool(mixed.any())
        rows.append({"zone":z,"tick":t,"mask_bits":row_bits(mask[0]),
                     "error":err[0].tolist(),"gain":float(f_mod),
                     "requested_abs_sum":float(want.abs().sum()),
                     "applied_abs_sum":float(applied.abs().sum()),
                     "applied_nz":int(applied.count_nonzero()),
                     "positive_error_rows":int((err>0).sum()),"negative_error_rows":int((err<0).sum()),
                     "clipped_coords":int(((unc < -1.5)|(unc > 1.5)).sum()),
                     "coactive_nonzero_error_rows":int(((mask[0].sum(-1)>1)&(err[0]!=0)).sum()),
                     "mixed_sign_rows":int(mixed.sum()),
                     "historical_not_live":not torch.equal(mask,self._last_on),
                     "gate_before_sha":data_sha256(before),
                     "gate_after_sha":data_sha256(self.w_apical_gate),
                     "requested_sha":data_sha256(want),
                     "applied_sha":data_sha256(applied)})
        return value
    with patch.object(CorticalColumn,"learn_apical_gate_for_tick",col_observer), \
         patch.object(DendriticTree,"learn_apical_gate",tree_observer):
        scores=loop.predict(out,loop.token_ids)
        result=loop.learn(out,102,loop.token_ids)
    expected={(f.tick_id,z) for f in frames for z in f.active_zone_ids}
    assert {(r["tick"],r["zone"]) for r in rows} == expected
    assert len(rows)==len(expected)
    return scores.tolist(), result, rows

def bits_to_row(bits):
    return [(bits>>j)&1 for j in range(K)]

def rank_summary(rows):
    full=Counter(); active=Counter()
    for z in range(Z):
        for i in range(N):
            obs=[r for r in rows if r["zone"]==z]
            full[rank_int([bits_to_row(r["mask_bits"][i]) for r in obs])]+=1
            active[rank_int([bits_to_row(r["mask_bits"][i]) for r in obs
                             if r["error"][i]!=0 and r["gain"]>0])]+=1
    return {"historical_mask_rank_hist":dict(full),"nonzero_teacher_mask_rank_hist":dict(active)}

def selected(rows, frames):
    # Predeclared first tick/zone/row with a zonal event, nonzero actual teacher
    # scalar and >=2 co-active branches, independent of downstream scores.
    eventful={f.tick_id for f in frames if bool((f.mesh_final_source>=0).any())}
    for r in sorted(rows,key=lambda a:(a["tick"],a["zone"])):
        if r["tick"] not in eventful:
            continue
        for n,bits in enumerate(r["mask_bits"]):
            indices=[i for i in range(K) if (bits>>i)&1]
            if len(indices)>=2 and r["error"][n]!=0:
                a,b=indices[:2]
                mask=bits_to_row(bits)
                contrast=[int(j==a)-int(j==b) for j in range(K)]
                assert sum(a*b for a,b in zip(mask,contrast))==0
                masks=[bits_to_row(x["mask_bits"][n]) for x in rows if x["zone"]==r["zone"]]
                nz_masks=[bits_to_row(x["mask_bits"][n]) for x in rows if x["zone"]==r["zone"] and x["error"][n]!=0]
                return {"zone":r["zone"],"neuron":n,"tick":r["tick"],"a":a,"b":b,
                        "mask":mask,"contrast":contrast,"error":r["error"][n],
                        "single_mask_residual_fraction":1.0,
                        "history_rank":rank_int(masks),"history_rank_plus_contrast":rank_int(masks+[contrast]),
                        "nonzero_teacher_rank":rank_int(nz_masks),"nonzero_teacher_rank_plus_contrast":rank_int(nz_masks+[contrast])}
    return None

def clipping_control(m,loop,sel,teacher_snap):
    z,i,t,a,b=(sel[k] for k in ("zone","neuron","tick","a","b"))
    records=[]
    for sign in (-1,1):
        restore(m,loop,teacher_snap)
        col=m.columns[z]
        col.dendrite.w_apical_gate[i,a]=1.5
        col.dendrite.w_apical_gate[i,b]=-1.5
        err=torch.zeros(1,N)
        err[0,i]=sign*.5  # controlled test, not the actual SLL error
        msk=col._apical_branch_evidence(col._apical_credit_slot(t))[1]
        before=col.dendrite.w_apical_gate.clone()
        want,unc,expected,applied=exact_oracle(before,err,msk,.75,.0015)
        ret=col.learn_apical_gate_for_tick(err,.75,tick_id=t)
        assert torch.equal(expected,col.dendrite.w_apical_gate)
        assert ret==float(want.abs().mean())
        records.append({"sign":sign,"requested_pair":[float(want[i,a]),float(want[i,b])],
                        "actual_pair":[float(applied[i,a]),float(applied[i,b])],
                        "clipped_count":int(((unc< -1.5)|(unc>1.5)).sum())})
        assert records[-1]["clipped_count"]>=1
        before_sha=digest(m,loop)
        assert col.learn_apical_gate_for_tick(err,.75,tick_id=999)==0.
        assert digest(m,loop)==before_sha
    restore(m,loop,teacher_snap)
    return records

def perturbation(m,loop,sel,teacher_snap):
    z,i=sel["zone"],sel["neuron"]
    dirs={"parallel":sel["mask"],"opposite":sel["contrast"]}
    arms=[("stock",0,0.)]
    for k in dirs:
        for eps in EPS:
            arms += [(k,-1,eps),(k,1,eps)]
    arms += [("stock_repeat",0,0.)]
    results=[]
    for kind,sign,eps in arms:
        restore(m,loop,teacher_snap)
        tree=m.columns[z].dendrite
        assert digest(m,loop)==data_sha256(teacher_snap)
        before=tree.w_apical_gate[i].clone()
        if sign:
            d=torch.tensor(dirs[kind],dtype=before.dtype)
            changed=before+sign*eps*d/d.norm()
            assert bool((changed.abs()<=1.5).all()),"perturbation out of native range"
            tree.w_apical_gate[i].copy_(changed)
        actual_delta=tree.w_apical_gate[i]-before
        out,frames,detail=observe_window(m,3,4)
        with without_prediction_credit(loop):
            scores=loop.predict(out,loop.token_ids)
        actual_event=bool(loop.last_spike_nonzero)
        # Compare actual observed branch drive and soma prediction per tick,
        # not desired branch Jacobian or an externally fitted teacher.
        drives=[x[z][1][0,i].tolist() for x in detail]
        preds=[float(x[z][2].reshape(1,-1)[0,i]) for x in detail]
        on=[row_bits(x[z][0][0])[i] for x in detail]
        results.append({"kind":kind,"sign":sign,"epsilon":eps,"actual_delta":actual_delta.tolist(),
                        "gate_delta_norm":float(actual_delta.norm()),"observed_event":actual_event,
                        "scores":scores.tolist(),"margin_102_minus_101":float(scores[1]-scores[0]) if actual_event else None,
                        "branch_drives":drives,"somatic_pred":preds,"plateau":on,
                        "frames":frame_fields(frames),"post_owner_sha":digest(m,loop)})
    restore(m,loop,teacher_snap)
    # Both stock paths start from exact same exported owner/RNG and equal native observations.
    assert results[0]["post_owner_sha"]==results[-1]["post_owner_sha"]
    assert results[0]["frames"]==results[-1]["frames"]
    assert results[0]["scores"]==results[-1]["scores"]
    return results

def run_case(arm):
    m,loop=owner(123,arm)
    initial=snapshot(m,loop)
    out,frames,drows=observe_window(m,1,2)
    assert len(frames)==2
    before_lesson=digest(m,loop)
    scores,report,rows=record_credit(m,loop,out,frames)
    assert report["updated"] and report["loss_status"]=="scored"
    teacher_snap=snapshot(m,loop)
    sel=selected(rows,frames)
    controls=clipping_control(m,loop,sel,teacher_snap) if sel else None
    # Only one staggered regime gets full matched physical perturbation panel.
    trials=perturbation(m,loop,sel,teacher_snap) if sel and arm=="staggered" else None
    restore(m,loop,initial)
    return {"arm":arm,"seed":123,"before_lesson_sha":before_lesson,
            "teacher_post_sha":data_sha256(teacher_snap),"initial_rollback_sha":data_sha256(initial),
            "restored_sha":digest(m,loop),"scores":scores,"teacher":report,
            "frames":frame_fields(frames),"credits":rows,"ranks":rank_summary(rows),
            "selected":sel,"clipping_controls":controls,"physical_perturbations":trials}

def main():
    if not __debug__:
        raise RuntimeError("Qualification requires assertions")
    torch.set_num_threads(1)
    print(json.dumps({"environment":qualified_sources(),"torch":torch.__version__,"threads":torch.get_num_threads(),
                      "fixture":{"Z":Z,"N":N,"D":D,"K":K,"IDs":IDS}},allow_nan=False))
    for arm in ("ordinary","all","staggered"):
        print(json.dumps(run_case(arm),allow_nan=False),flush=True)

if __name__=="__main__":
    main()
