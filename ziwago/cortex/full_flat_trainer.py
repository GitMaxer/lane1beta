"""Portable full-Flat bulk trainer, operating exclusively on a paused receiver.

No loader or dataset/account-specific dependencies. The caller must supply the
actual initialized Flat and its verified original-token corpus; the trainer
does not reconstruct a receiver from a seed or change its native vocabulary.
Reduced dynamics are approximate. Every learned tensor lifts to native owners;
a candidate is NOT a live acceptance receipt.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import torch
import torch.nn.functional as F

from ziwago.cortex.grouped_external_cortex import GroupedExternalCortex
from ziwago.cortex.reduced_mesh_readout import ReducedMeshReadout
from ziwago.cognition.language.sll_bulk_objective import exact_chunked_loss, score_full_vocab
from ziwago.cognition.language.sll_corpus import DocumentWindows, ContextDocumentWindows, iter_document_batches
from ziwago.organism.native_slot_bundle import export_native_bundle, make_native_bundle

VOCAB = 50257


@dataclass(frozen=True)
class FlatFitConfig:
    groups: int = 64
    batch_size: int = 16
    sequence_length: int = 64
    target_positions: int = 20_000_000
    max_seconds: float = 9000.
    lr: float = .002
    train_scale: float = 8.
    backend: str = "dense_amp"
    chunk: int = 4096
    heldout_batches: int = 8
    trainer_seed: int = 42
    alignment_weight: float = .25
    alignment_interval: int = 16
    context_tokens: int = 0
    recurrent_backend: str = "factorized"
    recompute_recurrence: bool = False
    alignment_mode: str = "uniform"

    def validate(self):
        for name in ("groups", "batch_size", "sequence_length", "target_positions",
                     "chunk", "heldout_batches", "alignment_interval"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.trainer_seed) is not int:
            raise ValueError("Trainer seed must be explicit")
        for value in (self.max_seconds, self.lr, self.train_scale):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Invalid training budget or learning scale")
        if not math.isfinite(self.alignment_weight) or self.alignment_weight < 0:
            raise ValueError("Invalid alignment weight")
        if type(self.context_tokens) is not int or self.context_tokens<0:
            raise ValueError("Invalid context length")
        if self.recurrent_backend not in ("factorized","composed"):
            raise ValueError("Unknown recurrent backend")
        if type(self.recompute_recurrence) is not bool:
            raise ValueError("Recomputation must be explicit")
        if self.alignment_mode not in ("uniform","balanced_zone"):
            raise ValueError("Unknown native alignment mode")
        if self.backend not in ("dense_amp", "exact_chunked"):
            raise ValueError("Unknown objective backend")


def causal_afferents(table, x, mask):
    """Fixed native VSA only, with causal prefix averaging; never target IDs."""
    v = F.normalize(table[x], dim=-1, eps=1e-6) * mask.unsqueeze(-1)
    h = F.normalize(v.cumsum(1), dim=-1, eps=1e-6)
    return F.normalize(v + h, dim=-1, eps=1e-6) * mask.unsqueeze(-1)


def _trim_mask(mask, remaining):
    """Cap attempted positions exactly, including the final partial batch."""
    if remaining <= 0:
        return torch.zeros_like(mask)
    return mask & (mask.flatten().long().cumsum(0).reshape_as(mask) <= remaining)


def _batch_masks(batch, device):
    if len(batch)==3:
        x,y,scored=batch
        valid=scored
    elif len(batch)==4:
        x,y,valid,scored=batch
    else:
        raise ValueError("Unknown document window format")
    return tuple(t.to(device) for t in (x,y,valid,scored))


def _external_features(model,head,u,recompute=False):
    def forward(aff):
        act,gates=model(aff)
        features,events,_=head.features(act,gates,aff)
        return features,events
    if recompute:
        from torch.utils.checkpoint import checkpoint
        # The reduced graph is deterministic, and no native state is read
        # during this forward. Recompute the same recurrence for backward.
        return checkpoint(forward,u,use_reentrant=False,preserve_rng_state=False)
    return forward(u)


def _reduce_metrics(model, head, table, inverse, batches, device, chunk, limit):
    attempted = eventful = correct = 0
    nll_sum = 0.
    with torch.no_grad():
        for i, batch in enumerate(batches):
            if i >= limit:
                break
            x,y,valid,mask=_batch_masks(batch,device)
            u=causal_afferents(table,x,valid)
            features,events=_external_features(model,head,u)
            n = int(mask.sum())
            if not n:
                continue
            # Every position counts, including eventless uniform predictions.
            r = score_full_vocab(features[mask], head.projector, inverse[y[mask]], chunk)
            attempted += n
            eventful += int((events & mask).sum())
            correct += r["correct"]
            nll_sum += r["mean_nll"] * n
    if not attempted:
        raise ValueError("Empty heldout stream")
    return {"positions": attempted, "eventful_positions": eventful,
            "correct": correct, "mean_nll": nll_sum / attempted}


def balanced_zone_mse(predicted,observed,*,exposed=None):
    """Equal zone and observed activity-class weight; preserve true silence.

    Rates are [T,Z,G]. Avoid dilution by long silent stretches or frequently
    routed zones. A class absent in a zone contributes no fictitious target.
    This is train-only surrogate alignment, not a measured live corridor.
    """
    if predicted.shape!=observed.shape or predicted.ndim!=3:
        raise ValueError("Expected matched [T,Z,G] rates")
    err=(predicted.float()-observed.float()).square().mean(-1)
    active=observed.abs().sum(-1)>0
    if exposed is None:
        silent=~active
    else:
        if (not torch.is_tensor(exposed) or exposed.dtype!=torch.bool or exposed.shape!=active.shape
                or exposed.device!=active.device or not bool(exposed.any())
                or bool((active&~exposed).any())):
            raise ValueError("Invalid native exposure: dormant is not observed silence")
        silent=exposed&~active
    count=torch.stack((active.sum(0),silent.sum(0)))
    total=torch.stack(((err*active).sum(0),(err*silent).sum(0)))
    present=count>0
    per_zone=(total/count.clamp_min(1)).sum(0)/present.sum(0).clamp_min(1)
    return per_zone.mean() if exposed is None else per_zone[present.any(0)].mean()


def _validate_calibration(calibration, export, corpus, device):
    """Sparse native teacher captures only; provenance is caller-supplied."""
    if calibration is None:
        return []
    if (calibration.get("runtime_sha256") != export["original"]["runtime_sha256"] or
            calibration.get("train_token_sha256") != corpus["train"]["token_sha256"]):
        raise ValueError("Calibration must identify the exact receiver and fit corpus")
    z,n=export["original"]["topology"]
    result=[]
    for aff,features,rates in calibration["traces"]:
        if (aff.ndim!=2 or aff.shape[1]!=64 or not len(aff) or
                features.shape!=(len(aff),516) or rates.shape!=(len(aff),z,n) or
                not all(t.is_floating_point() and torch.isfinite(t).all() for t in (aff,features,rates)) or
                bool(((rates<0)|(rates>1)).any())):
            raise ValueError("Invalid native calibration trace")
        result.append(tuple(t.detach().to(device=device,dtype=torch.float32) for t in (aff,features,rates)))
    if not result:
        raise ValueError("Empty declared calibration")
    return result


def fit_full_flat(core, corpus, *, config=FlatFitConfig(), device="cuda", emit=None, calibration=None):
    """Return exact source export, native proposal, and measured surrogate report.

    Corpus is a DocumentWindows directory. It must use the exact receiver's
    complete 50,257-ID tokenizer. Native calibration/retention and free
    generation must be evaluated separately. No global RNG reseeding or
    corpus-dependent modifications to the original are performed.
    """
    config.validate()
    device = torch.device(device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Unavailable training device")
    emit = emit or (lambda _row: None)
    if config.context_tokens:
        train=ContextDocumentWindows(corpus,"train",config.sequence_length,context_tokens=config.context_tokens)
        held=ContextDocumentWindows(corpus,"heldout",config.sequence_length,context_tokens=config.context_tokens)
    else:
        train=DocumentWindows(corpus,"train",config.sequence_length)
        held=DocumentWindows(corpus,"heldout",config.sequence_length)
    if train.manifest != held.manifest or train.manifest["tokenizer_sha256"] != core.tokenizer_sha256:
        raise ValueError("Corpus/receiver tokenizer mismatch")
    loop = core.spiking_language_loop
    ids = list(loop.token_ids)
    if (len(ids) != VOCAB or set(ids) != set(range(VOCAB)) or
            loop.token_to_col != {t:i for i,t in enumerate(ids)}):
        raise ValueError("Explicit native full-vocabulary registration required before export")
    original = export_native_bundle(core)
    traces = _validate_calibration(calibration, original, train.manifest, device)
    tick = core.chemistry.tick
    # Detached source-fixed geometry. Original stays on its current device.
    model = GroupedExternalCortex.from_cortex(core.moe_cortex, groups=config.groups,recurrent_backend=config.recurrent_backend).to(device)
    head = ReducedMeshReadout(core.moe_cortex.synaptic_mesh, loop, groups=config.groups).to(device)
    with torch.no_grad():
        encoder=core.vsa_encoder
        compile_table=getattr(encoder,"compile_cortical_table",None)
        if callable(compile_table):
            table=compile_table(range(VOCAB)).detach().float()
            # A different encoder implementation must not silently change
            # coordinate semantics. Compare deterministic native samples.
            check_ids=sorted({0,VOCAB-1,*range(0,VOCAB,max(1,VOCAB//32))})
            reference=torch.stack([encoder.project_token_to_cortex(i).detach().float()
                                   for i in check_ids])
            if not torch.equal(table[check_ids],reference):
                raise ValueError("Compiled VSA table differs from native projection")
        else:
            table=torch.stack([encoder.project_token_to_cortex(i).detach().float().cpu()
                               for i in range(VOCAB)])
        table=table.to(device)
    if table.shape != (VOCAB,64) or not torch.isfinite(table).all():
        raise ValueError("Invalid original VSA table")
    inverse = torch.empty(VOCAB, dtype=torch.long, device=device)
    inverse[torch.tensor(ids, device=device)] = torch.arange(VOCAB, device=device)
    named = dict(model.named_parameters())
    named.update({"mesh.zone_logits":head.zone_logits,"mesh.rec_logits":head.rec_logits})
    initial = {k:p.detach().clone() for k,p in named.items()}
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW([
        {"params":model.parameters(), "lr":config.lr*.1},
        {"params":[head.zone_logits, head.rec_logits], "lr":config.lr*.1},
        {"params":[head.projector], "lr":config.lr}], weight_decay=0.,
        fused=device.type=="cuda")
    amp = device.type=="cuda" and config.backend=="dense_amp"
    scaler = torch.amp.GradScaler("cuda",enabled=amp)
    def evaluate():
        return _reduce_metrics(model, head, table, inverse,
            iter_document_batches(held,config.batch_size,seed=config.trainer_seed+1),
            device,config.chunk,config.heldout_batches)
    before = evaluate()
    emit({"stage":"external_baseline", **before})
    start=time.monotonic()
    attempted=accepted=eventful_accepted=steps=updates=skipped=0
    for batch in iter_document_batches(train,config.batch_size,seed=config.trainer_seed):
        if attempted>=config.target_positions or time.monotonic()-start>=config.max_seconds:
            break
        x,y,valid,mask=_batch_masks(batch,device)
        mask=_trim_mask(mask,config.target_positions-attempted)
        n=int(mask.sum())
        if not n:
            continue
        attempted+=n
        steps+=1
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=amp):
            u=causal_afferents(table,x,valid)
            features,events=_external_features(model,head,u,config.recompute_recurrence)
            active=events&mask
            n_event=int(active.sum())
            if config.backend=="exact_chunked":
                loss=exact_chunked_loss(features[mask].float()*config.train_scale,
                    head.projector,inverse[y[mask]],chunk=config.chunk)
            else:
                logits=features[mask]@head.projector
                loss=F.cross_entropy(logits.float()*config.train_scale,inverse[y[mask]])
            if traces and config.alignment_weight and (steps-1)%config.alignment_interval==0:
                aff,observed,rates=traces[((steps-1)//config.alignment_interval)%len(traces)]
                predicted,route=model(aff[None])
                aligned,_,_=head.features(predicted,route,aff[None])
                z,width=original["original"]["topology"]
                rate_target=rates.reshape(len(aff),z,width//config.groups,config.groups).mean(2)
                rate_loss=(balanced_zone_mse(predicted[0],rate_target) if config.alignment_mode=="balanced_zone"
                           else F.mse_loss(predicted[0].float(),rate_target))
                loss=loss+config.alignment_weight*(F.mse_loss(aligned[0].float(),observed)+rate_loss)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite external loss")
        # A wholly eventless batch produces no learning signal. It is an
        # attempted position, never progress or a nominal optimizer update.
        if n_event:
            oldscale=scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            if bool(torch.isfinite(norm)) and float(norm)>0.:
                scaler.step(opt)
                scaler.update()
                ok=scaler.get_scale()>=oldscale
            else:
                scaler.update(new_scale=max(oldscale*.5,1.)) if amp else None
                ok=False
            if ok:
                head.project_native_()
                accepted+=n
                eventful_accepted+=n_event
                updates+=1
            else:
                skipped+=1
        else:
            skipped+=1
        if core.chemistry.tick!=tick:
            raise RuntimeError("Receiver advanced during external training")
        if steps==1 or steps%50==0:
            emit({"stage":"external_train","step":steps,"updates":updates,"skipped":skipped,
                  "attempted_positions":attempted,"accepted_batch_positions":accepted,
                  "accepted_eventful_positions":eventful_accepted,"loss_scaled":float(loss.detach()),
                  "elapsed_seconds":time.monotonic()-start,"native_physical_tick_unchanged":True})
    if not updates or not eventful_accepted:
        raise RuntimeError("No learning-bearing external update")
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    seconds=time.monotonic()-start
    after=evaluate()
    proposed={f"cortex/{z}":weights for z,weights in model.candidate_slow_weights().items()}
    proposed.update(head.candidates())
    from ziwago.organism.trainer_handoff import data_sha256
    changed=[s for s,w in proposed.items() if data_sha256(w)!=data_sha256(original["weights"][s])]
    candidate=make_native_bundle(original,proposed,learning_rule_id="external_grouped_recurrent_bptt_v2",
                                 live_refinement_mode="chemistry_gain_only")
    # Full source identity, not merely the physical clock.
    if export_native_bundle(core)["export_sha256"]!=original["export_sha256"]:
        raise RuntimeError("Receiver changed during external training")
    zone_observations=[0]*original["original"]["topology"][0]
    for _,_,rates in traces:
        counts=(rates.abs().sum(-1)>0).sum(0).cpu().tolist()
        zone_observations=[a+int(b) for a,b in zip(zone_observations,counts)]
    report={"stage":"external_complete","status":"NOT_ACCEPTED","before":before,"after":after,
        "attempted_positions":attempted,"accepted_batch_positions":accepted,
        "accepted_eventful_positions":eventful_accepted,"updates":updates,"skipped":skipped,
        "fit_seconds":seconds,"eventful_positions_per_second":eventful_accepted/max(seconds,1e-9),
        "changed_slots":changed,"actual_native_ticks":0,"x":None,
        "parameter_max_abs_delta":{k:float((p.detach()-initial[k]).abs().max()) for k,p in named.items()},
        "calibration_positions":sum(len(t[0]) for t in traces),
        "calibration_active_steps_per_zone":zone_observations,
        "calibration_zones_with_activity":sum(n>0 for n in zone_observations),
        "alignment_mode":config.alignment_mode,
        "calibration_provenance":"caller-supplied train-only native teacher captures; not independent evidence",
        "corpus":train.manifest,"backend":config.backend,
        "context_tokens":config.context_tokens,"recurrent_backend":config.recurrent_backend,
        "recompute_recurrence":config.recompute_recurrence,
        "scope":"approximate external dynamics; no native language/retention claim"}
    emit(report)
    return original,candidate,report
