"""Compact cold-start language profile. Run under tools/limited_run.py."""
from __future__ import annotations

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))

import argparse
import copy
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
BANK = ("w_ca3_attractors", "w_ca3_sdr", "w_ca3_salience", "sdr_column_usage")


def fingerprint(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype)).encode())
        # Feed the contiguous byte buffer directly. A large live dendritic
        # bank would otherwise require a second, Python-owned copy.
        h.update(a.detach().cpu().contiguous().numpy())
    return h.hexdigest()


def frozen(core):
    loop = core.spiking_language_loop
    mesh = core.moe_cortex.synaptic_mesh
    return fingerprint(loop.mesh_vector_encoder, loop.temporal_encoder,
                       mesh.zone_connection_weights, mesh.recurrent_connection_weights,
                       core.vsa_encoder.w_proj, core.moe_cortex.w_router)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(**values):
    print(json.dumps(values, ensure_ascii=True, allow_nan=False), flush=True)


def build(cfg):
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
    from ziwago.organism.integrated import IntegrationConfig
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.random.default_generator.manual_seed(cfg["seed"])
    random.seed(cfg["seed"])
    core = ZiwagoPureSynapticDialogueOrganismV14(
        ROOT, workers=1, cpu_threads=1, seed=cfg["seed"],
        cortical_shape=(cfg.get("columns", 2), cfg["width"]),
        speech_representation=cfg.get("representation", "population"),
        integration_config=IntegrationConfig(language_full_window=True))
    for col in core.moe_cortex.columns:
        col.dendrite.center_basal_drive = True
    if "onset_code" in cfg:
        core.spiking_language_loop.select_onset_code(cfg["onset_code"])
    if cfg.get("first_event", False):
        core.spiking_language_loop.stop_on_zonal_event = True
    address = cfg.get("address", "bpe")
    if address not in {"bpe", "word-on-empty-v1"}:
        raise ValueError("Unknown CA3 address layout")
    if address == "word-on-empty-v1":
        core.ca3_fragment_address = True
    return core


def imprint(core, pairs):
    from ziwago.cognition.language.parts.banks import ReadoutBanks
    ro = core.dendritic_plateau_readout
    # Match the native clause encoder. No response token is stored in this memory.
    for prompt, _ in pairs:
        ids = core.encode_text(prompt)
        ids = core.clause_content_ids(ids) or ids
        size = len(ro.w_ca3_attractors)
        row = ReadoutBanks._imprint_ca3_pole(ro, core.compute_stimulus_vec64(ids),
                                             core.ca3_sdr_address(prompt, ids), [], 1.0)
        contrast = getattr(core, "ca3_contrast_memory", None)
        if contrast is not None and row == size:
            contrast.bind_new(row, prompt, ro.w_ca3_attractors[row])


def fit(core, cfg, pairs, base=None, *, continuous=False, observer=None, retract=None):
    if base is not None and "experience" in base:
        raise ValueError("This profile requires paired lessons via voice_active.learn to preserve its experience ledger.")
    if base is not None and "statistics" not in base:
        raise ValueError("This profile is inference-only. Recollect training statistics before adapting W.")
    from ziwago.cognition.language.local_projector import LocalProjector
    loop = core.spiking_language_loop
    ro = core.dendritic_plateau_readout
    targets = [core.encode_text(answer) + [core.eos_token_id] for _, answer in pairs]
    if base is not None:
        restore(core, base, "native")
    elif cfg.get("query_preparation_mode") == "phase":
        from ziwago.cognition.language.query_preparation import fit_phase_map
        core.voice_phase_map = fit_phase_map(core, [p for p, _ in pairs])
    loop.ensure_tokens(sorted({t for row in targets for t in row}))
    if not continuous:
        imprint(core, pairs)
    if base is None:
        loop.w_projector.zero_()
        learner = LocalProjector(loop.d_features, loop.token_ids)
    else:
        learner = LocalProjector.resume(loop, base["statistics"])
    if retract is not None:
        learner.retract(retract["features"], retract["targets"])
    before = frozen(core)
    with core.evaluation_context() if continuous else nullcontext():
        collect(core, cfg, pairs, targets, learner, continuous, observer=observer)
    if before != frozen(core):
        raise RuntimeError("Frozen pathways changed during collection")
    learner.commit(loop)
    record(stage="fit", cfg=cfg, train_rows=len(pairs), support=learner.counts.tolist(),
           vocab=len(loop.token_ids), ca3=len(ro.w_ca3_attractors), features=loop.d_features,
           projector=fingerprint(loop.w_projector), frozen=before)
    result = dict(format="mesh-voice-2", architecture_id=loop.architecture_id,
                cfg=cfg, tokenizer=core.tokenizer_sha256, frozen=before,
                ids=list(loop.token_ids), W=loop.w_projector.clone(), statistics=learner.state_dict(),
                memory={k: getattr(ro, k).clone() for k in BANK})
    if getattr(core, "ca3_contrast_memory", None) is not None:
        result.update(format="mesh-voice-3", contrast=core.ca3_contrast_memory.state_dict())
    if "role_basis" in vars(loop):
        result["role_basis"] = {k:v.clone() for k,v in loop.role_basis.items()}
    if "event_correction" in vars(loop):
        result["event_correction"] = loop.event_correction.detach().clone()
    if "partner_gate" in vars(loop):
        result["partner_gate"] = loop.partner_gate.detach().clone()
    if base and "episodes" in base:
        result["episodes"] = dict(base["episodes"])
    if cfg.get("query_preparation_mode") == "phase":
        result["phase_map"] = core.voice_phase_map
    return result


def collect(core, cfg, pairs, targets, learner, continuous, *, observer=None, emit_trace=True,
            release_adaptation=True):
    loop = core.spiking_language_loop
    for (prompt, _), tokens in zip(pairs, targets, strict=True):
        trace = []
        with nullcontext() if continuous else core.evaluation_context():
            if release_adaptation:
                core.moe_cortex.release_fast_spike_adaptation()
            raw = core.compute_stimulus_vec64(core.encode_text(prompt))
            q, poles, _ = core._prepare_language_query(
                prompt, raw, fast=True,
                query_preparation_mode=cfg.get("query_preparation_mode", "native"),
                role_filler_bindings=core.role_filler_binder.extract_slot_bindings(prompt))
            core.son_column.reset_for_new_stimulus(q, initial_epistemic_drive=1.0)
            q = core._decoder_query(q, poles)
            for i, tid in enumerate(tokens):
                ids, scores, out, _ = core._language_token_distribution(
                    q, tokens[:i], i, mesh_recovery_extra_windows=cfg["recovery"])
                if observer is not None:
                    observer(prompt, i, q, out, ids, scores, tid)
                # The distribution creates this step's neural evidence using
                # only the prefix. Present the known teacher token to SON/FO
                # afterward, matching production's post-selection ordering.
                ledger = dict(core.last_chemistry_actuation.get("evidence_ledger", {}) or {})
                event_available = (bool(ids)
                                   and bool(ledger.get("mesh_event_available",
                                                       loop.last_spike_nonzero)))
                channel = dict(ledger.get("channels", {}).get("mesh_decoder", {}) or {})
                ok = False
                if event_available:
                    # Production terminates on EOS before SON/FO observes it;
                    # EOS remains a valid supervised readout target here.
                    if tid != core.eos_token_id:
                        col_rates = core._son_firing_rates_from_output(out)
                        col_som_err = core._son_prediction_errors_from_output(out).to(col_rates.device)
                        col_api_err = col_rates.new_tensor([
                            float(col.dendrite.last_apical_fep_error)
                            for col in core.moe_cortex.columns
                        ])
                        is_boundary = core._mark_fo_phrase_boundary(tid)
                        core.son_column.observe_and_reflect_step(
                            col_firing_rates=col_rates,
                            col_somatic_errors=col_som_err,
                            col_apical_errors=col_api_err,
                            col_gating_weights=out.gating_weights,
                            candidate_token_vec64=core.get_vec64(tid),
                            is_sentence_boundary_punct=is_boundary,
                            tokens_generated_so_far=i + 1,
                            syntax_transition_support=1.0 if i + 1 < 16 else 0.15,
                            domain_conflict_energy=0.0,
                            learn=False,
                        )
                    ok = learner.observe(loop, tid)
                if not emit_trace:
                    continue
                trace.append(dict(target=tid, observed=ok,
                                  ticks=list(loop.last_mesh_vector_tick_ids),
                                  zonal=channel.get("zonal_spikes"),
                                  winners=channel.get("mesh_winners"),
                                  norm=loop.last_feature_norm if event_available else None,
                                  vector=fingerprint(loop.last_features) if event_available else None,
                                  event_available=event_available,
                                  skip_reason=None if event_available else "no_mesh_event",
                                  decision_status=ledger.get("decision_status"),
                                  spike_count=ledger.get("spike_count"),
                                  l5_norm=ledger.get("l5_norm")))
            if not emit_trace:
                continue
            record(stage="capture", prompt=prompt, poles=core.last_selected_ca3_pole_indices,
                   support=getattr(core, "last_cue_support", None),
                   continuous=continuous, trace=trace)


def restore(core, data, control):
    import torch
    loop = core.spiking_language_loop
    version = data["format"]
    if version == "mesh-voice-1":
        architecture = "mesh-contextual-v3-mesh-vector-256-rate-profile"
    elif version in {"mesh-voice-2", "mesh-voice-3", "mesh-voice-paired-1"}:
        architecture = data["architecture_id"]
    else:
        raise ValueError("Unknown voice format")
    if (architecture != loop.architecture_id or data["tokenizer"] != core.tokenizer_sha256
            or data["frozen"] != frozen(core)):
        raise ValueError("Incompatible representation, tokenizer, topology or neural initialization")
    if version == "mesh-voice-paired-1":
        from tools.scalable_reduce import unpack
        compact=data["decoder"]
        if (data["cfg"].get("query_preparation_mode")!="paired"
                or "alignment" not in data["phase_map"]
                or "W" in data or "statistics" in data
                or compact["ids"]!=sorted(core._id_to_token_raw)
                or compact["basis"]["features"]!=loop.d_features):
            raise ValueError("Incomplete paired sensory or full vocabulary profile")
        w=unpack(compact,"cpu")
        if fingerprint(w)!=data["projector_sha"]:
            raise ValueError("Paired decoder fingerprint mismatch")
        data=dict(data,W=w,ids=compact["ids"])
    focus = architecture == getattr(loop,"EVENT_FOCUS",None)
    identity = architecture == getattr(loop,"IDENTITY_TRACE",None)
    detail = identity or architecture == getattr(loop,"DETAIL_TRACE",None)
    scene = architecture == getattr(loop,"SCENE",None)
    partner = scene or detail or focus or architecture == getattr(loop,"PARTNER_TRACE",None)
    if partner:
        from ziwago.cognition.language.partner_trace import validate_gate
        validate_gate(data.get("partner_gate"))
        loop.partner_gate=data["partner_gate"].detach().clone()
        loop.partner_trace.zero_()
    elif "partner_gate" in data:
        raise ValueError("Partner gate requires an event-memory profile")
    if partner or architecture in (getattr(loop,"ROLE_PRODUCT",None),getattr(loop,"ALIGNED_PRODUCT",None)):
        if focus:
            from ziwago.cognition.language.event_focus import validate_focus
            validate_focus(data.get("role_basis"))
        else:
            from ziwago.cognition.language.role_product import validate_product
            validate_product(data.get("role_basis"))
        loop.role_basis = {k:v.detach().clone() for k,v in data["role_basis"].items()}
    elif "role_basis" in data:
        raise ValueError("Unexpected paired role calibration")
    if (partner and not scene) or architecture == getattr(loop,"ALIGNED_PRODUCT",None):
        from ziwago.cognition.language.role_product import validate_transport
        validate_transport(data.get("event_correction"))
        loop.event_correction=data["event_correction"].detach().clone()
    elif "event_correction" in data:
        raise ValueError("Unexpected event correction")
    phase = None
    if data["cfg"].get("query_preparation_mode") in ("phase","paired"):
        from ziwago.cognition.language.query_preparation import validate_phase_map
        phase = validate_phase_map(data.get("phase_map"))
    elif "phase_map" in data:
        raise ValueError("A calibrated phase map requires phase preparation")
    if detail:
        from ziwago.cognition.language.detail_trace import check, validate_basis
        if phase is None:
            raise ValueError("Detail profile requires phase calibration")
        validate_basis(data.get("detail_basis"),len(phase["rms"]))
        if identity:
            from ziwago.cognition.language.identity_field import validate
            validate(data.get("identity_basis"),len(phase["rms"]))
            core.voice_identity_basis={k:v.clone() for k,v in data["identity_basis"].items()}
        elif "identity_basis" in data:
            raise ValueError("Unexpected identity geometry")
        check(data.get("detail_gate"), (129,3))
        loop.detail_pooling = data.get("detail_pooling","mean")
        if loop.detail_pooling not in ("mean","sum"):
            raise ValueError("Invalid detail pooling")
        core.voice_detail_basis = {k:v.clone() for k,v in data["detail_basis"].items()}
        loop.detail_gate.copy_(data["detail_gate"])
        loop.detail_trace.zero_()
        loop.detail_pending.zero_()
    elif "detail_basis" in data or "detail_gate" in data:
        raise ValueError("Incompatible detail profile")
    contrast = None
    if version == "mesh-voice-3":
        from ziwago.cognition.language.contrast_memory import ContrastMemory
        contrast = ContrastMemory.restore(data["memory"]["w_ca3_attractors"], data["contrast"])
    elif control == "no-contrast" or "contrast" in data:
        raise ValueError("CA3 contrasts require a v3 profile")
    if control in {"no-history", "no-post", "rotate-ff"}:
        if not hasattr(loop, "trace_control"):
            raise ValueError("Trace control requires coincidence representation")
        loop.trace_control = control
    if control in {"first-event", "full-window"}:
        if not hasattr(loop, "stop_on_zonal_event") or not data["cfg"]["recovery"]:
            raise ValueError("Dwell control requires coincidence and bounded recovery")
        loop.stop_on_zonal_event = control == "first-event"
    loop.ensure_tokens(data["ids"])
    if loop.w_projector.shape != data["W"].shape or not torch.isfinite(data["W"]).all():
        raise ValueError("Invalid projector")
    loop.w_projector.copy_(data["W"])
    if phase is not None or hasattr(core, "voice_phase_map"):
        core.voice_phase_map = phase
    if control != "no-memory":
        for key in BANK:
            setattr(core.dendritic_plateau_readout, key, data["memory"][key].clone())
    if contrast is not None or hasattr(core, "ca3_contrast_memory"):
        core.ca3_contrast_memory = None if control in {"no-memory", "no-contrast"} else contrast
        core.last_cue_support = None
    if control == "adaptive":
        core.life.cfg.language_full_window = False
    elif control == "uncentered":
        for column in core.moe_cortex.columns:
            column.dendrite.center_basal_drive = False
    elif control == "last-window":
        # Same physical computation. Ablate only the temporal evidence that
        # SLL can see, without modifying the cortical result or its clock.
        original = loop.cortical_features
        def last_window(out, mode=None):
            view = copy.copy(out)
            last = int(core.life.cfg.ticks_per_token)
            view.zone_event_frames = view.zone_event_frames[-last:]
            view.spike_count_window = view.spike_count_window[-last:]
            return original(view, mode)
        loop.cortical_features = last_window
    if control == "permute-W":
        loop.w_projector.copy_(loop.w_projector.roll(1, dims=1))
    record(stage="loaded", cfg=data["cfg"], architecture=architecture, control=control, frozen=frozen(core),
           projector=fingerprint(loop.w_projector), vocab=len(loop.token_ids))


def generate(core, prompt, cfg, max_tokens, *, continuous=False):
    with nullcontext() if continuous else core.evaluation_context():
        r = core.pure_neural_generate_response(
            prompt, max_tokens=max_tokens, mesh_recovery_extra_windows=cfg["recovery"],
            query_preparation_mode=cfg.get("query_preparation_mode", "native"),
            release_adaptation=cfg.get("release_adaptation", True),
            use_ngrams=False, beam_width=1, branch_factor=1)
        if r["generation_finish_reason"] == "observed_memory_recall":
            raise ValueError("Prompt took the dialogue history route outside this neural experiment")
        return dict(prompt=prompt, answer=r["pure_weight_generated_response"],
                    support=getattr(core, "last_cue_support", None),
                    adaptation=r.get("cortical_fast_adaptation_release"),
                    finish=r["generation_finish_reason"], poles=core.last_selected_ca3_pole_indices,
                    resonance=core.last_selected_ca3_pole_resonances,
                    ids=r["selected_decoder_decision_token_ids"],
                    ticks=[e["adaptive_dwell"].get("recovery_total_ticks", e["adaptive_dwell"].get("actual_ticks"))
                           for e in r["token_evidence_trace"]],
                    spikes=[e["channels"]["mesh_decoder"]["zonal_spikes"] for e in r["token_evidence_trace"]],
                    winners=[e["channels"]["mesh_decoder"]["mesh_winners"] for e in r["token_evidence_trace"]])


def verify_limiter():
    import psutil
    for proc in psutil.Process().parents()[:3]:
        if any(Path(part).name == "limited_run.py" for part in proc.cmdline()):
            return
    raise RuntimeError("Start through tools/limited_run.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "ask", "score"])
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--base", type=Path, help="fit only: append examples without replay")
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--columns", type=int, choices=range(2, 17),
                        help="Initial fit only. The router still recruits two experts per tick.")
    parser.add_argument("--representation", choices=["population", "coincidence"],
                        help="Initial fit only. Other commands inherit the saved representation.")
    parser.add_argument("--query-mode", choices=["native", "consistent", "phase"],
                        help="Initial fit only. Use the same query route for teaching and decoding.")
    parser.add_argument("--first-event", action="store_true",
                        help="Initial coincidence fit only. End dwell after the first real zonal winner.")
    parser.add_argument("--recovery", type=int, default=6)
    parser.add_argument("--delivery", choices=("native","last-arbor","last-cohort"),
                        default="native", help="Experimental last-window FF routing for frozen decoding")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--continuous", action="store_true",
                        help="Carry physiological state across prompts within the evaluation")
    parser.add_argument("--rest-ticks", type=int, default=0,
                        help="Zero-input physical ticks between prompts in a continuous score or ask")
    parser.add_argument("--control", choices=["native", "no-memory", "no-contrast", "adaptive", "permute-W",
                                              "no-history", "no-post", "rotate-ff", "first-event", "full-window",
                                              "uncentered", "last-window"], default="native")
    args = parser.parse_args()
    if (args.representation or args.columns or args.query_mode) and (args.action != "fit" or args.base):
        parser.error("--columns, --query-mode and --representation require an initial fit")
    if args.first_event and (args.representation != "coincidence" or not args.recovery):
        parser.error("--first-event needs --representation coincidence and bounded recovery")
    if args.action == "fit" and args.control != "native":
        parser.error("--control applies only to free generation")
    if args.rest_ticks and (not args.continuous or args.action == "fit" or args.rest_ticks < 0):
        parser.error("--rest-ticks requires --continuous with ask or score")
    if args.delivery != "native" and args.action == "fit":
        parser.error("--delivery is for frozen decoding only")
    if args.action == "ask" and not args.prompt:
        parser.error("ask needs --prompt")
    if args.action == "fit" and args.model.exists():
        parser.error("Choose a new file to preserve existing weights")
    if args.base and (args.action != "fit" or not args.data):
        parser.error("--base requires fit with explicit new --data")
    if args.action == "fit" and args.continuous and not args.base:
        parser.error("Continuous rehearsal requires a calibrated --base with existing CA3 poles")
    sys.path.insert(0, str(ROOT))
    verify_limiter()
    # This CLI builds a single-threaded CPU profile. Bound the native
    # pools before Torch/NumPy initialize them, within this child only.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import torch
    torch.set_grad_enabled(False)
    if args.action == "fit":
        base = torch.load(args.base, map_location="cpu", weights_only=True) if args.base else None
        cfg = base["cfg"] if base else dict(seed=args.seed, width=args.width, columns=args.columns or 2,
                                            recovery=args.recovery, first_event=args.first_event,
                                            representation=args.representation or "population")
        if args.query_mode:
            cfg["query_preparation_mode"] = args.query_mode
        pairs = read(args.data or (Path(__file__).resolve().parents[2] / "tools" / "voice_train.json"))
        if not pairs or not all(len(pair) == 2 and all(isinstance(s, str) and s.strip()
                                                   for s in pair) for pair in pairs):
            parser.error("Expected non-empty input and response pairs")
        data = fit(build(cfg), cfg, pairs, base, continuous=args.continuous)
        with args.model.open("xb") as f:
            torch.save(data, f)
        return
    data = torch.load(args.model, map_location="cpu", weights_only=True)
    core = build(data["cfg"])
    restore(core, data, args.control)
    rows = ([(p, None) for p in args.prompt] if args.action == "ask"
            else read(args.data or (Path(__file__).resolve().parents[2] / "tools" / "voice_eval.json")))
    with core.evaluation_context() if args.continuous else nullcontext():
        evaluate(core, rows, data["cfg"], args)


def evaluate(core, rows, cfg, args):
    n = exact = first = eos = 0
    for index, (prompt, expected) in enumerate(rows):
        if index and args.rest_ticks:
            def resting_gap():
                return [float((col.pyr.v_s - col.pyr.cfg.e_l).abs().mean())
                        for col in core.moe_cortex.columns]
            start = int(core.chemistry.tick)
            gap = resting_gap()
            core.step(dt_ms=args.rest_ticks)
            record(stage="rest", start=start, end=int(core.chemistry.tick),
                   gap_before=gap, gap_after=resting_gap())
        if args.delivery == "native":
            result = generate(core, prompt, cfg, args.max_tokens, continuous=args.continuous)
        else:
            from ziwago.cortex.afferent_delivery import delivery_experiment
            with delivery_experiment(core,args.delivery) as samples:
                result = generate(core, prompt, cfg, args.max_tokens, continuous=args.continuous)
            moved = [s for s in samples if s["moved"] > 0]
            result.update(delivery=args.delivery, recovery=cfg["recovery"],
                          moved_column_ticks=len(moved),wakes=sum(s["wakes"] for s in moved),
                          max_layer_error=max((s["layer_error"] for s in samples),default=0))
        if expected is not None:
            gold = core.encode_text(expected) + [core.eos_token_id]
            n += 1
            first += result["ids"][:1] == gold[:1]
            exact += result["ids"] == gold
            eos += result["finish"] == "learned_eos"
            result.update(expected=expected, gold=gold, exact=result["ids"] == gold)
        record(stage="free", continuous=args.continuous, **result)
    if n:
        record(stage="score", scored=n, first=first, exact_with_eos=exact, learned_eos=eos)


if __name__ == "__main__":
    main()
