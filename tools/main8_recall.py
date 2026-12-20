"""Probe the archived Main8 CA3/readout path in isolation, on CPU.

Run through tools/limited_run.py --ram-pct 13 --cpu-pct 30, with -I -B.
The default path emits only greedy dendritic tokens. --archive-beam also
runs Main8's original PC, repetition controls, SON and BA44 assembler for
comparison. That path uses frozen column observations from the checkpoint,
without allocating or ticking the 16-column MoE. Neither path calls chat(),
learns weights, consults an answer file or feeds a token to modern Ziwago.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {
    "v16": ("ziwago_v16_0_10B_omniscient_master (1).pt",
            "2aa72e5b580b1d5f5cd8f934e1b6fd5e2edf3fefb470a115b52289da44cc8c38"),
    "v18": ("ziwago_v18_1_genesis_omniscient_master.pt",
            "640cf045789d1ec849604533f79adb853d705f483d0a801b313e7291ad929864"),
    "master": ("ziwago_v18_1_genesis_omniscient_master (1).pt",
               "cb97c8691869af0655b144bf56e904bfb6cae78d8f8eb2213b282441d76592e0"),
}


def build_reader(old, project, payload):
    """Construct only the components consumed by Main8 clause recall."""
    vocab = project / "data/gpt2/vocab.json"
    merges = project / "data/gpt2/merges.txt"
    info = old.validate_self_contained_checkpoint(
        payload, expected_tokenizer_sha256=old.compute_tokenizer_sha256(vocab, merges))
    old._init_bpe_worker(str(vocab), str(merges))
    cls = old.ZiwagoPureSynapticDialogueOrganismV14
    reader = cls.__new__(cls)
    reader.seed = int(payload["seed"])
    reader._vec64_cache = {}
    enc = old.CompositionalVSABPEEncoder(str(vocab), str(merges), seed=reader.seed)
    vsa = payload["vsa_encoder_state"]
    enc.hashed_sdr.micro_weights = vsa["micro_weights"]
    enc.base_active_bins = vsa["base_active_bins"]
    enc.w_proj = vsa["w_proj"]
    reader.vsa_encoder = enc
    reader._id_to_token_raw = enc.id_to_token
    reader.role_filler_binder = old.ThetaGammaRoleFillerBinder()
    reader.dialogue_state = old.ConversationalDialogueState()
    reader.dialogue_state.load_state_dict(payload["conversational_state"])
    bank = old.DendriticPlateauMatrixReadout(
        allocate_initial_bank=False, low_memory_inference=True)
    for key in ("w_dend_out", "w_core_dend_out", "w_swr_dend_out"):
        if payload[key].dtype != old.torch.float32 or payload[key].shape != (8192, len(payload["col_to_tok"])):
            raise ValueError(f"Unexpected Main8 matrix {key}")
    bank.load_state_dict(payload, copy_active_weights=False)
    reader.dendritic_plateau_readout = bank
    return reader, info


def decode(reader, ids):
    return "".join(reader.decode_token(i) for i in ids).strip()


def greedy(reader, pole, limit):
    """Use the archived prefix convention and no score corrections."""
    ids, margins = [], []
    for pos in range(limit):
        prefix = [reader.get_vec64(ids[-k]) if len(ids) >= k else pole for k in (3, 2, 1)]
        scores = reader.dendritic_plateau_readout.predict_next_token_scores(*prefix, pos, pole)
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        margins.append(scores[first] - scores[second])
        ids.append(first)
        # Legacy training uses sentence punctuation. Report it as a boundary,
        # never as a learned EOS. The length cap is per recalled pole.
        if reader.decode_token(first).strip().endswith((".", "!", "?")):
            break
    return {"ids": ids, "text": decode(reader, ids), "margins": margins}


def archive_beam(old, reader, payload, prompt, poles, limit):
    """Reconstruct the archived clause beam and report each transformation."""
    from neuroweave10.cortex.moe_cortex import DiscretePredictiveCodingBarrier

    observations = payload["moe_cortex_state"]
    columns = [
        SimpleNamespace(dendrite=SimpleNamespace(
            last_somatic_fep_error=somatic, last_apical_fep_error=apical))
        for somatic, apical in zip(observations["col_somatic_errors"],
                                   observations["col_apical_errors"], strict=True)]
    reader.moe_cortex = SimpleNamespace(
        columns=columns, n_columns=len(columns), _last_col_spikes=observations["last_col_spikes"],
        discrete_pc_barrier=DiscretePredictiveCodingBarrier(binary_threshold=0.82, epistemic_floor=0.18))
    reader.pc_readout = old.PredictiveCodingCorticalReadout.__new__(old.PredictiveCodingCorticalReadout)
    reader.pc_readout.token_embed = payload["token_embed"]
    reader.pc_readout.w_readout = payload["w_readout"]
    reader.son_column = old.SONReflectiveColumn(seed=reader.seed + 1400)
    for name in ("w_basal_son", "w_apical_son", "w_rec_son", "v_son"):
        setattr(reader.son_column, name, payload["son_motor_state"][name].clone())
    reader.son_column.reset_for_new_stimulus(poles[0])
    bridge = old.BA44AttractorSyntaxBridge(seed=reader.seed + 1444)
    bridge.initialize_synaptic_connectors(
        reader.encode_text, reader.decode_token, reader.get_vec64, reader.vsa_encoder.vocab)
    bridge.w_ba44_bridge = payload["w_ba44_bridge"]
    reader.ba44_syntax_bridge = bridge
    reader.last_reafferent_stranger_interventions = 0
    stimuli = reader.encode_text(prompt)
    parts, rows = [], []
    for pole in poles:
        ids, support, stopped = reader._synthesize_single_beam_from_weights_only(
            pole, old.F.normalize(old.torch.roll(pole, 1), dim=-1),
            onset_pair=(0, 0), max_tokens=limit, use_ngrams=False)
        shifted = bridge.apply_tpj_deictic_perspective_shift(ids, stimuli, reader.decode_token)
        rows.append({"ids": ids, "text": decode(reader, ids), "support": support,
                     "stopped": stopped, "after_tpj": shifted})
        if shifted not in parts:
            parts.append(shifted)
    output = parts[0]
    connector = None
    if len(parts) == 2:
        connector, link_ids, _ = bridge.select_bridge_tokens_between_attractors(
            poles[0], poles[1], stimuli, reader.get_vec64)
        joined = bridge.bridge_two_attractor_clauses_in_ba44(
            parts[0], parts[1], link_ids, reader.decode_token, connector, stimuli)
        output = bridge.apply_tpj_deictic_perspective_shift(joined, stimuli, reader.decode_token)
    return {"clauses": rows, "connector": connector, "ids": output, "text": decode(reader, output),
            "barrier_interventions": reader.last_reafferent_stranger_interventions,
            "moe_observations": "checkpoint_only", "use_ngrams": False,
            "grammar_filter": False, "arcuate_injection": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main8", type=Path, default=ROOT.parent / "Ziwago-main8")
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, default="v16")
    parser.add_argument("--prompt", action="append", required=True)
    parser.add_argument("--max-tokens", type=int, default=44)
    parser.add_argument("--archive-beam", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    project = args.main8.resolve(strict=True)
    output = args.report.resolve()
    if not output.is_relative_to(ROOT) or output.is_relative_to(project) or output.exists():
        parser.error("Choose a new report in the current project")
    if not 1 <= args.max_tokens <= 64 or any(not p.isascii() or not p.strip() for p in args.prompt):
        parser.error("Main8 requires ASCII input and a per-clause limit in [1,64]")
    sys.path.insert(0, str(ROOT / "reports/speech/ZIWAGO-V7_lab"))
    from run_v7_paired_generation import verify_limiter
    limiter = verify_limiter()
    name, expected = CHECKPOINTS[args.checkpoint]
    path = project / "Produce/checkpoints" / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Main8 checkpoint SHA-256 mismatch")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from ziwago.organism_core import _readonly_checkpoint_mapping
    sys.path.insert(0, str(project))
    import train_ziwago_v14_pure_synaptic_dialogue as old
    if Path(old.__file__).resolve().parent != project:
        raise ImportError("Main8 source mismatch")
    with _readonly_checkpoint_mapping():
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    with torch.no_grad():
        reader, info = build_reader(old, project, payload)
        report = {"checkpoint": name, "sha256": expected, "version": payload["version"],
                  "validation": info, "limiter": limiter, "max_tokens_per_clause": args.max_tokens,
                  "ca3_poles": len(payload["w_ca3_attractors"]), "runs": []}
        for prompt in args.prompt:
            poles = reader.compute_clause_attractor_poles(prompt)
            row = {"prompt": prompt, "poles": reader.last_selected_ca3_pole_indices,
                   "resonance": reader.last_selected_ca3_pole_resonances,
                   "greedy_clauses": [greedy(reader, pole, args.max_tokens) for pole in poles]}
            if args.archive_beam:
                row["archive_beam"] = archive_beam(old, reader, payload, prompt, poles, args.max_tokens)
            report["runs"].append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
