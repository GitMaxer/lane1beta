"""Small isolated CPU experiment. Never loads, migrates or writes a Flat checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import psutil
import torch
from torch.nn import functional as F

from tools.probes.amnl_lattice import Lattice, digest
from tools.probes.amnl_panel import (
    GENERAL,
    PAIRS,
    SEEDS,
    TEACH,
    Codec,
    gpt2,
)
from ziwago.app.data import TokenizedDialogPair
from ziwago.app.tokenizer import _GPT2_BYTE_DECODER, _GPT2_BYTE_ENCODER
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.organism.integrated import IntegrationConfig

BUDGET = 160
STAGES = ("input", "ca3", "mesh", "decoder")
ASSETS = {
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
}


def load_codec(folder, name):
    if name == "bytes":
        return Lattice()
    if name == "GPT2":
        return gpt2()
    data = (folder / (name + ".json")).read_bytes()
    if (
        digest(data)
        != json.loads((folder / "lexical.json").read_text())["arms"][name]["sha"]
    ):
        raise ValueError("model digest mismatch")
    if name == "amnl":
        return Lattice.loads(data)
    from tokenizers import Tokenizer

    model = Tokenizer.from_str(data.decode())
    units = [
        bytes(ord(c) - 0xE000 for c in model.id_to_token(i))
        for i in range(model.get_vocab_size())
    ]
    return Codec(
        units, lambda raw: model.encode("".join(chr(0xE000 + b) for b in raw)).ids, data
    )


def bins(raw):
    """Fixed 8x5 sparse VSA keyed by exact bytes, independent of tokenizer and ID order."""
    material = hashlib.shake_256(b"AMNL1" + raw).digest(64)
    result = []
    for block in range(8):
        selected = set()
        for b in material[block * 8 : block * 8 + 5]:
            while b in selected:
                b = (b + 1) % 256
            selected.add(b)
        result.extend(block * 256 + i for i in sorted(selected))
    return result


class Probe(Flat):
    external_codec = None
    capture = False

    def install(self, codec):
        if self.external_codec is None:
            self.external_gpt = {
                bytes(_GPT2_BYTE_DECODER[c] for c in s): i
                for i, s in self._id_to_token_raw.items()
                if i != self.eos_token_id
            }
            self._vec64_cache.clear()
            self._decoded_token_cache.clear()
            self.online_learning_enabled = False
            self.ba44_syntax_enabled = False
            self.spiking_language_loop.set_token_code_provider(self.code)
        elif tuple(codec.units[: len(self.external_codec.units)]) != tuple(
            self.external_codec.units
        ):
            raise ValueError("non-append migration")
        self.external_codec = codec
        # Identical surfaces use the original GPT address whenever one exists.
        self.external_bridge = [
            self.external_gpt.get(b, 50257 + i) for i, b in enumerate(codec.units)
        ]
        self.external_surface = dict(
            zip(self.external_bridge, codec.units, strict=True)
        )
        if self.eos_token_id in self.external_surface or len(
            self.external_surface
        ) != len(codec.units):
            raise ValueError("transport aliases")
        self._id_to_token_raw = {
            i: "".join(_GPT2_BYTE_ENCODER[b] for b in raw)
            for i, raw in self.external_surface.items()
        }
        self._id_to_token_raw[self.eos_token_id] = "<|endoftext|>"
        self.tokenizer_sha256 = digest(
            json.dumps(
                [(i, b.hex()) for i, b in self.external_surface.items()]
            ).encode()
        )

    def encode_text(self, text):
        if self.external_codec is None:
            return super().encode_text(text)
        return [
            self.external_bridge[t] for t in self.external_codec.encode(text.encode())
        ]

    def indices(self, i):
        return bins(
            b"\x00" if i == self.eos_token_id else b"\x01" + self.external_surface[i]
        )

    def code(self, i):
        code = torch.zeros(2048)
        code[self.indices(i)] = 1
        return code

    def get_vec64(self, i):
        if self.external_codec is None:
            return super().get_vec64(i)
        if i not in self._vec64_cache:
            self._vec64_cache[i] = self.vsa_encoder.w_proj[:, self.indices(i)].sum(-1)
        return self._vec64_cache[i].clone()

    def compute_clause_attractor_poles(self, user_utterance, *args, **kwargs):
        poles = super().compute_clause_attractor_poles(user_utterance, *args, **kwargs)
        if not getattr(self, "external_anchor_mode", False):
            return poles
        if len(poles) != 1:
            raise ValueError("the anchor trial only covers single-pole cues")
        from tools.probes.amnl_geometry import anchors, dual_projection
        from ziwago.cognition.language.query_preparation import finish_ordered_residual

        ids = self.encode_text(user_utterance)
        raw = b"".join(self.external_surface[i] for i in ids)
        axes = dual_projection(anchors(raw), self.vsa_encoder.w_proj.numpy())
        # Same native single transmission and additive residual as consistent.
        chosen, _ = finish_ordered_residual(
            self, poles[0], torch.from_numpy(axes["dual"])
        )
        return [chosen]

    def _language_token_components(self, q_vec, prefix, pos, *args, **kw):
        first = self.capture and pos == 0 and self.external_observation is None
        if first:
            state = getattr(self.life._last_hippo, "hippo", None)
            ca3 = state.ca3.detach().clone().flatten() if state is not None else None
        result = super()._language_token_components(q_vec, prefix, pos, *args, **kw)
        scores, out, _, _ = result
        if self.capture:
            winners = int(self.spiking_language_loop.last_mesh_winner_count)
            self.external_windows.append(
                [
                    len(out.zone_event_frames),
                    winners,
                    int(self.spiking_language_loop.last_zonal_spike_count),
                ]
            )
        if first:
            frames = out.zone_event_frames
            field = torch.cat(
                [
                    torch.stack(
                        [
                            f.mesh_activity * (f.mesh_final_source == z)
                            for z in range(self.moe_cortex.n_columns)
                        ]
                    ).flatten()
                    for f in frames
                ]
            )
            logits = (
                scores["mesh_decoder"]
                if "mesh_decoder" in scores
                else scores["spiking"]
            )
            self.external_observation = {
                "input": q_vec.detach().clone().flatten(),
                "ca3": ca3,
                "mesh": field if winners else None,
                "decoder": logits.detach().clone().flatten() if winners else None,
            }
        return result


def cosine(a, b):
    if a is None or b is None or not a.norm() or not b.norm():
        return None
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite trace")
    return float(F.cosine_similarity(a.double(), b.double(), dim=0).clamp(-1, 1))


def generate(core, prompt, mode, cap=5):
    core.external_observation = None
    core.external_windows = []
    before = core.chemistry.tick
    core.capture = True
    with core.evaluation_context():
        out = core.pure_neural_generate_response(
            prompt, max_tokens=cap, query_preparation_mode=mode
        )
        elapsed = int(core.chemistry.tick - before)
    core.capture = False
    if core.chemistry.tick != before or core.external_observation is None:
        raise RuntimeError("evaluation rollback or unobserved decoder")
    ids = out["selected_surface_token_ids"]
    raw = b"".join(core.external_surface[t] for t in ids)
    return {
        "prompt": prompt,
        "raw_hex": raw.hex(),
        "text": raw.decode(errors="backslashreplace"),
        "ids": ids,
        "finish": out["generation_finish_reason"],
        "ticks": elapsed,
        "windows": core.external_windows,
    }, core.external_observation


def score(core, examples, mode):
    rows = []
    for x, y in examples:
        row, _ = generate(core, x, mode)
        row.update(
            target=y,
            exact=row["raw_hex"] == y.encode().hex() and row["finish"] == "learned_eos",
        )
        rows.append(row)
    return rows


def contrasts(core, mode):
    data = {}
    for x, y in PAIRS.values():
        for q in (x, y):
            if q not in data:
                data[q] = generate(core, q, mode, 1)
    pairs = {}
    for family, (x, y) in PAIRS.items():
        row = pairs[family] = {}
        for stage in STAGES:
            a, b = data[x][1][stage], data[y][1][stage]
            c = cosine(a, b)
            row[stage] = (
                None
                if c is None
                else {"exact": torch.equal(a, b), "cosine": c, "near": c >= 0.98}
            )
    return {"pairs": pairs, "outputs": [row for row, _ in data.values()]}


def training(core, examples, mode):
    pairs = [
        TokenizedDialogPair("amnl", core.encode_text(x), core.encode_text(y))
        for x, y in examples
    ]
    before = core.chemistry.tick
    start = time.perf_counter()
    report = core.train_wave_with_neuromodulator_reward(
        pairs, training_modules=["spiking", "hippocampus"], query_preparation_mode=mode
    )
    return {
        "examples": len(pairs),
        "source_bytes": sum(len((x + y).encode()) for x, y in examples),
        "ticks": int(core.chemistry.tick - before),
        "seconds": time.perf_counter() - start,
        "eventless": report["spiking_eventless_tokens"],
        "updates": report["module_updates"],
        "spikes": report["spiking_zonal_spike_count"],
        "blocked": report["physiology_blocked_pairs"],
        "status": report["pair_training_status_counts"],
    }


def schedule(codec):
    examples = []
    ticks = 0
    while ticks < BUDGET:
        x, y = TEACH[len(examples) % len(TEACH)]
        # 2 preparation ticks + full 4-frame windows, including EOS. Verify against clock.
        ticks += 2 + 4 * (len(codec.encode(y.encode())) + 1)
        examples.append((x, y))
    if ticks != BUDGET:
        raise ValueError("non-matching tick budget")
    return examples


def pilot(core, codec, mode):
    core.install(codec)
    core.external_anchor_mode = mode == "anchors"
    examples = schedule(codec)
    row = {
        "transport": core.tokenizer_sha256,
        "mode": mode,
        "columns": len(core.external_surface) + 1,
    }
    if core.external_anchor_mode:
        mode = "native"
    row["same_text"] = training(core, TEACH, mode)
    row["after_text"] = score(core, TEACH, mode)
    row["remaining"] = training(core, examples[len(TEACH) :], mode)
    if row["same_text"]["ticks"] + row["remaining"]["ticks"] != BUDGET:
        raise ValueError("actual budget mismatch")
    row["after_ticks"] = score(core, TEACH, mode)
    row["transfer"] = score(core, GENERAL, mode)
    row["contrasts"] = contrasts(core, mode)
    row["projector_bytes"] = core.spiking_language_loop.w_projector.nbytes
    return row


def create(root, seed):
    for name, checksum in ASSETS.items():
        if digest((root / "data" / "gpt2" / name).read_bytes()) != checksum:
            raise ValueError("expected original GPT-2 assets")
    return Probe(
        root,
        workers=1,
        cpu_threads=1,
        seed=seed,
        cortical_shape=(2, 128),
        speech_representation="coincidence",
        integration_config=IntegrationConfig(
            language_full_window=True, ticks_per_token=4
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("arm", choices=["amnl", "bytes", "BPE", "Unigram", "GPT2"])
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument(
        "--mode", choices=["consistent", "native", "anchors"], default="consistent"
    )
    args = parser.parse_args()
    start = time.perf_counter()
    codec = load_codec(args.folder, args.arm)
    print(args.arm, args.seed, args.mode, "start", flush=True)
    with create(args.root, args.seed) as core:
        row = pilot(core, codec, args.mode)
    row.update(
        seed=args.seed,
        arm=args.arm,
        torch=torch.__version__,
        python=sys.version,
        platform=platform.platform(),
        total_s=time.perf_counter() - start,
        rss_end=psutil.Process().memory_info().rss,
    )
    if sys.platform == "linux":
        import resource

        row["peak_rss_bytes"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
    (args.folder / f"{args.arm}-{args.seed}-{args.mode}.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=1) + "\n"
    )
    print(args.arm, args.seed, "done", row["total_s"], flush=True)


if __name__ == "__main__":
    main()
