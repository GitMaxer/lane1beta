"""HKB-07. Small CPU-only paired Flat measurements, without modifying Flat."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..hmce.vsa2_projector.native_probe import ASSETS, TOPICS, TEMPLATES
from .contract import encode, require

SEEDS = (11701, 11717, 11719)
REPLICATION = (11923, 11933)
MODES = ("sustain", "withdraw")
CUT = 3
TICKS = 8


def corpus(seed, *, replication=REPLICATION):
    """Each subject and its two sentence forms stay in one partition."""
    for (part, names), n in zip(TOPICS, (8, 4, 4), strict=True):
        held = seed in replication and part == "test"
        forms = (("forecast", 0), ("metaphor", 2)) if held else (("warning", 0), ("hypothesis", 2))
        for topic in (names[-n:] if held else names[:n]):
            for family, form in forms:
                yield part, topic, TEMPLATES[family][part][form].format(x=topic)


def digest(x):
    return sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def capture(core, seed, torch, *, replication=REPLICATION, prompts=corpus, select_cues=None):
    from ziwago.organism.trainer_handoff import data_sha256

    core.learning_enabled = core.life.learning_enabled = False
    core.spiking_language_loop.learning_enabled = False
    core.online_learning_enabled = core.dialogue_writes_enabled = False
    core.external_online_learning_allowed = False

    def runtime():
        return data_sha256(core.export_runtime_state(reuse_tensors=True, versions={}))

    def clock():
        return int(core.chemistry.tick), int(core.moe_cortex.global_clock_tick)

    def array(t):
        return t.detach().contiguous().cpu().double().numpy().reshape(-1).copy()

    # Precompute all cues before taking a matched, disposable start. No
    # native tick runs here. Neither textual field enters the estimator.
    cues = []
    for part, topic, text in prompts(seed, replication=replication):
        ids = core.encode_text(text)
        vec = core.compute_stimulus_vec64(ids).detach().clone()
        require(vec.numel() == 64 and vec.device.type == "cpu", "native CPU cue")
        cues.append((part, topic, text, len(ids), vec))
    base, pin, start = core.export_runtime_state(), runtime(), clock()
    require(start[0] == start[1], "unaligned clocks")
    rng = random.getstate(), np.random.get_state(), torch.random.get_rng_state()

    def restore():
        core.load_runtime_state(base, remove_missing_attributes=True, _transactional=False)
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.random.set_rng_state(rng[2])
        require(clock() == start and runtime() == pin, "native rollback failed")

    if select_cues is not None:
        # Keep the original initialization, including every encoding before the pin.
        original = {(part,topic,text,length):(vec.dtype,tuple(vec.shape)) for part,topic,text,length,vec in cues}
        try:
            cues = tuple(select_cues(pin, cues, array))
            require(0 < len(cues) <= 128 and all(
                type(row) in (tuple,list) and len(row)==5 and tuple(row[:-1]) in original
                and type(row[-1]) is torch.Tensor and row[-1].device.type=="cpu"
                and (row[-1].dtype,tuple(row[-1].shape))==original[tuple(row[:-1])]
                and row[-1].numel()==64 and bool(torch.isfinite(row[-1]).all())
                for row in cues), "invalid experimental cue selection")
        finally:
            restore()

    traces, witnesses = [], []
    began = perf_counter()
    for i, (part, topic, text, length, vec) in enumerate(cues):
        pair = []
        for mode in MODES:
            frames, spikes = [], []
            try:
                for t in range(TICKS):
                    pulse = vec if t < CUT or mode == "sustain" else torch.zeros_like(vec)
                    out = core._single_tick_cortical_step(pulse, hippocampal_learning_override=False)
                    frames.append(array(out.mesh_activity))
                    spikes.append(int(out.zone_spikes.sum().item()))
                require(clock() == tuple(c+TICKS for c in start), "native tick discrepancy")
                z = np.stack(frames)
                require(z.shape == (TICKS, 256) and np.isfinite(z).all(), "Mesh dimensions")
                pair.append(z)
                witnesses.append(dict(partition=part, topic=topic, mode=mode, bpe=length,
                                      prompt_sha=sha256(text.encode()).hexdigest(),
                                      cue_sha=digest(array(vec)), mesh_sha=digest(z),
                                      spikes=spikes))
                traces.append(z)
            finally:
                restore()
        require(np.array_equal(pair[0][:CUT], pair[1][:CUT]), "divergent prefix")
        if (i+1) % 4 == 0:
            print(seed, i+1, "pairs", round(perf_counter()-began, 1), "s", flush=True)
    data = np.stack(traces)
    return data, dict(seed=seed, owner=pin, assets=ASSETS, start=start, rollback_exact=True,
                      torch=str(torch.__version__), numpy=np.__version__, learning=False,
                      ticks=len(data)*TICKS, mesh_sha=digest(data), witnesses=witnesses)


def digest_string(x):
    return type(x) is str and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def verify(data, meta, *, seeds=SEEDS, replication=REPLICATION, prompts=corpus):
    require(type(meta) is dict and type(meta.get("seed")) is int
            and meta["seed"] in seeds + replication, "capture seed")
    expected = [(s, k, sha256(t.encode()).hexdigest(), m)
                for s, k, t in prompts(meta["seed"], replication=replication) for m in MODES]
    require(0 < len(expected) <= 256 and len(set(expected)) == len(expected),
            "bounded distinct expected witness rows")
    require(digest_string(meta["owner"])
            and type(meta["start"]) in (list, tuple) and len(meta["start"]) == 2
            and all(type(t) is int and t >= 0 for t in meta["start"])
            and meta["start"][0] == meta["start"][1]
            and len(meta["witnesses"]) == len(expected), "invalid owner or clock")
    require(meta["assets"] == ASSETS and meta["rollback_exact"] is True
            and meta["learning"] is False and type(meta["ticks"]) is int
            and meta["ticks"] == len(data)*TICKS
            and type(data) is np.ndarray and data.dtype.kind in "fiu"
            and data.shape == (len(expected), TICKS, 256) and np.isfinite(data).all()
            and meta["mesh_sha"] == digest(data), "capture mismatch")
    for i, (record, spec) in enumerate(zip(meta["witnesses"], expected, strict=True)):
        require(tuple(record[k] for k in ("partition", "topic", "prompt_sha", "mode")) == spec
                and record["mesh_sha"] == digest(data[i]) and digest_string(record["cue_sha"])
                and type(record["bpe"]) is int and 0 < record["bpe"] <= 512, "witness mismatch")
        require(len(record["spikes"]) == TICKS and all(type(n) is int and n >= 0
                for n in record["spikes"]), "spike counts")
        if i % 2:
            require(record["cue_sha"] == meta["witnesses"][i-1]["cue_sha"]
                    and np.array_equal(data[i-1, :CUT], data[i, :CUT]), "pair mismatch")


def read(path, *, seeds=SEEDS, replication=REPLICATION, prompts=corpus):
    with np.load(path, allow_pickle=False) as record:
        data, meta = record["mesh"], json.loads(record["metadata"].tobytes())
    verify(data, meta, seeds=seeds, replication=replication, prompts=prompts)
    return data, meta


@contextmanager
def disposable_flat(assets, seed):
    """Same verified CPU setup for reference and controlled interventions."""
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat

    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        folder = root/"data"/"gpt2"
        folder.mkdir(parents=True)
        for key, pin in ASSETS.items():
            raw = (assets/"data"/"gpt2"/key).read_bytes()
            require(sha256(raw).hexdigest() == pin, "BPE asset mismatch")
            (folder/key).write_bytes(raw)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        core = Flat(root, workers=1, cpu_threads=1, seed=seed, cortical_shape=(2, 256),
                    speech_representation="coincidence", collect_telemetry=False)
        try:
            yield core, torch
        finally:
            core.close()


def run_capture(seeds, replication, probe=None, *, prompts=corpus):
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True, type=Path, help="directory with data/gpt2")
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, choices=seeds+replication)
    group.add_argument("--replication", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    selected = replication if args.replication else seeds
    for seed in selected if args.seed is None else (args.seed,):
        with disposable_flat(args.assets, seed) as (core, torch):
            data, meta = capture(core, seed, torch, replication=replication, prompts=prompts)
            if probe is not None:
                meta["probe"] = probe(core, meta["owner"], torch)
        verify(data, meta, seeds=seeds, replication=replication, prompts=prompts)
        with (args.out/f"mesh-{seed}.npz").open("xb") as f:
            np.savez_compressed(f, mesh=data, metadata=np.frombuffer(encode(meta), np.uint8))
        print(seed, meta["ticks"], meta["mesh_sha"], flush=True)


def main():
    run_capture(SEEDS, REPLICATION)


if __name__ == "__main__":
    main()
