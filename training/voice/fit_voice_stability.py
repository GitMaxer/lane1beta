"""Adapt only the shared input displacement on training events of both histories."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import sys
from pathlib import Path
sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from align_voice_questions import alternative
from rescore_population_credit import load, require, select


def training(folder, n):
    import torch
    profile = torch.load(folder / f"joint{n}.pt", map_location="cpu", weights_only=True)
    records = {r["tag"]: r for r in select(load(folder, f"record{n}"), "onset")}
    cal = load(folder, f"calibrate{n}")
    projector = voice.fingerprint(profile["W"])
    require(cal[-1]["projector"] == projector and profile["cfg"]["seed"] == n, "Different profile")
    anchors = {}
    for history in ("cold", "warm"):
        for i in range(16):
            tag = f"{history}_{i}"
            x = torch.load(folder / f"frames{n}" / f"{tag}.pt", map_location="cpu", weights_only=True)["x"]
            require(voice.fingerprint(x) == records[tag]["feature"] and
                    records[tag]["prompt"] == records[f"cold_{i}"]["prompt"], "Unverified anchor")
            anchors[tag] = x[:64]
    pairs = select(cal, "pair")
    missing = select(cal, "missing")
    require(len(pairs + missing) == 16 and {r["key"] for r in pairs + missing} ==
            {f"cold_{i}" for i in range(16)}, "Incomplete teaching group")
    for r in pairs:
        require(r["text"] == records[r["key"]]["prompt"] and r["variant"] == alternative(r["text"])
                and r["source"] == anchors[r["key"]].tolist(), "Pair mismatch")
    x = torch.stack([anchors[r["key"]] for r in pairs])
    y = torch.tensor([r["observed"] for r in pairs])
    a = torch.stack(list(anchors.values()))
    return profile, anchors, pairs, missing, x, y, a


def main(folder, n):
    voice.verify_limiter()
    sys.path.insert(0, str(voice.ROOT))
    import torch
    from ziwago.cognition.language.role_product import fit_shared_transport, transport
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop as SLL
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    profile, anchors, pairs, missing, x, y, a = training(folder, n)
    projector = voice.fingerprint(profile["W"])
    ridge = profile["statistics"]["ridge"]
    # Two distinct question changes in the teaching protocol, chosen before scoring.
    rank = 2
    delta = fit_shared_transport(x, y, a, ridge, rank=rank)
    s = torch.linalg.svdvals((x-y).double())
    def change(t, u):
        est = torch.stack([transport(v, delta) for v in t])
        return float((est*u).sum(1).mean())
    result = dict(profile, architecture_id=SLL.ALIGNED_PRODUCT, event_correction=delta,
                  cfg=dict(profile["cfg"], onset_code="aligned-product"))
    result.pop("statistics")
    with (folder / f"shared{n}.pt").open("xb") as file:
        torch.save(result, file)
    voice.record(stage="checked", seed=n, projector=projector, anchors=list(anchors),
                 pairs=len(pairs), missing=len(missing), rank=rank, ridge=ridge,
                 change_energy=float(s[:rank].square().sum()/s.square().sum()),
                 norm=float(delta.norm()), train_similarity=change(y,x),
                 cold_retention=change(a[:16],a[:16]), warm_retention=change(a[16:],a[16:]),
                 correction=voice.fingerprint(delta))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
