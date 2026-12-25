"""Small contract tests for connectome validation sampling."""
import numpy as np
import torch

from docs.archive.connectome.trainer import evaluate_connectome


class _Dataset:
    seq_len = 2
    stride = 2

    def __init__(self, token_count):
        self.data = np.arange(token_count, dtype=np.uint16) % 8
        self.n_windows = (len(self.data) - self.seq_len - 1) // self.stride + 1

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx):
        chunk = torch.tensor(self.data[idx * self.stride:idx * self.stride + 3].astype("int64"))
        return chunk[:-1], chunk[1:]


class _Model:
    cfg = type("Cfg", (), {"vocab_size": 8})()
    training = True

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def forward_sequence(self, x, targets=None):
        logits = torch.zeros((*x.shape, 8))
        logits[..., 0] = 1
        return logits, None, {"zone": {"active_frac": float(x.float().mean())}}


def test_none_limit_includes_tail_and_restores_mode():
    ds, model = _Dataset(20), _Model()
    result = evaluate_connectome(model, ds, batch_size=3, max_batches=None,
                                 device=torch.device("cpu"))
    assert result["val_windows"] == len(ds) + 1
    assert result["val_tokens"] == len(ds.data) - 1
    assert result["val_coverage"] == 1.0
    assert model.training is True


def test_quick_sample_has_full_requested_unique_window_count():
    ds = _Dataset(1000)
    result = evaluate_connectome(_Model(), ds, batch_size=4, max_batches=24,
                                 seed=20261222, device=torch.device("cpu"))
    assert result["val_windows"] == 96
    assert result["val_coverage"] == round(96 * ds.seq_len / (len(ds.data) - 1), 6)


def test_restart_matches_uninterrupted_schedule_and_warm_start_cursor(monkeypatch, tmp_path):
    import hashlib
    import json
    import pytest
    from docs.archive.connectome import make_preset, trainer

    class Codec:
        vocab_size = 32
        eos_token_id = 31
        sha256 = "synthetic"
        def encode(self, text):
            return [3]
        def decode(self, ids):
            return str(ids)

    monkeypatch.setattr(trainer, "GPT2Codec", Codec)
    def sample(self, *args, **kwargs):
        return torch.randint(0, 32, (3,)).tolist(), {"finish_reason": "limit"}
    monkeypatch.setattr(trainer.SpikingConnectome, "generate_live", sample)
    meta = dict(vocab_size=32, eos_token_id=31, tokenizer_sha256=Codec.sha256,
                corpus="fixture", language="test")
    for part in ("train", "val"):
        tokens = np.arange(53 if part == "train" else 22, dtype=np.uint16) % 32
        path = tmp_path / (part + ".bin")
        path.write_bytes(tokens.tobytes())
        meta[part] = dict(file=path.name, tokens=len(tokens), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (tmp_path / "manifest.json").write_text(json.dumps(meta))

    def run(name, **kwargs):
        return trainer.pretrain_connectome(tmp_path, tmp_path / (name + ".pt"),
            cfg=make_preset("micro", d_model=16, n_heads=2, d_ff=32), steps=3, eval_every=2,
            batch_size=2, grad_accum=2, seq_len=4, warmup_steps=1, device_name="cpu",
            chem_augment=True, **kwargs)

    run("initial", window_offset=5)
    resumed = run("restored", restart_state=tmp_path / "initial.train")
    assert resumed["start_step"] == 2 and resumed["new_tokens"] == 16
    full = torch.load(tmp_path / "initial_last.pt", weights_only=True)
    restored = torch.load(tmp_path / "restored_last.pt", weights_only=True)
    assert full["window_cursor"]["next"] == restored["window_cursor"]["next"] == 17
    assert all(torch.equal(value, restored["state_dict"][key]) for key, value in full["state_dict"].items())
    assert full["metrics_history"][-1]["sample"] == restored["metrics_history"][-1]["sample"]
    run("continued", resume_from=tmp_path / "initial_last.pt")
    assert torch.load(tmp_path / "continued_last.pt", weights_only=True)["window_cursor"]["next"] == 29
    with pytest.raises(FileNotFoundError):
        run("missing", resume_from=tmp_path / "absent.pt")
    with pytest.raises(FileExistsError):
        run("initial")

