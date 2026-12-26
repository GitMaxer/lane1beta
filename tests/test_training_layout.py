"""Repository training relocation keeps import, CLI, and bundle compatibility."""
from pathlib import Path
import csv
import importlib
import os
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "training" / "RELOCATION_MANIFEST_2026-12-26.csv"


def mod(path):
    return ".".join(Path(path).with_suffix("").parts)


def test_manifest_aliases_share_canonical_module():
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) >= 50
    assert len({r["old_path"] for r in rows}) == len(rows)
    assert len({r["canonical_path"] for r in rows}) == len(rows)
    for row in rows:
        assert (ROOT / row["old_path"]).is_file()
        assert (ROOT / row["canonical_path"]).is_file()
        old = importlib.import_module(mod(row["old_path"]))
        canonical = importlib.import_module(mod(row["canonical_path"]))
        assert old is canonical, row
        assert Path(canonical.__file__).resolve() == (ROOT / row["canonical_path"]).resolve()


def test_algorithm_facades_keep_source_hashed_owners():
    for name in ("cortex.external_drive_trainer", "full_flat.full_flat_trainer",
                 "trace_first.trace_first_trainer", "trace_first.trace_frozen_replay"):
        impl = importlib.import_module("ziwago.cortex." + name.split(".")[-1])
        view = importlib.import_module("training." + name)
        assert view is impl
        assert Path(impl.__file__).resolve().is_relative_to(ROOT / "ziwago")


def test_legacy_tokenizer_worker_globals_and_private_symbols():
    legacy = importlib.import_module("train_ziwago_v9_gpt2vocab")
    canonical = importlib.import_module("training.legacy.train_ziwago_v9_gpt2vocab")
    owner = importlib.import_module("ziwago.app.tokenizer")
    assert legacy is canonical
    assert legacy._GPT2_PAT is owner._GPT2_PAT
    assert legacy._init_bpe_worker is owner._init_bpe_worker
    assert legacy._tokenize_wikitext_chunk is canonical._tokenize_wikitext_chunk
    assert legacy._WORKER_VOCAB is owner._WORKER_VOCAB
    assert canonical.ROOT == ROOT
    v14 = importlib.import_module("train_ziwago_v14_pure_synaptic_dialogue")
    assert v14.ROOT == ROOT
    assert v14.TokenizedDialogPair is importlib.import_module("ziwago.app.data").TokenizedDialogPair


def test_cli_old_new_equivalence_from_unrelated_workdir(tmp_path):
    # --help only: no data, training, GPU, checkpoints, or network.
    paths = [("tools/train_trace_first.py", "training/trace_first/train_trace_first.py"),
             ("run_ziwago_v19.py", "training/native/run_ziwago_v19.py")]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    for old, new in paths:
        def help_text(p):
            job = subprocess.run([sys.executable, "-I", "-B", str(ROOT / p), "--help"],
                                 cwd=tmp_path, env=env, text=True, capture_output=True, timeout=60)
            assert job.returncode == 0, job.stderr
            assert "usage:" in job.stdout
            return job.stdout
        assert help_text(old) == help_text(new)


def test_v9_zip_preserves_old_entrypoint_and_canonical_dependencies(tmp_path):
    from training.legacy.train_ziwago_v9_gpt2vocab import create_gpu_deployment_zip
    target = tmp_path / "deploy.zip"
    create_gpu_deployment_zip(ROOT, target)
    with zipfile.ZipFile(target) as bundle:
        names = {n.replace("\\", "/") for n in bundle.namelist()}
    assert {"train_ziwago_v9_gpt2vocab.py", "training/__init__.py", "training/_compat.py",
            "training/legacy/__init__.py", "training/legacy/train_ziwago_v9_gpt2vocab.py",
            "ziwago/app/tokenizer.py"} <= names
