from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ziwago.organism_core as organism_core
from ziwago.organism_core import ZiwagoOrganism


def test_v19_restore_marks_genesis_state_as_loaded(monkeypatch, tmp_path):
    monkeypatch.setattr(organism_core, "validate_v19_envelope", lambda payload: {})
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.loaded_genesis_state_from_ckpt = True
    organism.core_organism = SimpleNamespace(load_self_contained_checkpoint=Mock())
    organism.load_v19_state = Mock()

    organism._load_v19_payload(tmp_path / "v19.pt", {"v19_state": {"genesis": {}}})

    assert organism.loaded_genesis_state_from_ckpt is True


def test_v20_restore_marks_genesis_state_as_loaded(monkeypatch, tmp_path):
    monkeypatch.setattr(organism_core, "validate_verified_envelope", lambda payload, version: {})
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.loaded_genesis_state_from_ckpt = False
    organism.core_organism = SimpleNamespace(load_self_contained_checkpoint=Mock())
    organism.load_v19_state = Mock()
    payload = {
        "core_runtime_state": {"core": {"life": {}, "chemistry": {}}},
        "v20_state": {"genesis": {}},
    }

    organism._load_v20_payload(tmp_path / "v20.pt", payload)

    assert organism.loaded_genesis_state_from_ckpt is True
    assert organism.version == "20.0"


def test_legacy_save_works_without_a_loaded_checkpoint_path(monkeypatch, tmp_path):
    organism = ZiwagoOrganism.__new__(ZiwagoOrganism)
    organism.root = tmp_path
    payload = {"core_runtime_state": {"core": {}}}
    organism.core_organism = SimpleNamespace(
        export_checkpoint_payload=Mock(return_value=(payload, {})))
    organism.export_v19_state = lambda: {"genesis": {}}
    monkeypatch.setattr(organism_core, "validate_v19_envelope", lambda value: {})
    monkeypatch.setattr(organism_core, "file_sha256", lambda path: "test-digest")
    monkeypatch.setattr(
        organism_core.torch, "save",
        lambda value, path: Path(path).write_bytes(b"small checkpoint"))
    target = tmp_path / "legacy_candidate.pt"

    info = organism._save_candidate_legacy(target)

    assert info["path"] == str(target.resolve())
    assert not hasattr(organism.core_organism, "loaded_checkpoint_path")
    assert target.read_bytes() == b"small checkpoint"

