"""Offline diagnostic invariants; no production retrieval or policy changes."""
import importlib.util
from pathlib import Path
import pytest
import torch

PATH=Path(__file__).parents[1]/"docs/research/night-lab-20261227/round-13-memory-alignment.py"
spec=importlib.util.spec_from_file_location("nightlab_memory_alignment",PATH)
probe=importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

@pytest.fixture(scope="module")
def result():
    torch.set_num_threads(1)
    return probe.assess(7,n_fit=4,n_eval=3)


def test_disjoint_calibration_family_and_opaque_targets(result):
    v=result["vocab"]
    fit={t for pair in result["fit"] for view in pair for t in view}
    hold={t for row in result["eval"] for key in ("forward","alternate","reverse","reverse_alt") for t in row[key]}
    assert fit&hold=={v[x] for x in ("performs","upon","receives","from","end")}
    assert not {t for row in result["eval"] for t in row["targets"]}&(fit|hold)
    assert all(r["family"]>=4 for r in result["eval"])


def test_exact_role_transport_to_same_native_query_with_heldout_spans(result):
    by={(r["family"],r["variant"]):r for r in result["cases"]}
    for row in result["eval"]:
        for direct,alternate in (("forward","alternate"),("reverse","reverse_alt")):
            d=by[row["family"],direct]
            a=by[row["family"],alternate]
            assert a["changed"] and not d["changed"]
            # Full native receipt, including query bytes, scores, Pool C
            # gate records and same-owner state hashes; no tolerant comparison.
            assert a["aligned"]==d["raw"]
            assert d["expected"]["episode"]!=by[row["family"],"reverse" if direct=="forward" else "forward"]["expected"]["episode"]
            assert len(a["lexical_tied_top_ids"])>=2


def test_unknown_frame_and_novel_relation_not_mislabeled_as_recalled_truth(result):
    by={(r["family"],r["variant"]):r for r in result["cases"]}
    for row in result["eval"]:
        u=by[row["family"],"unknown_form"]
        assert not u["changed"] and u["raw"]==u["aligned"]
        n=by[row["family"],"negative_relation"]
        assert n["changed"] # learned syntax can recognize a novel relation
        assert u["expected"] is None and n["expected"] is None
        assert all(n["aligned"]["query"]!=x["ids"] for x in result["owners"])


def test_read_only_probe_exact_owner_state(result):
    for case in result["cases"]:
        for key in ("raw","aligned"):
            r=case[key]
            assert r["receiver_sha_before"]==r["receiver_sha_after"]==result["receiver_anchor"]
            assert r["sensory_sha_before"]==r["sensory_sha_after"]==result["sensory_anchor"]
