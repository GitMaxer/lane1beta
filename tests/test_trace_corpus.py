from dataclasses import replace
import copy
import json
import pytest
import torch

from ziwago.cognition.language.trace_corpus import (
    compile_records, TraceWindows, CurriculumCandidate, select_curriculum,
    save_compiled, load_compiled, EOS_ID,
)
from tools.prepare_trace_corpus import synthetic_rows

SHA="a"*64


def encode(s):
    # Deterministic multi-token stand-in for native callable. No EOS or
    # vocabulary claims about this CPU fixture: UTF-8 test IDs only.
    return list(s.encode("utf-8"))


def rows(n=10):
    return list(synthetic_rows(n))


def build(data,**kwargs):
    return compile_records(data,encode,tokenizer_sha256=SHA,**kwargs)


def test_compile_family_first_order_invariance_and_shards():
    source=rows(30)
    a=build(source)
    b=build(reversed(source))
    assert a.manifest==b.manifest
    assert a.records==b.records
    assert a.verify_disjoint()
    assert a.manifest["compiled_count"]==120
    for family in {r.family_id for r in a.records}:
        assert len({r.split for r in a.records if r.family_id==family})==1
    for split in ("train","dev","reserve"):
        expected=a.shard(split)
        assert set(expected)=={r for rank in range(3) for r in a.shard(split,rank,3)}
    assert a.contrast_pairs("train")


def test_supervision_separated_and_role_annotation_multitoken():
    source=rows(1)[0]
    source["split"]="train"
    a=build([source]).records[0]
    altered=copy.deepcopy(source)
    altered["response"]="Unrelated target"
    altered["foil"]="Different foil"
    b=build([altered]).records[0]
    assert a.raw==b.raw
    assert a.trace_annotation()==b.trace_annotation()
    role_codes,query_role=a.trace_annotation()
    assert set(role_codes)=={"AGENT","ACTION","RECIPIENT","OBJECT"}
    assert role_codes["AGENT"]==tuple(encode("Agent 1"))
    assert query_role=="AGENT"
    assert a.teacher.answer_ids!=b.teacher.answer_ids


def test_window_masks_answer_eos_once_and_context_replay():
    rec=build([rows(1)[0]]).records[0]
    ds=TraceWindows([rec],length=3,context=len(rec.raw.prompt_ids)+4)
    scored=[]
    for i in range(len(ds)):
        x,y,valid,loss=ds[i]
        scored+=y[loss].tolist()
        assert bool((~loss|valid).all())
        assert not bool(loss[~valid].any())
        assert torch.equal(y[~valid],torch.full_like(y[~valid],EOS_ID))
        annotation=ds.role_annotation(i)
        if annotation:
            j=annotation["onset_index"]
            assert x[j]==rec.raw.prompt_ids[-1]
            assert y[j]==rec.teacher.answer_ids[0]
            assert annotation["oracle_annotation"] is True
    assert scored==list(rec.teacher.answer_ids)+[EOS_ID]
    # First onset may be visible only as unscored replay in later windows.
    x,y,v,l=ds[1]; j=ds.role_annotation(1)["onset_index"]
    assert v[j] and not l[j]


def test_transitive_family_conflict_even_same_prompt_duplicate():
    a=rows(1)[0]
    b=copy.deepcopy(a);b["family_id"]="other-family";b["scene_id"]="other-scene";b["contrast_group"]="other-contrast"
    a["split"]="train";b["split"]="reserve"
    with pytest.raises(ValueError,match="conflict"):
        build([a,b])
    b["split"]="train"
    c=build([a,b])
    assert c.manifest["duplicates_excluded"]==1


def test_duplicate_target_conflict_fail_closed():
    a=rows(1)[0]
    b=copy.deepcopy(a);b["response"]="wrong"
    with pytest.raises(ValueError,match="Conflicting"):
        build([a,b])


def test_native_role_unknown_and_unsupported_not_silently_coerced():
    a=rows(1)[0]
    del a["predicates"][0]["roles"]["OBJECT"]
    a["predicates"][0]["roles"]["LOCATION"]=None
    r=build([a]).records[0]
    roles={s.role:s.status for s in r.teacher.predicates[0].roles}
    assert roles["OBJECT"]=="unknown"
    assert roles["LOCATION"]=="unsupported"
    assert r.trace_annotation() is None
    a["query_role"]="LOCATION"
    r=build([a]).records[0]
    assert r.teacher.query_role_status=="unsupported"
    assert r.trace_annotation() is None


def test_ambiguous_multiple_predicates_require_explicit_index():
    a=rows(1)[0]
    a["predicates"].append(copy.deepcopy(a["predicates"][0]))
    r=build([a]).records[0]
    assert r.trace_annotation() is None
    assert r.trace_annotation(0) is not None


@pytest.mark.parametrize("mutate",[
    lambda r:r.pop("license"),
    lambda r:r["predicates"][0]["roles"]["AGENT"].update(start=-1),
    lambda r:r["predicates"][0]["roles"]["AGENT"].update(text="fake"),
    lambda r:r.update(foil=r["response"]),
    lambda r:r.update(confidence=float("nan")),
    lambda r:r.update(unknown="field"),
    lambda r:r.update(response=""),
])
def test_bad_row_rejected(mutate):
    a=rows(1)[0]
    mutate(a)
    with pytest.raises(ValueError):
        build([a])


def test_plain_language_and_explicit_token_budget():
    a=rows(1)[0]
    a["predicates"]=[]; a["query_role"]=None
    r=build([a]).records[0]
    assert r.trace_annotation() is None
    assert r.teacher.query_role_status=="unknown"
    with pytest.raises(ValueError,match="token limit"):
        build([a],max_tokens=10)


def test_lexical_near_dedup_cross_family_and_explicit_conflict():
    a=rows(2)[0]
    b=rows(2)[4]
    # Plain text near duplicates; no graph identity, source document or
    # family identifier shared. One differs by a trailing word only.
    a.update(predicates=[],query_role=None,text="one two three four five six seven eight nine ten",split="train")
    b.update(predicates=[],query_role=None,text="one two three four five six seven eight nine eleven",split="reserve")
    assert len(build([a,b]).records)==2
    with pytest.raises(ValueError,match="conflict"):
        build([a,b],near_duplicate_threshold=.75)


def test_compiled_roundtrip_and_tamper(tmp_path):
    a=build(rows(4))
    dst=tmp_path/"corpus"
    save_compiled(a,dst)
    b=load_compiled(dst,expected_tokenizer_sha256=SHA)
    assert a==b
    with pytest.raises(ValueError,match="tokenizer"):
        load_compiled(dst,expected_tokenizer_sha256="b"*64)
    file=next(p for p in dst.glob("*.jsonl") if p.stat().st_size)
    data=file.read_text();obj=json.loads(data.splitlines()[0]);obj["response"]="tampered"
    file.write_text(json.dumps(obj)+"\n"+"\n".join(data.splitlines()[1:])+"\n")
    with pytest.raises(ValueError,match="digest"):
        load_compiled(dst,expected_tokenizer_sha256=SHA)


def test_curriculum_rank_cost_coverage_and_caps():
    c=[CurriculumCandidate("a","fa",("AGENT",),(4.,0.),1.),
       CurriculumCandidate("b","fa",("AGENT",),(4.,0.),1.),
       CurriculumCandidate("c","fb",("RECIPIENT",),(0.,3.),1.),
       CurriculumCandidate("d","fc",("AGENT",),(2.,0.),2.)]
    selected,result=select_curriculum(c,budget=2,max_per_family=1,min_coverage={"AGENT":1,"RECIPIENT":1})
    assert {x.key for x in selected}=={"a","c"}
    assert result["cost"]==2
    assert result["coverage"]=={"AGENT":1,"RECIPIENT":1}
    again,_=select_curriculum(reversed(c),budget=2,max_per_family=1,min_coverage={"AGENT":1,"RECIPIENT":1})
    assert selected==again
    with pytest.raises(ValueError,match="coverage"):
        select_curriculum(c,budget=1,max_per_family=1,min_coverage={"AGENT":1,"RECIPIENT":1})
    chosen,_=select_curriculum(c,budget=4,max_per_family=1,max_per_group={"AGENT":0})
    assert tuple(x.key for x in chosen)==("c",)


def test_incremental_leverage_matches_fresh_inverse_selection():
    import numpy as np
    rng=np.random.default_rng(42)
    f=rng.normal(size=(64,8))
    c=[CurriculumCandidate(f"{i:02}",f"fam-{i}",(),tuple(v),float(i%3+1))
       for i,v in enumerate(f)]
    actual,receipt=select_curriculum(c,budget=24,max_per_family=1)
    expected=[]
    remaining=list(range(len(c)))
    gram=np.eye(f.shape[1]);spent=0.
    while remaining:
        inverse=np.linalg.inv(gram)
        eligible=[i for i in remaining if spent+c[i].cost<=24]
        if not eligible:
            break
        i=max(eligible,key=lambda j:float(np.log1p(f[j]@inverse@f[j])/c[j].cost))
        expected.append(c[i])
        spent+=c[i].cost
        gram+=np.outer(f[i],f[i])
        remaining.remove(i)
    assert list(actual)==expected
    assert receipt["cost"]==spent
    assert receipt["logdet_gain"]==pytest.approx(np.linalg.slogdet(gram)[1],abs=1e-10)


def _case_variants():
    a, b = rows(2)[0], rows(2)[4]
    # The normalized prompts are equal, but their exact native IDs differ.
    # Use plain-language records so span offsets need no synthetic rewrites.
    a.update(predicates=[], query_role=None, text="Apple", query="Who?", split="train")
    b.update(predicates=[], query_role=None, text="apple", query="who?", split="train")
    return a, b


def test_normalized_prompt_variants_have_distinct_keys_but_one_component(tmp_path):
    a, b = _case_variants()
    corpus = build([a, b])
    assert len(corpus.records) == 2
    assert len({r.key for r in corpus.records}) == 2
    assert len({r.raw.prompt_ids for r in corpus.records}) == 2
    assert len({r.component_id for r in corpus.records}) == 1
    assert build([b, a]) == corpus
    assert corpus.verify_disjoint()
    dst = tmp_path / "v2"
    save_compiled(corpus, dst)
    assert load_compiled(dst, expected_tokenizer_sha256=SHA) == corpus
    b["split"] = "reserve"
    with pytest.raises(ValueError, match="conflict"):
        build([a, b])


def test_verify_disjoint_rejects_repeated_native_prompts_and_bad_identity():
    from ziwago.cognition.language.trace_corpus import CompiledCorpus, _record_key
    corpus = build(_case_variants())
    a, b = corpus.records
    with pytest.raises(ValueError, match="Duplicate record key"):
        CompiledCorpus((a, replace(b, key=a.key)), corpus.manifest).verify_disjoint()
    repeated = replace(b, raw=replace(b.raw, prompt_ids=a.raw.prompt_ids),
                       key=_record_key(b.raw.prompt, a.raw.prompt_ids))
    # These normalized variants have the same record key if IDs coincide.
    with pytest.raises(ValueError, match="Duplicate record key"):
        CompiledCorpus((a, repeated), corpus.manifest).verify_disjoint()
    different = replace(b, raw=replace(b.raw, prompt="unrelated", prompt_ids=a.raw.prompt_ids),
                        key=_record_key("unrelated", a.raw.prompt_ids), split="dev")
    with pytest.raises(ValueError, match="native tokenized prompt"):
        CompiledCorpus((a, different), corpus.manifest).verify_disjoint()
    with pytest.raises(ValueError, match="input identity"):
        CompiledCorpus((replace(a, key="x"), b), corpus.manifest).verify_disjoint()


def test_v1_legacy_collision_free_bundle_keeps_original_hash(tmp_path):
    from dataclasses import asdict
    from ziwago.cognition.language.trace_corpus import (
        CompiledCorpus, LEGACY_RECORD_KEY_POLICY, _record_key, _record_stream_digest,
    )
    a = build([_case_variants()[0]])
    old_records = tuple(replace(r, key=_record_key(
        r.raw.prompt, r.raw.prompt_ids, LEGACY_RECORD_KEY_POLICY)) for r in a.records)
    old_manifest = {k:v for k,v in a.manifest.items() if k != "record_key_policy"}
    old_manifest["records_sha256"] = _record_stream_digest(asdict(r) for r in old_records)
    old = CompiledCorpus(old_records, old_manifest)
    dst = tmp_path / "v1"
    save_compiled(old, dst)
    assert load_compiled(dst, expected_tokenizer_sha256=SHA,
                         expected_records_sha256=old_manifest["records_sha256"]) == old


def test_v1_collision_fails_closed_instead_of_overwriting_calibration_key():
    from ziwago.cognition.language.trace_corpus import (
        CompiledCorpus, LEGACY_RECORD_KEY_POLICY, _record_key,
    )
    a = build(_case_variants())
    records = tuple(replace(r, key=_record_key(r.raw.prompt, r.raw.prompt_ids,
                                               LEGACY_RECORD_KEY_POLICY)) for r in a.records)
    with pytest.raises(ValueError, match="recompile"):
        CompiledCorpus(records, {"record_key_policy": LEGACY_RECORD_KEY_POLICY}).verify_disjoint()
