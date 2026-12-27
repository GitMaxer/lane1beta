"""Externally compile the collision-free append branch of native CA3 imprint.

This is an associative cue/sequence memory candidate, not an extra decoder.
The native readout's cleanup and episode-trace methods remain the sole
recall path. Ambiguous cue merges and full-bank adaptation are deliberately
rejected: their native sequential order matters. Existing memory is preserved.
The returned native state is *staged*, not installed into a living organism;
the runtime's checked memory slot transaction must own installation and its
origin-ledger lifecycle. In particular older memory slots omitting episode
traces/links are not sufficient to install this candidate.
"""
from __future__ import annotations

import hashlib
import json
import math
from types import SimpleNamespace
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from ziwago.organism.slot_binding import fingerprint_tensor

TENSORS = ("w_ca3_attractors", "w_ca3_sdr", "w_ca3_salience",
           "sdr_column_usage", "w_episode_trace", "w_episode_trace_len")
ORIGINS = {"bootstrap_pack", "live_experience"}
FORMAT = "ziwago.ca3-native-append-candidate.v1"


def _hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _token_ids(values: Sequence[int], *, minimum: int = 0) -> list[int]:
    if len(values) < minimum or any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 2**31 for v in values):
        raise ValueError("invalid native token ID sequence")
    return list(values)


def _usable_native_cue(q: torch.Tensor) -> bool:
    # Preserve the existing learning/probe floor and native FP32 reduction.
    # Finite components do not imply a finite L2 norm (sum of squares can
    # overflow); F.normalize would otherwise silently return a zero cue.
    norm = float(q.norm(p=2, dim=0, keepdim=True))
    return math.isfinite(norm) and norm > 1e-8


def _origin_tags(tags: dict[int, str], rows: int) -> dict[str, str]:
    if (not isinstance(tags, dict) or any(type(k) is not int for k in tags)
            or set(tags) != set(range(rows)) or not set(tags.values()) <= ORIGINS):
        raise ValueError("existing CA3 origins must be explicit, complete and valid")
    return {str(k): v for k, v in tags.items()}


def _state(readout) -> dict:
    state = {name: getattr(readout, name) for name in TENSORS}
    n = int(state["w_ca3_attractors"].shape[0])
    traces = state["w_episode_trace"]
    lengths = state["w_episode_trace_len"]
    shapes = {"w_ca3_attractors": (n, int(readout.d_vec)), "w_ca3_sdr": (n, 2048),
              "w_ca3_salience": (n,), "sdr_column_usage": (2048,),
              "w_episode_trace": (traces.shape[0], int(readout.max_pos)),
              "w_episode_trace_len": (traces.shape[0],)}
    for name, value in state.items():
        dtype = torch.int32 if name.startswith("w_episode") else torch.float32
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shapes[name] or value.dtype != dtype                 or value.device.type != "cpu" or not bool(torch.isfinite(value).all()):
            raise ValueError(f"unsupported or invalid native CA3 {name}; CPU FP32/int32 expected")
    if traces.shape[0] > n or bool((lengths < -1).any()) or bool((lengths > readout.max_pos).any()):
        raise ValueError("inconsistent native trace rows")
    if n > 4096 or bool((state["sdr_column_usage"] <= 0).any()) or bool((state["w_ca3_sdr"] < 0).any()):
        raise ValueError("invalid native CA3 capacity or usage")
    if n and not bool(torch.isclose(state["w_ca3_attractors"].norm(dim=1), torch.ones(n), atol=2e-6, rtol=2e-5).all()):
        raise ValueError("CA3 poles must be unit vectors")
    links = getattr(readout, "w_ca3_episode_links")
    if any(type(k) is not int or type(v) is not int or not 0 <= k < n or not 0 <= v < n for k, v in links.items()):
        raise ValueError("invalid existing CA3 link")
    return {**state, "w_ca3_episode_links": dict(links)}


def binding(readout, existing_origins: dict[int, str], *, coordinate_sha256: str) -> dict:
    """The caller supplies an authenticated native cue-coordinate fingerprint."""
    if not isinstance(coordinate_sha256, str) or len(coordinate_sha256) != 64:
        raise ValueError("a pinned native coordinate SHA-256 is required")
    try:
        int(coordinate_sha256, 16)
    except ValueError as exc:
        raise ValueError("invalid coordinate SHA-256") from exc
    state = _state(readout)
    return {"coordinate_sha256": coordinate_sha256, "d_vec": int(readout.d_vec),
            "max_pos": int(readout.max_pos), "fields": {n: fingerprint_tensor(state[n]) for n in TENSORS},
            "links": {str(k): v for k, v in state["w_ca3_episode_links"].items()},
            "origins": _origin_tags(existing_origins, state["w_ca3_attractors"].shape[0])}


def _sdr_batch(rows: list[list[int]]) -> torch.Tensor:
    """Native three hash bins, one binary SDR row per token list."""
    # Hash modulo 2048 depends only on the low 11 bits; reducing before
    # multiplication avoids int64 overflow even for valid large token IDs.
    row_index, token = [], []
    for i, ids in enumerate(rows):
        row_index.extend([i] * len(ids))
        token.extend(t % 2048 for t in ids)
    out = torch.zeros(len(rows), 2048, dtype=torch.float32)
    if token:
        r = torch.tensor(row_index, dtype=torch.long)
        t = torch.tensor(token, dtype=torch.long)
        for a, b in ((2654435761, 0), (1597334677, 31), (381271489, 97)):
            out[r, (t * a + b) % 2048] = 1
    return out


def compile_append_candidate(readout, episodes: Sequence[dict], existing_origins: dict[int, str],
                             *, coordinate_sha256: str) -> dict:
    """Exact append-only batch of already-authorized observed training episodes.

    Every episode has a cue in the pinned native basis, stimulus/response IDs,
    positive measured f_mod, explicit learning_enabled=True and source ID.
    No held-out input may be used. The live receiver is never written here.
    """
    base = binding(readout, existing_origins, coordinate_sha256=coordinate_sha256)
    state = _state(readout)
    n = state["w_ca3_attractors"].shape[0]
    if not episodes or n + len(episodes) > 4096:
        raise ValueError("empty batch or native CA3 capacity exceeded")
    cues, stimulus, content, sequences, salience, provenance = [], [], [], [], [], []
    seen = set()
    for episode in episodes:
        if episode.get("split") != "train" or episode.get("learning_enabled") is not True:
            raise ValueError("only explicit learning-authorized training episodes are permitted")
        if episode.get("coordinate_sha256") != coordinate_sha256:
            raise ValueError("episode cue belongs to a different coordinate system")
        source = episode.get("source_id")
        if not isinstance(source, str) or not source or source in seen:
            raise ValueError("episode source IDs must be unique and explicit")
        seen.add(source)
        q = episode["cue"]
        f_mod = float(episode["f_mod"])
        if (not isinstance(q, torch.Tensor) or q.dtype != torch.float32 or q.device.type != "cpu"
                or tuple(q.shape) != (readout.d_vec,) or not bool(torch.isfinite(q).all())
                or not _usable_native_cue(q) or not math.isfinite(f_mod) or f_mod <= 0):
            raise ValueError("invalid cue or closed/nonfinite chemistry credit")
        response = _token_ids(episode["response_ids"], minimum=2)
        if len(response) > readout.max_pos:
            raise ValueError("native trace would truncate the response")
        normalized = F.normalize(q.detach(), p=2, dim=0)
        cues.append(normalized)
        stimulus.append(_token_ids(episode["stimulus_ids"], minimum=1))
        content.append(_token_ids(episode["response_content_ids"]))
        sequences.append(response)
        salience.append(f_mod)
        provenance.append({"row": n + len(provenance), "origin": "bootstrap_pack", "source_id": source,
                           "cue_sha256": fingerprint_tensor(q)["sha256"], "f_mod": f_mod,
                           "split": "train", "learning_enabled": True, "coordinate_sha256": coordinate_sha256,
                           "stimulus_ids": stimulus[-1], "response_ids": response,
                           "response_content_ids": content[-1]})
    q = torch.stack(cues)
    # Native merge starts at >=0.985; reject a conservative margin too.
    # Appending only distinct rows avoids mutating old learned associations or
    # bypassing conflict registration, capacity replacement and order effects.
    if n and bool((q @ state["w_ca3_attractors"].T >= .9849).any()):
        raise ValueError("new cue collides with existing CA3 pole")
    pairwise = q @ q.T
    if bool((pairwise.triu(diagonal=1) >= .9849).any()):
        raise ValueError("training cues collide within append batch")
    bi = (_sdr_batch(stimulus) + .95 * _sdr_batch(content)).clamp(max=1.2)
    usage = state["sdr_column_usage"]
    # Native usage increments by 0.25 per episode. Aggregate is bit-exact for
    # the supported quarter lattice/range; do not silently change rounded
    # usage on arbitrary legacy state.
    if not bool((usage * 4 == (usage * 4).round()).all()) or float(usage.max()) + len(episodes) * .25 >= 2**22:
        raise ValueError("usage is outside exact quarter-increment batch range")
    traces = torch.full((len(episodes), readout.max_pos), -1, dtype=torch.int32)
    for i, sequence in enumerate(sequences):
        traces[i, :len(sequence)] = torch.tensor(sequence, dtype=torch.int32)
    missing = n - state["w_episode_trace"].shape[0]
    payload = {
        "w_ca3_attractors": torch.cat((state["w_ca3_attractors"], q)),
        "w_ca3_sdr": torch.cat((state["w_ca3_sdr"], bi)),
        "w_ca3_salience": torch.cat((state["w_ca3_salience"], torch.tensor(salience, dtype=torch.float32))),
        "sdr_column_usage": usage + .25 * (bi > 0).sum(dim=0).float(),
        "w_episode_trace": torch.cat((state["w_episode_trace"], torch.full((missing, readout.max_pos), -1, dtype=torch.int32), traces)),
        "w_episode_trace_len": torch.cat((state["w_episode_trace_len"], torch.zeros(missing, dtype=torch.int32),
                                          torch.tensor([len(s) for s in sequences], dtype=torch.int32))),
        "w_ca3_episode_links": state["w_ca3_episode_links"].copy(),
    }
    tags = {**base["origins"], **{str(p["row"]): p["origin"] for p in provenance}}
    manifest = {"format": FORMAT, "slot_type": "memory_ca3-append",
                "learning_rule_id": "native-ca3-disjoint-append-v1",
                "live_refinement_mode": "chemistry_gain_only",
                "receiver_binding": base, "source_rows": provenance,
                "memory_origin": {"rows": n + len(episodes), "tags": tags},
                "fields": {name: fingerprint_tensor(payload[name]) for name in TENSORS},
                "links": {str(k): v for k, v in payload["w_ca3_episode_links"].items()}}
    manifest["payload_sha256"] = _hash(manifest)
    return {"manifest": manifest, "payload": payload}


def stage_candidate(readout, candidate: dict, existing_origins: dict[int, str], *,
                    coordinate_sha256: str) -> dict:
    """Return checked native state for the real slot transaction, never mutate."""
    m, p = candidate["manifest"], candidate["payload"]
    if (m["format"] != FORMAT or m.get("slot_type") != "memory_ca3-append"
            or m["learning_rule_id"] != "native-ca3-disjoint-append-v1"
            or m["live_refinement_mode"] != "chemistry_gain_only"
            or m["payload_sha256"] != _hash({k: v for k, v in m.items() if k != "payload_sha256"})):
        raise ValueError("invalid native CA3 append manifest")
    if m["receiver_binding"] != binding(readout, existing_origins, coordinate_sha256=coordinate_sha256):
        raise ValueError("receiving CA3 state or coordinate binding changed")
    if set(p) != {*TENSORS, "w_ca3_episode_links"} or any(
            fingerprint_tensor(p[name]) != m["fields"][name] for name in TENSORS):
        raise ValueError("candidate tensor digest mismatch")
    if {str(k): v for k, v in p["w_ca3_episode_links"].items()} != m["links"]:
        raise ValueError("candidate link digest mismatch")
    # Validate semantic append constraints, not just self-consistent hashes.
    # Raw cue digests in source receipts are provenance supplied by the
    # caller; the stored normalized rows are independently bound/validated.
    original_count = readout.w_ca3_attractors.shape[0]
    source_rows = m["source_rows"]
    if (not isinstance(source_rows, list) or not source_rows
            or any(not isinstance(row, dict) for row in source_rows)
            or len(source_rows) != p["w_ca3_attractors"].shape[0] - original_count):
        raise ValueError("candidate source row count differs")
    if m["memory_origin"] != {"rows": len(p["w_ca3_attractors"]),
            "tags": {**m["receiver_binding"]["origins"],
                     **{str(original_count+i): "bootstrap_pack" for i in range(len(source_rows))}}}:
        raise ValueError("candidate origin ledger differs")
    for name in ("w_ca3_attractors", "w_ca3_sdr", "w_ca3_salience"):
        # The verified receiver binding already pins exact dtype/shape/bytes.
        # Numerical equality would allow a rehashed +0/-0 substitution.
        if fingerprint_tensor(p[name][:original_count]) != m["receiver_binding"]["fields"][name]:
            raise ValueError("candidate edits a preexisting CA3 pole")
    for name in ("w_episode_trace", "w_episode_trace_len"):
        old = getattr(readout, name)
        if fingerprint_tensor(p[name][:len(old)]) != m["receiver_binding"]["fields"][name]:
            raise ValueError("candidate edits a retained episode trace")
    if p["w_ca3_episode_links"] != readout.w_ca3_episode_links:
        raise ValueError("candidate edits existing episode links")
    _state(SimpleNamespace(d_vec=readout.d_vec, max_pos=readout.max_pos, **p))
    new_cues = p["w_ca3_attractors"][original_count:]
    if (original_count and bool((new_cues @ readout.w_ca3_attractors.T >= .9849).any())
            or bool(((new_cues @ new_cues.T).triu(diagonal=1) >= .9849).any())):
        raise ValueError("candidate introduces a native pole collision")
    for row in source_rows:
        source_id = row.get("source_id")
        cue_sha = row.get("cue_sha256")
        if (not isinstance(source_id, str) or not source_id
                or not isinstance(cue_sha, str) or len(cue_sha) != 64
                or any(c not in "0123456789abcdef" for c in cue_sha)):
            raise ValueError("invalid candidate source ID or cue provenance digest")
    if len({r["source_id"] for r in source_rows}) != len(source_rows):
        raise ValueError("candidate duplicate source receipts")
    stimulus = [_token_ids(r["stimulus_ids"], minimum=1) for r in source_rows]
    content = [_token_ids(r["response_content_ids"]) for r in source_rows]
    bi = (_sdr_batch(stimulus) + .95 * _sdr_batch(content)).clamp(max=1.2)
    if not torch.equal(p["w_ca3_sdr"][original_count:], bi) or not torch.equal(
            p["sdr_column_usage"], readout.sdr_column_usage + .25 * (bi > 0).sum(0).float()):
        raise ValueError("candidate is not the native SDR/usage append")
    for i, row in enumerate(source_rows):
        index = original_count + i
        seq = _token_ids(row["response_ids"], minimum=2)
        f_mod = float(row["f_mod"])
        if (type(row.get("row")) is not int or row["row"] != index
                or row["origin"] != "bootstrap_pack" or not math.isfinite(f_mod)
                or row.get("split") != "train" or row.get("learning_enabled") is not True
                or row.get("coordinate_sha256") != coordinate_sha256 or f_mod <= 0 or len(seq) > readout.max_pos
                or p["w_episode_trace_len"][index].item() != len(seq)
                or p["w_episode_trace"][index, :len(seq)].tolist() != seq
                or not bool((p["w_episode_trace"][index, len(seq):] == -1).all())
                or p["w_ca3_salience"][index].item() != torch.tensor(f_mod, dtype=torch.float32).item()):
            raise ValueError("candidate trace/salience provenance differs")
    if len(readout.w_episode_trace) < original_count:
        missing = slice(len(readout.w_episode_trace), original_count)
        if not bool((p["w_episode_trace"][missing] == -1).all()) or not bool((p["w_episode_trace_len"][missing] == 0).all()):
            raise ValueError("candidate invents previously missing traces")
    return {name: value.clone() if isinstance(value, torch.Tensor) else dict(value) for name, value in p.items()}


def native_cleanup_scores(readout, cues: torch.Tensor, q_sdr: torch.Tensor | None = None):
    """Vectorized exact cleanup score (no recent-pole habituation); no writes."""
    state = _state(readout)
    if cues.dtype != torch.float32 or cues.ndim != 2 or cues.shape[1] != readout.d_vec             or not bool(torch.isfinite(cues).all()):
        raise ValueError("invalid query cues")
    if not bool(torch.isfinite(cues.norm(p=2, dim=1, keepdim=True)).all()):
        raise ValueError("invalid query cues: nonfinite native FP32 norm")
    n = state["w_ca3_attractors"].shape[0]
    if n == 0:
        return torch.zeros(len(cues), 0), torch.full((len(cues),), -1, dtype=torch.long)
    cos = (F.normalize(cues, p=2, dim=1) @ state["w_ca3_attractors"].T).clamp_min(0)
    drive = torch.zeros_like(cos)
    if q_sdr is not None:
        if q_sdr.shape != (len(cues), 2048) or q_sdr.dtype != torch.float32 or not bool(torch.isfinite(q_sdr).all()):
            raise ValueError("invalid query SDR")
        idf = 1.0 / torch.sqrt(state["sdr_column_usage"])
        rows = state["w_ca3_sdr"] * idf
        weighted_query = q_sdr * idf + 1e-8
        row_norms = rows.norm(p=2, dim=1)
        if (not bool(torch.isfinite(row_norms).all())
                or not bool(torch.isfinite(weighted_query.norm(p=2, dim=1, keepdim=True)).all())):
            raise ValueError("invalid native weighted SDR norm")
        qw = F.normalize(weighted_query, p=2, dim=1)
        drive = (qw @ rows.T) / row_norms.clamp_min(1e-8)
        drive = torch.where(cos > .01, drive, 0)
    relevance = cos * (.30 + .25 * (drive > .0125).float()) + .60 * drive
    scores = relevance * (1 + .15 * torch.tanh(state["w_ca3_salience"] - 1))
    top_values, top_indices = torch.topk(scores, k=min(3, n), dim=1)
    return scores, torch.where(top_values[:, 0] >= .12, top_indices[:, 0], -1)


def _normalized_cue_identity(normalized: torch.Tensor) -> str:
    # Native cold cleanup observes a normalized direction, not magnitude.
    # Canonicalize signed zero only for duplicate-observation detection,
    # never for receiver or payload state hashes. The caller must supply
    # the exact native-normalized vector (do not normalize stored poles twice).
    return fingerprint_tensor(torch.where(normalized == 0, 0., normalized))["sha256"]


def audit_append_candidate(readout, candidate: dict, existing_origins: dict[int,str], probes: Sequence[dict], *,
                           coordinate_sha256: str, expected_probes_sha256: str) -> dict:
    """Stage-only actual native top-pole audit; no live writes or learning.

    Probe identities are pinned; independent semantic provenance is caller
    attested, not proven. Cold single-query scoring (no recent-pole state).
    Even bit-exact appended state can compete with old poles or alter IDF.
    """
    from ziwago.cognition.language.parts.readout_math import ReadoutMath
    from ziwago.organism.trainer_handoff import data_sha256
    probes=tuple(probes)
    if not probes or data_sha256(probes)!=expected_probes_sha256:
        raise ValueError('CA3 probe inventory digest mismatch')
    before=binding(readout,existing_origins,coordinate_sha256=coordinate_sha256)
    staged=stage_candidate(readout,candidate,existing_origins,coordinate_sha256=coordinate_sha256)
    baseline=SimpleNamespace(**_state(readout));proposed=SimpleNamespace(**staged)
    n=len(baseline.w_ca3_attractors);total=len(proposed.w_ca3_attractors)
    counts={k:0 for k in ('retention','acquisition','abstention')}
    seen=set();seen_cues=set();results=[]
    train_ids={r['source_id'] for r in candidate['manifest']['source_rows']}
    train_cues={r['cue_sha256'] for r in candidate['manifest']['source_rows']}
    train_directions={_normalized_cue_identity(q) for q in proposed.w_ca3_attractors[n:]}
    seen_directions=set()
    # Lazily validate the actual hybrid bank once per frozen owner only if
    # a probe uses SDR. Cold/no-SDR probes do not consume these norms.
    idfs=None
    for probe in probes:
        ident=probe.get('source_id');kind=probe.get('kind');expected=probe.get('expected_row')
        if (not isinstance(ident,str) or not ident or ident in seen or ident in train_ids
            or kind not in counts or probe.get('split')!='heldout'
            or probe.get('coordinate_sha256')!=coordinate_sha256 or type(expected) is not int
            or not ((kind=='retention' and 0<=expected<n) or (kind=='acquisition' and n<=expected<total)
                    or (kind=='abstention' and expected==-1))):
            raise ValueError('invalid, reused, or duplicate heldout CA3 probe')
        seen.add(ident);q=probe.get('cue');sdr=probe.get('query_sdr')
        if (not isinstance(q,torch.Tensor) or q.dtype!=torch.float32 or q.device.type!='cpu'
            or q.shape!=(readout.d_vec,) or not bool(torch.isfinite(q).all()) or not _usable_native_cue(q)):
            raise ValueError('invalid probe cue')
        if sdr is not None and (not isinstance(sdr,torch.Tensor) or sdr.dtype!=torch.float32 or sdr.device.type!='cpu'
                or sdr.shape!=(2048,) or not bool(torch.isfinite(sdr).all()) or bool((sdr<0).any())):
            raise ValueError('invalid probe SDR')
        if sdr is not None:
            if idfs is None:
                idfs=[]
                for owner in (baseline, proposed):
                    idf=1.0 / torch.sqrt(owner.sdr_column_usage)
                    if not bool(torch.isfinite((owner.w_ca3_sdr * idf).norm(p=2, dim=1)).all()):
                        raise ValueError('invalid native weighted SDR bank norm')
                    idfs.append(idf)
            for idf in idfs:
                norm=float((sdr * idf + 1e-8).norm(p=2, dim=0, keepdim=True))
                if not math.isfinite(norm) or norm<=0.:
                    raise ValueError('invalid native weighted probe SDR norm')
        fp=fingerprint_tensor(q);sf=None if sdr is None else fingerprint_tensor(sdr)
        cue_id=(fp['sha256'],None if sf is None else sf['sha256'])
        direction=_normalized_cue_identity(F.normalize(q, p=2, dim=0))
        direction_id=(direction, cue_id[1])
        if (fp['sha256'] in train_cues or cue_id in seen_cues
                or direction in train_directions or direction_id in seen_directions):
            raise ValueError('Reused training or heldout cue')
        seen_cues.add(cue_id)
        seen_directions.add(direction_id)
        def native(proxy):
            _,poles=ReadoutMath.clean_up_stimulus_in_ca3_attractor(proxy,q,sdr)
            return proxy.last_top_pole_idx,float(poles[0][0]) if poles else None
        old,old_score=native(baseline);new,new_score=native(proposed)
        passed=new==expected and (kind=='acquisition' or old==expected)
        counts[kind]+=1
        results.append({'source_id':ident,'kind':kind,'expected_row':expected,'baseline_row':old,
                        'candidate_row':new,'baseline_score':old_score,'candidate_score':new_score,
                        'cue':fp,'query_sdr':sf,'passed':passed})
    if not counts['acquisition'] or not counts['abstention'] or (n and not counts['retention']):
        raise ValueError('CA3 probe strata incomplete')
    if binding(readout,existing_origins,coordinate_sha256=coordinate_sha256)!=before:
        raise RuntimeError('CA3 owner changed during audit')
    covered_old=sorted({r['expected_row'] for r in results if r['kind']=='retention'})
    covered_new=sorted({r['expected_row'] for r in results if r['kind']=='acquisition'})
    report={'format':'ziwago.ca3-native-probe-audit.v1','scope':'actual native cold top-pole selection; caller-attested heldout semantics',
            'coordinate_sha256':coordinate_sha256,'candidate_sha256':candidate['manifest']['payload_sha256'],
            'probes_sha256':expected_probes_sha256,'counts':counts,'covered_old_rows':covered_old,'covered_new_rows':covered_new,
            'total_old_rows':n,'total_new_rows':total-n,'supplied_probes_pass':all(r['passed'] for r in results),
            'all_rows_probed':len(covered_old)==n and len(covered_new)==total-n,
            'probes':results,'release_permitted':False,'assimilation_claimed':False}
    report['audit_sha256']=_hash(report)
    return report
