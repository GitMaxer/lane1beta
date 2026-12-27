"""Recipient-independent preparation of supervised role/event records.

Only fixed native token IDs are emitted.  Roles and answers are supervision,
not inputs to the raw text model.  An oracle trace experiment must explicitly
read the independently stored annotations.  The family compiler is in-memory
and bounded; it does not pretend to be semantic deduplication.
"""
from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

VOCAB_SIZE = 50257
EOS_ID = 50256
NATIVE_ROLES = ("AGENT", "ACTION", "RECIPIENT", "OBJECT")
FORMAT = "ziwago.trace-corpus.v1"
SPLITS = ("train", "dev", "reserve")
# Keep the existing on-disk schema readable, but version record identities.
# Old collision-free bundles are loadable without rewriting their hashes.
RECORD_KEY_POLICY = "normalized_prompt_and_exact_token_ids.v2"
LEGACY_RECORD_KEY_POLICY = "normalized_prompt.v1"


def _text(x, name):
    if not isinstance(x, str) or not x.strip() or "\0" in x:
        raise ValueError(f"{name} must be a nonempty string without NUL")
    return x


def _norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).split()).casefold()


def _hash(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _record_key(prompt, prompt_ids, policy=RECORD_KEY_POLICY):
    # Normalization is a split/grouping heuristic, not native input identity.
    if policy == LEGACY_RECORD_KEY_POLICY:
        return _hash(_norm(prompt))
    if policy != RECORD_KEY_POLICY:
        raise ValueError("Unknown corpus record key policy")
    return _hash(RECORD_KEY_POLICY, _norm(prompt), prompt_ids)

def _record_stream_digest(rows):
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps(row, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"), allow_nan=False).encode())
        h.update(b"\n")
    return h.hexdigest()


def _digest(s):
    if not isinstance(s, str) or len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError("Expected lowercase tokenizer SHA-256")
    return s


def _ids(encode, text, label):
    values = tuple(encode(text))
    if not values or any(type(i) is not int or not 0 <= i < EOS_ID for i in values):
        raise ValueError(f"{label} needs nonempty native BPE IDs, excluding EOS")
    return values


def _role_name(role):
    role = _text(role, "role").strip().upper()
    if any(not (c.isascii() and (c.isalnum() or c in "_-")) for c in role):
        raise ValueError("Invalid role name")
    return role


def _query_role_status(role,predicates):
    return ("unknown" if role is None else "unsupported" if role not in NATIVE_ROLES
            else "observed" if any(r.role==role and r.native_supported
                                   for p in predicates for r in p.roles)
            else "unknown")


def _split(s):
    if s is None:
        return None
    s = _text(s, "split").lower()
    aliases = {"validation": "dev", "heldout": "dev", "test": "reserve"}
    s = aliases.get(s, s)
    if s not in SPLITS:
        raise ValueError("split must be train, dev, or reserve")
    return s


@dataclass(frozen=True)
class RoleSpan:
    role: str
    status: str
    start: int | None
    end: int | None
    text: str | None
    token_ids: tuple[int, ...]

    @property
    def native_supported(self):
        return self.role in NATIVE_ROLES and self.status == "observed"


@dataclass(frozen=True)
class Predicate:
    frame: str
    roles: tuple[RoleSpan, ...]


@dataclass(frozen=True)
class TraceInput:
    """Raw-text evaluation may receive this view only, not TraceSupervision."""
    prompt: str
    prompt_ids: tuple[int, ...]


@dataclass(frozen=True)
class TraceSupervision:
    answer_ids: tuple[int, ...]  # excludes EOS; windows append it once
    acceptable_ids: tuple[tuple[int, ...], ...]
    foil_ids: tuple[int, ...] | None
    query_role: str | None
    query_role_status: str
    predicates: tuple[Predicate, ...]


@dataclass(frozen=True)
class TraceRecord:
    key: str
    family_id: str
    component_id: str
    scene_id: str
    contrast_group: str
    split: str
    source: str
    source_revision: str | None
    source_document_id: str | None
    license: str
    annotation_source: str
    variant: str
    confidence: float
    text: str
    query: str
    response: str
    raw: TraceInput
    teacher: TraceSupervision

    @property
    def scored_positions(self):
        return len(self.teacher.answer_ids) + 1

    def trace_annotation(self, predicate_index=None):
        """Explicit oracle-only input; unsupported/incomplete roles fail closed."""
        if predicate_index is None:
            if len(self.teacher.predicates) != 1:
                return None  # multiple predicates need independently identified query target
            predicate_index = 0
        if type(predicate_index) is not int or not 0 <= predicate_index < len(self.teacher.predicates):
            raise ValueError("Invalid predicate index")
        predicate = self.teacher.predicates[predicate_index]
        roles = {r.role: r.token_ids for r in predicate.roles if r.native_supported}
        if (set(roles) != set(NATIVE_ROLES)
                or self.teacher.query_role_status != "observed"
                or self.teacher.query_role not in roles):
            return None
        return roles, self.teacher.query_role


@dataclass(frozen=True)
class CompiledCorpus:
    records: tuple[TraceRecord, ...]
    manifest: dict

    def shard(self, split, rank=0, world=1):
        split = _split(split)
        if split is None or type(rank) is not int or type(world) is not int or not 0 <= rank < world:
            raise ValueError("Invalid shard split or rank")
        # Shard all members of a connected family together, AFTER split.
        return tuple(r for r in self.records if r.split == split
                     and int(r.component_id[16:32], 16) % world == rank)

    def verify_disjoint(self):
        # A reloaded or hand-constructed corpus must not bypass identity
        # constraints that the compiler normally enforces. Native trainers
        # index calibration and supervision by record key.
        policy = self.manifest.get("record_key_policy", LEGACY_RECORD_KEY_POLICY)
        if policy not in (RECORD_KEY_POLICY, LEGACY_RECORD_KEY_POLICY):
            raise ValueError("Unknown corpus record key policy")
        if not self.records or any(r.split not in SPLITS for r in self.records):
            raise ValueError("Empty corpus or invalid compiled split")
        if any(not isinstance(r.component_id,str) or len(r.component_id)!=64
               or any(c not in "0123456789abcdef" for c in r.component_id)
               for r in self.records):
            raise ValueError("Invalid compiled component identity")
        if len({r.key for r in self.records}) != len(self.records):
            raise ValueError("Duplicate record key; recompile with current identity policy")
        if any(r.key != _record_key(r.raw.prompt, r.raw.prompt_ids, policy) for r in self.records):
            raise ValueError("Compiled record key differs from input identity")
        # Identical exact token inputs must have been deduplicated in the
        # compiler, even when they have different text, family or split.
        if len({r.raw.prompt_ids for r in self.records}) != len(self.records):
            raise ValueError("Duplicate native tokenized prompt contamination")
        sets = {split: {r.component_id for r in self.records if r.split == split} for split in SPLITS}
        if any(sets[s] & sets[t] for i, s in enumerate(SPLITS) for t in SPLITS[i+1:]):
            raise ValueError("Family split contamination")
        prompts = {split: {_norm(r.raw.prompt) for r in self.records if r.split == split} for split in SPLITS}
        if any(prompts[s] & prompts[t] for i, s in enumerate(SPLITS) for t in SPLITS[i+1:]):
            raise ValueError("Prompt split contamination")
        # A digest authenticates bytes only if pinned independently. Even a
        # self-consistent artifact must not assign one retained exact edge to
        # separate components, including two ranks of the same split.
        # Do not keep the earlier split-set copies while building the index.
        del sets,prompts
        assigned={}
        for r in self.records:
            identity=(r.component_id,r.split)
            for lineage in _lineage_keys(r):
                if lineage[0]=="prompt-token":
                    continue  # exact token prompts proved unique above
                previous=assigned.setdefault(lineage,identity)
                if previous!=identity:
                    raise ValueError(f"Exact {lineage[0]} lineage component/split contamination")
        return True

    def contrast_pairs(self, split):
        """Known swapped fillers within a scene (never pairs across split).
        Distinct positive answers required; labels are for supervised ranking.
        """
        groups = defaultdict(list)
        for record in self.shard(split):
            if record.teacher.query_role_status == "observed":
                groups[(record.component_id, record.scene_id, record.contrast_group)].append(record)
        result = []
        for key in sorted(groups):
            group = groups[key]
            for i, a in enumerate(group):
                for b in group[i+1:]:
                    if (a.teacher.query_role != b.teacher.query_role
                            and set(a.teacher.acceptable_ids).isdisjoint(b.teacher.acceptable_ids)):
                        result.append((a, b))
        return tuple(result)


_TEMP_ROW_KEYS = {
    "family_id", "scene_id", "source", "source_revision", "source_document_id", "license", "licence",
    "text", "predicates", "query", "query_role", "response", "foil", "acceptable_responses",
    "contrast_group", "variant", "annotation_source", "confidence", "split",
}


def _parse_role(role, obj, content, encode):
    role = _role_name(role)
    if obj is None:
        return RoleSpan(role, "unknown" if role in NATIVE_ROLES else "unsupported", None, None, None, ())
    if not isinstance(obj, dict) or set(obj) - {"text", "start", "end", "status"}:
        raise ValueError(f"Role {role} requires explicit span object, not a string")
    status = obj.get("status", "observed" if role in NATIVE_ROLES else "unsupported")
    if status not in {"observed", "unknown", "unsupported"}:
        raise ValueError("Invalid role status")
    if status == "observed" and role not in NATIVE_ROLES:
        raise ValueError("Non-native role must be explicitly unsupported, not relabeled")
    if status == "unsupported" and role in NATIVE_ROLES:
        raise ValueError("Use unknown for unavailable native-role observations")
    span = obj.get("start"), obj.get("end"), obj.get("text")
    if span == (None, None, None):
        if status == "observed":
            raise ValueError("Observed role must have span")
        return RoleSpan(role, status, None, None, None, ())
    if status == "unknown":
        raise ValueError("Unknown role must not invent a span")
    a, b, text = span
    if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(content):
        raise ValueError("Role span must use valid Unicode character offsets")
    if _text(text, "span text") != content[a:b]:
        raise ValueError("Span text must exactly match original scene characters")
    return RoleSpan(role, status, a, b, text, _ids(encode, text, f"role {role}"))


def _parse(row, encode, max_tokens):
    if not isinstance(row, dict) or set(row) - _TEMP_ROW_KEYS:
        raise ValueError("Unknown or invalid record fields")
    family = _text(row.get("family_id"), "family_id")
    scene = _text(row.get("scene_id"), "scene_id")
    source = _text(row.get("source"), "source")
    license = row.get("license", row.get("licence"))
    if "license" in row and "licence" in row and row["license"] != row["licence"]:
        raise ValueError("Conflicting license declarations")
    license = _text(license, "license")
    annotation = _text(row.get("annotation_source"), "annotation_source")
    if source.startswith("synthetic:") and annotation.lower() not in ("graph", "synthetic", "graph-derived"):
        raise ValueError("Synthetic source needs honest graph/synthetic provenance")
    source_rev = row.get("source_revision")
    document = row.get("source_document_id")
    if source_rev is not None:
        source_rev = _text(source_rev, "source_revision")
    if document is not None:
        document = _text(document, "source_document_id")
    text = _text(row.get("text"), "text")
    query = _text(row.get("query"), "query")
    response = _text(row.get("response"), "response")
    contrast = _text(row.get("contrast_group", scene), "contrast_group")
    variant = _text(row.get("variant", "original"), "variant")
    confidence = row.get("confidence", 1.0)
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be within [0,1]")
    desired_split = _split(row.get("split"))
    prompt = text.rstrip() + "\n" + query.lstrip()
    prompt_ids = _ids(encode, prompt, "prompt")
    answer_ids = _ids(encode, response, "response")
    # Encode prompt and answer separately: the native text codec prepends a
    # space at each call and strips edge whitespace. Never tokenize target
    # text as part of the prompt. Scored EOS is appended by windows only.
    if len(prompt_ids) + len(answer_ids) + 1 > max_tokens:
        raise ValueError("Record exceeds declared token limit; no truncation")
    alternatives = row.get("acceptable_responses", [])
    if not isinstance(alternatives, list):
        raise ValueError("acceptable_responses must be a list of strings")
    acceptable = {answer_ids}
    for st in alternatives:
        ids = _ids(encode, _text(st, "acceptable_response"), "acceptable_response")
        if len(prompt_ids)+len(ids)+1 > max_tokens:
            raise ValueError("Alternative response exceeds token limit")
        acceptable.add(ids)
    foil = row.get("foil")
    foil_ids = None if foil is None else _ids(encode, _text(foil, "foil"), "foil")
    if foil_ids is not None and (foil_ids in acceptable or len(prompt_ids)+len(foil_ids)+1 > max_tokens):
        raise ValueError("Foil cannot be acceptable answer or exceed token limit")
    predicates = row.get("predicates")
    if not isinstance(predicates, list):
        raise ValueError("predicates must be a list; use [] for plain language")
    pred_objs = []
    for pred in predicates:
        if not isinstance(pred, dict) or set(pred) != {"frame", "roles"} or not isinstance(pred["roles"], dict):
            raise ValueError("Predicate requires frame and roles mapping")
        frame = _text(pred["frame"], "predicate frame")
        roles = {}
        for role, obj in pred["roles"].items():
            span = _parse_role(role, obj, text, encode)
            if span.role in roles:
                raise ValueError("Duplicate normalized role")
            roles[span.role] = span
        for role in NATIVE_ROLES:
            roles.setdefault(role, RoleSpan(role, "unknown", None, None, None, ()))
        pred_objs.append(Predicate(frame, tuple(roles[k] for k in sorted(roles))))
    role = row.get("query_role")
    if role is not None:
        role = _role_name(role)
    role_status = _query_role_status(role,pred_objs)
    teacher = TraceSupervision(answer_ids, tuple(sorted(acceptable)), foil_ids, role, role_status,
                               tuple(pred_objs))
    # Stable identity for one exact supervised prompt: duplicates must agree
    # on the explicit labels; alternatives are allowed but never silently merged.
    key = _record_key(prompt, prompt_ids)
    record = TraceRecord(key, family, "", scene, contrast, "", source, source_rev, document, license,
                         annotation, variant, float(confidence), text, query, response,
                         TraceInput(prompt, prompt_ids), teacher)
    return record, desired_split


def _semantic_graph_key(record):
    # Only complete, sourced predicates yield structural identities. Missing
    # roles could otherwise collapse all unknown/incomplete scenes.
    if not record.teacher.predicates:
        return None
    if any(not all(any(s.role == role and s.native_supported for s in p.roles)
                   for role in NATIVE_ROLES) for p in record.teacher.predicates):
        return None
    return _hash(sorted((_norm(p.frame), sorted((s.role, _norm(s.text)) for s in p.roles
                                                if s.native_supported))
                        for p in record.teacher.predicates))


def _lineage_keys(record):
    """Exact observable edges shared by compiler and reloaded-corpus gate.

    Discarded duplicate lineage and lexical near-dedup edges need not be
    reconstructable from retained records. These keys prove only that no
    *retained* exact edge can be split into different assigned components.
    """
    yield ("family",_norm(record.family_id))
    yield ("scene",_norm(record.scene_id))
    yield ("contrast",_norm(record.contrast_group))
    yield ("scene-text",_norm(record.text))
    yield ("prompt",_norm(record.raw.prompt))
    yield ("prompt-token",record.raw.prompt_ids)
    if record.source_document_id:
        yield ("document",_norm(record.source),_norm(record.source_document_id))
    graph=_semantic_graph_key(record)
    if graph:
        yield ("graph",graph)


def compile_records(rows: Iterable[dict], encode: Callable[[str], Sequence[int]], *,
                    tokenizer_sha256: str, split_seed=20261225,
                    dev_fraction=.1, reserve_fraction=.1,
                    max_tokens=2048, max_records=1_000_000,
                    near_duplicate_threshold=None, max_near_pairs=2_000_000):
    """Deterministic family unions, dedup and split assignment before sharding.

    Family, contrast, scene and source-doc identifiers are globally scoped:
    prefix identifiers with dataset revision where appropriate.  Exact
    normalized scenes, prompts and native structured graphs also union.
    Optional near text dedup is exact Jaccard over word trigrams for eligible
    scenes with >=3 words, with a hard work cap (fail closed). It is lexical,
    not semantic.  All declared conflicting splits fail, even duplicates.
    """
    _digest(tokenizer_sha256)
    if (type(split_seed) is not int or type(max_records) is not int or max_records <= 0
            or type(max_tokens) is not int or max_tokens < 3
            or type(max_near_pairs) is not int or max_near_pairs < 1
            or any(type(f) not in (int,float) or not math.isfinite(f) or f < 0 for f in (dev_fraction,reserve_fraction))
            or dev_fraction + reserve_fraction >= 1):
        raise ValueError("Invalid corpus/split bounds")
    if near_duplicate_threshold is not None and (
            type(near_duplicate_threshold) not in (int,float)
            or not math.isfinite(near_duplicate_threshold) or not 0 < near_duplicate_threshold <= 1):
        raise ValueError("Invalid near-duplicate threshold")
    parsed = []
    for row in rows:
        if len(parsed) >= max_records:
            raise ValueError("Record cap exceeded; do not silently truncate corpus")
        parsed.append(_parse(row, encode, max_tokens))
    if not parsed:
        raise ValueError("Empty corpus")
    # Sort before union to ensure order-independent output and dedup choice.
    parsed.sort(key=lambda pair: (pair[0].key, _hash(asdict(pair[0])), pair[1] or ""))
    n = len(parsed)
    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a,b):
        a,b = find(a),find(b)
        if a != b:
            parent[max(a,b)] = min(a,b)
    indexes = {}
    seen_prompt = {}
    duplicate_indices = set()
    for i, (r, split) in enumerate(parsed):
        for key in _lineage_keys(r):
            prior = indexes.setdefault(key,i)
            union(i,prior)
        prompt_key = r.raw.prompt_ids
        if prompt_key in seen_prompt:
            prior = parsed[seen_prompt[prompt_key]][0]
            # Different source/provenance may be retained in manifest, but
            # target/role ambiguities must be adjudicated instead of dropped.
            if (prior.teacher != r.teacher or _norm(prior.raw.prompt) != _norm(r.raw.prompt)):
                raise ValueError("Conflicting or tokenizer-colliding supervised prompts")
            duplicate_indices.add(i)
        else:
            seen_prompt[prompt_key]=i
    near_pairs=near_unions=0
    if near_duplicate_threshold is not None:
        shingles_by_index = {}
        postings=defaultdict(list)
        for i,(r,_) in enumerate(parsed):
            terms=_norm(r.text).split()
            shingles=set(zip(terms,terms[1:],terms[2:]))
            if not shingles:
                continue
            candidates=set()
            for sh in shingles:
                for j in postings[sh]:
                    if j not in candidates:
                        near_pairs+=1
                        if near_pairs>max_near_pairs:
                            raise ValueError("Near-dedup work cap exceeded; use explicit bounded corpus or revise threshold")
                        candidates.add(j)
            for j in sorted(candidates):
                prev=shingles_by_index[j]
                if len(shingles&prev)/len(shingles|prev)>=near_duplicate_threshold:
                    if find(i)!=find(j):
                        near_unions+=1
                    union(i,j)
            shingles_by_index[i]=shingles
            for sh in sorted(shingles):
                postings[sh].append(i)
    groups=defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    from dataclasses import replace
    records=[]
    # ID depends only on component lineage, not targets or accidental order.
    # A new lineage edge changes this identity; freeze a corpus manifest
    # before training, never re-use an old assignment after corpus mutation.
    for members in groups.values():
        declared={parsed[i][1] for i in members if parsed[i][1] is not None}
        if len(declared)>1:
            raise ValueError("Declared train/dev/reserve conflict in a connected family")
        component_id=_hash(sorted({_norm(parsed[i][0].family_id) for i in members}),
                           sorted({_norm(parsed[i][0].scene_id) for i in members}),
                           sorted({_norm(parsed[i][0].contrast_group) for i in members}),
                           sorted({(parsed[i][0].source,parsed[i][0].source_document_id or "") for i in members}))
        u=int(_hash(split_seed,component_id)[:16],16)/2**64
        split=next(iter(declared)) if declared else ("reserve" if u<reserve_fraction else
                   "dev" if u<reserve_fraction+dev_fraction else "train")
        for i in members:
            if i not in duplicate_indices:
                records.append(replace(parsed[i][0],component_id=component_id,split=split))
    records.sort(key=lambda r:(r.split,r.component_id,r.key))
    stats={split:{"records":sum(r.split==split for r in records),
                  "families":len({r.component_id for r in records if r.split==split}),
                  "scored_positions":sum(r.scored_positions for r in records if r.split==split)}
           for split in SPLITS}
    role_status=Counter(r.teacher.query_role_status for r in records)
    manifest={"format":FORMAT,"record_key_policy":RECORD_KEY_POLICY,"tokenizer_sha256":tokenizer_sha256,"vocab_size":VOCAB_SIZE,"eos_token_id":EOS_ID,
              "records_sha256":_record_stream_digest(asdict(r) for r in records),
              "input_lineage_sha256":_record_stream_digest((asdict(r),s) for r,s in parsed),
              "input_count":n,"duplicates_excluded":len(duplicate_indices),"compiled_count":len(records),
              "split_seed":split_seed,"dev_fraction":dev_fraction,"reserve_fraction":reserve_fraction,
              "split_policy":"connected family+scene+contrast+document+exact normalized text/prompt/token IDs+complete graph, before sharding",
              "near_duplicate_threshold":near_duplicate_threshold,"near_pairs_checked":near_pairs,
              "near_components_merged":near_unions,"semantic_dedup_claimed":False,
              "license_verification":"declared metadata only; independent rights review required",
              "source_revision_missing":sum(r.source_revision is None for r,_ in parsed),
              "source_document_id_missing":sum(r.source_document_id is None for r,_ in parsed),
              "role_query_status":dict(sorted(role_status.items())),
              "provenance":[{"source":source,"source_revision":revision,"license":lic}
                            for source,revision,lic in sorted({(r.source,r.source_revision or "",r.license) for r,_ in parsed})],
              "splits":stats}
    corpus=CompiledCorpus(tuple(records),manifest)
    del indexes,seen_prompt
    corpus.verify_disjoint()
    return corpus


class TraceWindows:
    """Teacher-forced, document-local windows preserving an answer-only mask.

    Context before the scored window is replayed with valid=True, loss=False.
    Prefix tokens from another record are never read. Padding uses EOS ID with
    both masks false. Every response token and its final EOS is scored once.
    With context=0, the first answer window may lose prompt history; for
    full-prompt training request sufficient context or a full record window.
    """
    def __init__(self, records, length, *, context=0):
        if type(length) is not int or length<1 or type(context) is not int or context<0:
            raise ValueError("Invalid window/context")
        self.records=tuple(records)
        self.length=length
        self.context=context
        self.index=tuple((r,i) for r in self.records
                         for i in range(len(r.raw.prompt_ids)-1, len(r.raw.prompt_ids)+len(r.teacher.answer_ids),length))
    def __len__(self):return len(self.index)
    def __getitem__(self,index):
        import torch
        if not 0<=index<len(self):
            raise IndexError(index)
        r,start=self.index[index]
        tokens=r.raw.prompt_ids+r.teacher.answer_ids+(EOS_ID,)
        left=max(0,start-self.context)
        stop=min(start+self.length,len(tokens)-1)
        n=stop-left
        x=torch.full((self.length+self.context,),EOS_ID,dtype=torch.long)
        y=x.clone()
        valid=torch.zeros_like(x,dtype=torch.bool);loss=valid.clone()
        x[:n]=torch.tensor(tokens[left:stop])
        y[:n]=torch.tensor(tokens[left+1:stop+1])
        valid[:n]=True;loss[start-left:n]=True
        return x,y,valid,loss

    def role_annotation(self,index):
        """Oracle-only role tokens at local onset; None in unrelated windows.

        No target or foil token is read by this method.  The first answer
        *prediction* occurs with final prompt token as input. Context replay
        can include that onset even if it is unscored in the current window.
        """
        if not 0<=index<len(self):
            raise IndexError(index)
        r,start=self.index[index]
        onset=len(r.raw.prompt_ids)-1
        left=max(0,start-self.context)
        if not left<=onset<start+self.length:
            return None
        annotation=r.trace_annotation()
        if annotation is None:
            return None
        role_codes_tokens,query_role=annotation
        return {"role_codes_tokens":role_codes_tokens,"query_role":query_role,
                "onset_index":onset-left,"oracle_annotation":True}


@dataclass(frozen=True)
class CurriculumCandidate:
    key: str
    component_id: str
    groups: tuple[str, ...]
    feature: tuple[float, ...]
    cost: float
    gradient_alignment: float = 0.
    uncertainty: float = 0.


def select_curriculum(candidates: Iterable[CurriculumCandidate], *, budget,
                      max_per_family: int, min_coverage: Mapping[str,int] | None = None,
                      max_per_group: Mapping[str,int] | None = None,
                      regularization=1., alpha=1., beta=0., gamma=0., delta=1.):
    """Deterministic greedy gain/cost using logdet leverage; no test-side data.

    Groups should describe train-only roles/zones/routes. Coverage minima are
    prioritized until satisfied. Unmet minima raise (not a proof of global
    infeasibility: this is a greedy selector, not combinatorial optimization).
    Cost includes estimated fit/capture work provided by caller.
    """
    if (not math.isfinite(budget) or budget<=0 or type(max_per_family) is not int or max_per_family<1
            or not math.isfinite(regularization) or regularization<=0
            or any(not math.isfinite(v) or v<0 for v in (alpha,beta,gamma,delta))):
        raise ValueError("Invalid curriculum budget or coefficients")
    minima=dict(min_coverage or {});caps=dict(max_per_group or {})
    for bounds in (minima,caps):
        if any(not isinstance(k,str) or not k or type(v) is not int or v<0 for k,v in bounds.items()):
            raise ValueError("Invalid coverage thresholds")
    if any(g in caps and n>caps[g] for g,n in minima.items()):
        raise ValueError("Coverage minimum exceeds cap")
    candidates=sorted(candidates,key=lambda c:c.key)
    if not candidates or len({c.key for c in candidates})!=len(candidates):
        raise ValueError("Empty or duplicate curriculum candidates")
    d=len(candidates[0].feature)
    if not 1<=d<=1024:
        raise ValueError("Feature sketch dimension out of bounds")
    for c in candidates:
        if (not c.key or not c.component_id or len(c.feature)!=d or len(set(c.groups))!=len(c.groups)
                or not all(isinstance(g,str) and g for g in c.groups)
                or not np.isfinite(np.asarray(c.feature,dtype=np.float64)).all()
                or not math.isfinite(c.cost) or c.cost<=0 or not math.isfinite(c.gradient_alignment)
                or not -1<=c.gradient_alignment<=1 or not math.isfinite(c.uncertainty) or c.uncertainty<0):
            raise ValueError("Invalid candidate sketch/provenance/cost")
    # Maintain all leverage scores with the Sherman–Morrison rank-one
    # identity. A fresh quadratic form per candidate would cost O(N*d²);
    # one matrix-vector product updates the whole pool in O(N*d).
    # Bounded dense sketch pool, not corpus-sized native states.
    if len(candidates)*d>16_777_216:
        raise ValueError("Curriculum sketch pool too large; shortlist a bounded train-only pool")
    features=np.asarray([c.feature for c in candidates],dtype=np.float64)
    inverse=np.eye(d,dtype=np.float64)/regularization
    leverages=np.einsum("nd,nd->n",features,features)/regularization
    if not np.isfinite(leverages).all():
        raise ValueError("Nonfinite initial leverage")
    spent=0.;coverage=Counter();families=Counter();selected=[];gain_sum=0.
    remaining=np.ones(len(candidates),dtype=bool)
    while remaining.any():
        unresolved={g for g,v in minima.items() if coverage[g]<v}
        best=None
        for i,c in enumerate(candidates):
            if (not remaining[i] or spent+c.cost>budget
                    or families[c.component_id]>=max_per_family):
                continue
            if any(g in caps and coverage[g]>=caps[g] for g in c.groups):
                continue
            cover=len(unresolved.intersection(c.groups))
            if unresolved and not cover:
                continue
            gain=math.log1p(max(0.,float(leverages[i])))
            utility=(alpha*gain+beta*c.gradient_alignment+gamma*c.uncertainty+delta*cover)/c.cost
            if not math.isfinite(utility):
                raise ValueError("Nonfinite curriculum score")
            if best is None or utility>best[0]:
                best=(utility,i,gain)
        if best is None:
            break
        score,i,gain=best
        if score<=0 and not unresolved:
            break
        c=candidates[i];v=features[i]
        iv=inverse@v
        exact_leverage=max(0.,float(v@iv))
        if not math.isclose(max(0.,float(leverages[i])),exact_leverage,rel_tol=1e-8,abs_tol=1e-10):
            # Numerical drift would alter selection quality. Fail closed
            # instead of silently assigning a corrupt information score.
            raise ValueError("Curriculum leverage recurrence drift")
        denominator=1.+exact_leverage
        inverse-=np.outer(iv,iv)/denominator
        inverse=(inverse+inverse.T)*.5
        leverages-=np.square(features@iv)/denominator
        if (not np.isfinite(inverse).all() or not np.isfinite(leverages).all()
                or np.min(leverages)<-1e-8):
            raise ValueError("Nonfinite or negative leverage update")
        leverages=np.maximum(leverages,0.)
        remaining[i]=False
        spent+=c.cost;gain_sum+=gain;coverage.update(c.groups);families[c.component_id]+=1
        selected.append(c)

    unmet={g:n-coverage[g] for g,n in minima.items() if coverage[g]<n}
    if unmet:
        raise ValueError(f"Greedy curriculum did not satisfy coverage: {unmet}")
    return tuple(selected),{"cost":spent,"budget":budget,"coverage":dict(sorted(coverage.items())),
                            "families":dict(sorted(families.items())),"logdet_gain":gain_sum,
                            "selector":"greedy train-only Sherman-Morrison leverage, not a globally optimal coreset"}


def save_compiled(corpus: CompiledCorpus, destination):
    """Write a canonical JSONL+manifest bundle without overwriting an artifact."""
    from pathlib import Path
    root=Path(destination)
    corpus.verify_disjoint()
    if corpus.manifest.get("records_sha256")!=_record_stream_digest(asdict(r) for r in corpus.records):
        raise ValueError("Compiled records no longer match their manifest")
    _validate_loaded_manifest(corpus)
    root.mkdir(parents=True,exist_ok=False)
    for split in SPLITS:
        with (root/f"{split}.jsonl").open("x",encoding="utf-8") as f:
            for r in corpus.shard(split):
                f.write(json.dumps(asdict(r),ensure_ascii=False,sort_keys=True,
                                   separators=(",",":"),allow_nan=False)+"\n")
    (root/"manifest.json").write_text(json.dumps(corpus.manifest,indent=2,ensure_ascii=False,
                                                  allow_nan=False)+"\n",encoding="utf-8")

def _strict_json_object(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError("Duplicate compiled JSON key")
        result[key]=value
    return result


def _validate_loaded_manifest(corpus):
    """Check summaries recoverable from retained records, not omitted lineage."""
    m=corpus.manifest;records=corpus.records
    if (m.get("format")!=FORMAT or type(m.get("vocab_size")) is not int
            or m["vocab_size"]!=VOCAB_SIZE or type(m.get("eos_token_id")) is not int
            or m["eos_token_id"]!=EOS_ID):
        raise ValueError("Invalid compiled manifest format or tokenizer geometry")
    _digest(m.get("tokenizer_sha256"))
    stats={split:{"records":sum(r.split==split for r in records),
                  "families":len({r.component_id for r in records if r.split==split}),
                  "scored_positions":sum(r.scored_positions for r in records if r.split==split)}
           for split in SPLITS}
    role_status=dict(sorted(Counter(r.teacher.query_role_status for r in records).items()))
    # JSON identity rather than Python numeric equality: True/1 and 1.0/1
    # are not the same compiler count.
    if (_hash(m.get("splits"))!=_hash(stats) or _hash(m.get("role_query_status"))!=_hash(role_status)
            or type(m.get("compiled_count")) is not int or m["compiled_count"]!=len(records)
            or type(m.get("input_count")) is not int or type(m.get("duplicates_excluded")) is not int
            or m["duplicates_excluded"]<0
            or m["input_count"]!=len(records)+m["duplicates_excluded"]):
        raise ValueError("Compiled manifest summary/count mismatch")
    # Extra provenance entries may describe discarded exact duplicates.
    # Require retained entries and a well-defined table without claiming
    # rights verification or authenticating the omitted input lineage.
    provenance=m.get("provenance")
    if (not isinstance(provenance,list) or any(
            not isinstance(p,dict) or set(p)!={"source","source_revision","license"}
            or any(not isinstance(p[k],str) for k in p) for p in provenance)):
        raise ValueError("Invalid compiled manifest provenance")
    declared={(p["source"],p["source_revision"],p["license"]) for p in provenance}
    retained={(r.source,r.source_revision or "",r.license) for r in records}
    if not retained<=declared or len(declared)!=len(provenance):
        raise ValueError("Compiled manifest provenance mismatch")
    for field in ("source_revision","source_document_id"):
        actual=sum(getattr(r,field) is None for r in records)
        count=m.get(field+"_missing")
        if type(count) is not int or not actual<=count<=actual+m["duplicates_excluded"]:
            raise ValueError("Compiled manifest missing-source count mismatch")


def load_compiled(source, *, expected_tokenizer_sha256, expected_records_sha256=None,
                  encode: Callable[[str], Sequence[int]] | None = None):
    """Reload compiler output; integrity digest is not a signature.

    An optional caller-authenticated codec re-encodes retained prompt,
    canonical answer, and span texts. Alternative/foil source strings were
    not retained in v1, so only their ID validity and set relations can be
    checked here. A tokenizer hash alone is not a proof of token alignment.
    """
    from pathlib import Path
    root=Path(source)
    m=json.loads((root/"manifest.json").read_text(encoding="utf-8"),object_pairs_hook=_strict_json_object)
    if not isinstance(m,dict) or (encode is not None and not callable(encode)):
        raise ValueError("Invalid compiled manifest or optional native codec")
    _digest(expected_tokenizer_sha256)
    if expected_records_sha256 is not None and _digest(expected_records_sha256)!=m.get("records_sha256"):
        raise ValueError("Compiled records differ from the separately pinned digest")
    if (m.get("format")!=FORMAT or m.get("tokenizer_sha256")!=expected_tokenizer_sha256
            or m.get("vocab_size")!=VOCAB_SIZE or m.get("eos_token_id")!=EOS_ID):
        raise ValueError("Compiled corpus/tokenizer mismatch")
    raw=[]
    for split in SPLITS:
        with (root/f"{split}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                obj=json.loads(line,object_pairs_hook=_strict_json_object)
                if not isinstance(obj,dict) or obj.get("split")!=split:
                    raise ValueError("Compiled shard split contamination")
                raw.append(obj)
    raw.sort(key=lambda r:(r["split"],r["component_id"],r["key"]))
    if _record_stream_digest(raw)!=m["records_sha256"] or len(raw)!=m["compiled_count"]:
        raise ValueError("Compiled records digest/count mismatch")
    records=[]
    for row in raw:
        view=dict(row["raw"])
        view["prompt_ids"]=tuple(view["prompt_ids"])
        teacher=dict(row["teacher"])
        teacher["answer_ids"]=tuple(teacher["answer_ids"])
        teacher["acceptable_ids"]=tuple(tuple(x) for x in teacher["acceptable_ids"])
        if teacher["foil_ids"] is not None:
            teacher["foil_ids"]=tuple(teacher["foil_ids"])
        if any(not isinstance(p,dict) or set(p)!={"frame","roles"}
               for p in teacher["predicates"]):
            raise ValueError("Unknown or invalid compiled predicate fields")
        teacher["predicates"]=tuple(Predicate(p["frame"],tuple(
            RoleSpan(**{**r,"token_ids":tuple(r["token_ids"])}) for r in p["roles"]))
            for p in teacher["predicates"])
        record=TraceRecord(**{**row,"raw":TraceInput(**view),"teacher":TraceSupervision(**teacher)})
        for field in ("family_id","scene_id","contrast_group","source","license","annotation_source",
                      "variant","text","query","response"):
            _text(getattr(record,field),"compiled "+field)
        for field in ("source_revision","source_document_id"):
            value=getattr(record,field)
            if value is not None:_text(value,"compiled "+field)
        if (type(record.confidence) not in (int,float) or not math.isfinite(record.confidence)
                or not 0<=record.confidence<=1
                or (record.source.startswith("synthetic:") and record.annotation_source.lower()
                    not in ("graph","synthetic","graph-derived"))):
            raise ValueError("Invalid compiled confidence or synthetic annotation provenance")
        for ids in (record.raw.prompt_ids,record.teacher.answer_ids,*record.teacher.acceptable_ids,
                    *((record.teacher.foil_ids,) if record.teacher.foil_ids is not None else ())):
            if not ids or any(type(i) is not int or not 0<=i<EOS_ID for i in ids):
                raise ValueError("Invalid compiled native IDs")
        if (record.raw.prompt!=record.text.rstrip()+"\n"+record.query.lstrip()
                or record.key!=_record_key(record.raw.prompt, record.raw.prompt_ids,
                                           m.get("record_key_policy", LEGACY_RECORD_KEY_POLICY))):
            raise ValueError("Compiled prompt differs from original input text")
        if (record.teacher.answer_ids not in record.teacher.acceptable_ids
                or record.teacher.foil_ids in record.teacher.acceptable_ids
                or record.teacher.acceptable_ids!=tuple(sorted(set(record.teacher.acceptable_ids)))):
            raise ValueError("Compiled target/foil set inconsistency")
        if (record.teacher.query_role is not None
                and record.teacher.query_role!=_role_name(record.teacher.query_role)):
            raise ValueError("Invalid compiled query role")
        if encode is not None and (_ids(encode,record.raw.prompt,"compiled prompt")!=record.raw.prompt_ids
                or _ids(encode,record.response,"compiled answer")!=record.teacher.answer_ids):
            raise ValueError("Compiled prompt/answer differs from supplied native codec")
        for p in record.teacher.predicates:
            _text(p.frame,"compiled predicate frame")
            seen=set()
            for r in p.roles:
                if r.role in seen or r.role!=_role_name(r.role) or r.status not in {"observed","unknown","unsupported"}:
                    raise ValueError("Invalid compiled role")
                seen.add(r.role)
                if (r.role in NATIVE_ROLES)!=(r.status!="unsupported"):
                    raise ValueError("Compiled role status inconsistent with native support")
                if r.text is None:
                    if r.start is not None or r.end is not None or r.token_ids or r.status=="observed":
                        raise ValueError("Invalid empty compiled role span")
                elif (r.status=="unknown" or type(r.start) is not int or type(r.end) is not int
                      or not 0<=r.start<r.end<=len(record.text) or record.text[r.start:r.end]!=r.text
                      or not r.token_ids or any(type(i) is not int or not 0<=i<EOS_ID for i in r.token_ids)):
                    raise ValueError("Invalid compiled role span or IDs")
                if encode is not None and r.text is not None and _ids(encode,r.text,"compiled role")!=r.token_ids:
                    raise ValueError("Compiled role span differs from supplied native codec")
            if not set(NATIVE_ROLES)<=seen:
                raise ValueError("Missing compiled native-role status")
        if record.teacher.query_role_status!=_query_role_status(record.teacher.query_role,record.teacher.predicates):
            raise ValueError("Compiled query role status inconsistent with observed spans")
        records.append(record)
    corpus=CompiledCorpus(tuple(records),m)
    if _record_stream_digest(asdict(r) for r in records)!=m["records_sha256"]:
        raise ValueError("Materialized compiled records differ from authenticated content")
    # Release the decoded JSON copies before building the lineage index.
    del raw
    corpus.verify_disjoint()
    _validate_loaded_manifest(corpus)
    return corpus
