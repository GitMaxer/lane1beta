"""Opt-in witnessed lexical geometry over one ExperienceCore, not a second M.

Blue's induced marker/value grammar is a derived candidate index; its labels
come only from independently corroborated HKB facts. Yellow's recovered-field
qualification guards every dependency. Like Orange's dependency-local lease,
a global generation change can preserve the derived index only when every
training address, source pin, field and independently pinned text is unchanged.
The literal grammar cannot grant factual or execution authority.
"""
from dataclasses import dataclass, field
from hashlib import sha256

from .experience_core import ExperienceCore, CandidateFrame
from ..hkb.contract import Query, decode, encode, integer, name, require
from ..hkb.joint import factual
from ..hkb.lattice import Field
from ..hkb.superposition import address
from ..hmce.vsa2_projector.semantic_atlas import _vec
from ..blue_wave19_context_source import learned_lexicon as blue
from ..yellow.y286.bridge import qualified

MAX_ROWS = 1024
VERSION = "ukc.witnessed-lexical-lease.v1"


def _hash(v):
    return sha256(encode(v)).hexdigest()


def _sha(v):
    require(type(v) is str and len(v) == 64 and all(c in "0123456789abcdef" for c in v),
            "independently held SHA256 required")
    return v


def _text(text):
    require(type(text) is str and 0 < len(text.encode("utf8")) <= 512,
            "bounded exact source text")
    return sha256(text.encode("utf8")).hexdigest()


def _tokens(ids):
    require(type(ids) is tuple and 0 < len(ids) <= 512
            and all(type(i) is int and 0 <= i < 50257 for i in ids),
            "bounded exact native BPE IDs")
    return ids


def input_pin(tokenizer_pin, text, ids, view64):
    """Observer-held numeric/text receipt; hash alone is not source authority."""
    return _hash((VERSION, _sha(tokenizer_pin), _text(text), _tokens(ids), _vec(view64)))


@dataclass(frozen=True)
class Example:
    """Exact witnessed text; its SHA must also be the active HKB event ID.

    This is external evidence, not an inferred output. Query bytes are already
    independently supplied and resolve exactly one source episode in HKB.
    """
    query: bytes
    text: str
    ids: tuple
    def __post_init__(self):
        require(type(self.query) is bytes and Query.parse(self.query).wire() == self.query,
                "canonical observed query")
        _text(self.text)
        _tokens(self.ids)


@dataclass(frozen=True)
class _Dependency:
    query: bytes
    text_sha: str
    proof: str
    pins: tuple
    group: tuple
    address: tuple


@dataclass(frozen=True)
class LexicalRead:
    status: str
    generation: str
    model_pin: str
    input_pin: str
    categories: tuple | None = None
    frame: CandidateFrame | None = None
    execution_permitted: bool = field(default=False, init=False)


def _witness(body, memory, packet, text_sha, axes):
    q = Query.parse(packet)
    require(q.provenance == text_sha and q.levels == () and q.micro == ()
            and not q.uncertain and len(q.orientations) == 1,
            "source observation requires exact text provenance and independent direction")
    f = factual(body, q)
    # Event identity explicitly commits the observed UTF8 bytes. The event
    # owner and corroborating source groups are the factual authority, not a
    # caller-provided string or a digest computed from a proposed label.
    require(f.evidence.status == "observed" and f.evidence.events == ("text:"+text_sha,)
            and not f.conflict_mask and len(f.evidence.groups) >= 2,
            "independently witnessed text event required")
    rows = {i: (l, p) for i, l, p in f.paired.rows}
    require(set(rows) == {i for i, _ in axes}, "exact observed typed field layout")
    categories = []
    for i, level in axes:
        l, p = rows[i]
        require(l == level and sorted(p) == [0., 0., 1.], "observed categorical pole and ordinal")
        categories.append(p.index(1.))
    key = address(q)
    proof, pins = qualified(memory, key)
    require(tuple(pins) == f.evidence.pins, "inconsistent factual recovery")
    dep = _Dependency(packet, text_sha, proof, tuple(pins), f.evidence.groups, key)
    return dep, tuple(categories)


class LexicalLease:
    """Process-local derived grammar on the existing immutable owner.

    Construction and search are opt-in. Tokenizer callbacks are trusted local
    reader code under a declared external asset pin, not adversarial plugins.
    Generation/receipt checks protect against stale public owner transactions,
    not arbitrary Python mutation of private fields. No persistence or native
    registration of the inferred grammar.
    """
    __slots__ = ("_owner", "_location", "_predicate", "_roles", "_axes",
                 "_tokenizer_pin", "_encoder", "_decoder", "_deps", "_lex",
                 "_lex_pin", "_validated", "_width", "_seed")

    def __init__(self, owner, examples, axes, tokenizer_pin, encoder, decoder,
                 *, expected_digest, source_layout=(256, 9413)):
        require(type(owner) is ExperienceCore and owner.digest() == _sha(expected_digest),
                "exact current shared owner")
        require(type(examples) is tuple and 1 <= len(examples) <= MAX_ROWS
                and all(type(e) is Example for e in examples), "bounded immutable cohort")
        require(type(axes) is tuple and 2 <= len(axes) <= 8
                and all(type(a) is tuple and len(a) == 2 and type(a[0]) is int
                        and 0 <= a[0] < 64 and type(a[1]) is int and 0 <= a[1] < 64 for a in axes)
                and axes == tuple(sorted(set(axes))) and len({i for i, _ in axes}) == len(axes),
                "declared ordered typed axes")
        require(type(source_layout) is tuple and len(source_layout) == 2
                and type(source_layout[0]) is int and source_layout[0] in (256, 512)
                and type(source_layout[1]) is int and 0 <= source_layout[1] < 2**32,
                "bounded source memory layout")
        require(callable(encoder) and callable(decoder), "trusted tokenizer callbacks")
        self._owner, self._axes = owner, axes
        self._encoder, self._decoder, self._tokenizer_pin = encoder, decoder, _sha(tokenizer_pin)
        self._width, self._seed = source_layout
        catalog, body, _, scope, _ = owner._active()
        first = Query.parse(examples[0].query)
        require(len(first.orientations) == 1, "single observed source orientation")
        fst = address(first)
        self._location, self._predicate, self._roles = fst[:3], fst[3], (fst[4], fst[6])
        require(self._location[0] == scope, "source and owner scope")
        memory = owner._read_memory(body, ((self._predicate,), self._width, self._seed))
        deps, observations, groups, texts, addresses = [], [], set(), set(), set()
        for e in examples:
            h = _text(e.text)
            require(_tokens(tuple(encoder(e.text))) == e.ids and decoder(list(e.ids)).strip() == e.text.strip(),
                    "exact source token boundary")
            dep, cats = _witness(body, memory, e.query, h, axes)
            k = dep.address
            require(k[:3] == self._location and k[3] == self._predicate
                    and (k[4], k[6]) == self._roles, "same typed source context and role schema")
            require(k not in addresses and h not in texts and groups.isdisjoint(dep.group),
                    "independent source texts, addresses and groups")
            addresses.add(k); texts.add(h); groups.update(dep.group)
            deps.append(dep)
            observations.append((h, e.text, cats))
        self._deps = tuple(deps)
        source_pin = _hash((VERSION, self._location, self._predicate, self._roles, axes,
                            self._tokenizer_pin, source_layout,
                            tuple((d.address, d.text_sha, d.proof, d.pins) for d in self._deps)))
        self._lex = blue.learn(tuple(observations), encoder, decoder, source_pin, dimensions=len(axes))
        self._lex_pin = self._lex.digest()
        require(owner.digest() == expected_digest, "source changed during compile")
        self._validated = expected_digest

    def digest(self):
        return self._lex_pin

    def _current(self, generation):
        require(self._lex.digest() == self._lex_pin, "changed derived grammar")
        if self._owner.digest() != generation:
            return False
        # Any global commit requires validating the exact original independent
        # witnesses. Unrelated change can preserve the same derived geometry.
        if generation == self._validated:
            return True
        _, body, _, _, _ = self._owner._active()
        memory = self._owner._read_memory(body, ((self._predicate,), self._width, self._seed))
        try:
            for old in self._deps:
                fresh, _ = _witness(body, memory, old.query, old.text_sha, self._axes)
                if fresh != old:
                    return False
        except (ValueError, AssertionError, RuntimeError):
            return False
        require(self._owner.digest() == generation, "source changed during dependency validation")
        self._validated = generation
        return True

    def search(self, text, ids, view64, *, expected_pin, expected_input_pin,
               expected_digest, tokenizer_pin, location, predicate, from_role, to_role,
               width=256, seed=9413, **bounds):
        """Candidate-only content read, never inserts literal identity into query."""
        generation = self._owner.digest()
        require(generation == _sha(expected_digest), "stale caller generation")
        require(self._lex_pin == _sha(expected_pin) and self._tokenizer_pin == _sha(tokenizer_pin),
                "wrong model or tokenizer pin")
        view64 = _vec(view64)
        p = input_pin(tokenizer_pin, text, ids, view64)
        require(p == _sha(expected_input_pin), "foreign input receipt")
        def finish(status, categories=None, frame=None):
            require(self._owner.digest() == generation, "generation changed during read")
            return LexicalRead(status, generation, self._lex_pin, p, categories, frame)
        require(type(location) is tuple and len(location) == 3, "typed content scope")
        if location != self._location:
            return finish("foreign_context")
        for v in (predicate, from_role, to_role):name(v)
        require((from_role, to_role) == self._roles, "explicit matching role schema")
        if not self._current(generation):
            return finish("stale_lexicon")
        require(_tokens(tuple(self._encoder(text))) == ids and self._decoder(list(ids)).strip() == text.strip(),
                "exact input token boundary")
        status, cats, _ = blue.resolve(self._lex, text, self._encoder, self._decoder, self._lex.source_pin)
        if status != "observed_source_cue":
            return finish(status)
        # External axis schema maps learned categorical coordinates to the
        # corresponding simplex pole. It remains a predicted cue, not a fact.
        cue = Field(tuple((i, l, tuple(float(j == c) for j in range(3)))
                          for (i, l), c in zip(self._axes, cats, strict=True)))
        frame = self._owner.search(location, predicate, from_role, to_role, cue, view64,
                                   predicates=(predicate,), width=width, seed=seed, **bounds)
        require(not frame.execution_permitted and (frame.search is None or not frame.search.execution_permitted),
                "candidate-only content search")
        return finish(frame.status, cats, frame)
