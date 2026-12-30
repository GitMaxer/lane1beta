"""Carry complete parse alternatives through the actual HKB relation program.

No new memory body, facts, learned coefficients, or native hooks. The producer
supplies branch masses; they are not posterior probabilities. Marginals are a
reporting view only; the branch-indexed state is the computational result.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
from math import fsum

import numpy as np

from ..global_merge.unified_read import read as single_read
from ..hkb.alternatives import VERSION, _parse
from ..hkb.contract import LABELS, Query, decode, encode, name, require
from ..hkb.navigation_frame import navigate_read
from ..hkb.relations import MAX_DEPTH
from ..hkb.joint import factual
from ..hkb.superposition import Memory, address, basis
from ..hkb.trajectory import Program, components, condition, signal, travel


@dataclass(frozen=True)
class BranchTrajectory:
    identity: str
    mass: float
    dependence: str
    status: str
    failed_step: int | None
    components: tuple


@dataclass(frozen=True)
class JointTrajectory:
    packet_sha: str
    atlas: str
    memory: str
    theta: str
    path: tuple
    status: str
    navigation: bytes
    branches: tuple = ()
    marginals: tuple = ()

    @property
    def execution_permitted(self):
        return False

    def wire(self):
        return encode({
            "version": "purple.joint-trajectory.v1",
            "packet_sha": self.packet_sha,
            "atlas": self.atlas,
            "memory": self.memory,
            "theta": self.theta,
            "path": self.path,
            "status": self.status,
            "navigation": decode(self.navigation),
            "branches": [vars(b) for b in self.branches],
            "marginals": self.marginals,
            "execution_permitted": False,
        })


def _same_facts(a, b):
    # All alternatives have the same route; only their exact query digest
    # differs. No comparison of semantic scores can authorize a fact.
    return replace(a, evidence=replace(a.evidence, query_sha="")) == replace(
        b, evidence=replace(b.evidence, query_sha=""))


def _reference(memory, program, path, choices, facts):
    rows = []
    for label, (mass, dependence, raw) in sorted(choices.items()):
        result = travel(memory, program, raw, path)
        require(_same_facts(result.facts, facts), "inconsistent factual lanes")
        rows.append(BranchTrajectory(label, mass, dependence, result.status,
                                     result.failed_step, result.inferred))
    return rows


def _batch(memory, program, path, choices, facts):
    """Recover one shared distributed page, then run all independent columns.

    Only branch-local conditioning is nonlinear; never condition the mean cue.
    The admitted frozen Law is a partial orthogonal permutation on complete
    triads. Each column has its own support test. This is not a joint law
    that can infer unknown within-branch dependence.
    """
    parsed = [(k, mass, dep, Query.parse(raw))
              for k, (mass, dep, raw) in sorted(choices.items())]
    key = address(parsed[0][-1])
    require(all(address(q) == key and _same_facts(factual(memory.owner, q), facts)
                for _, _, _, q in parsed), "inconsistent factual lanes")
    def common(status):
        return [BranchTrajectory(k,m,d,status,None,()) for k,m,d,_ in parsed]
    if not program.content_current():
        return common("invalid_theta")
    if not memory.current() or not program.epoch_current():
        return common("stale")
    if facts.evidence.status != "observed":
        return common(facts.evidence.status)
    if key[:3] != program.location:
        return common("wrong_context")
    if set(facts.evidence.groups).intersection(program.groups):
        return common("group_overlap")
    if facts.conflict_mask or facts.insufficient_mask:
        return common("disputed_field")
    if facts.micro_mask != facts.paired.mask or not facts.paired.rows:
        return common("incomplete_field")
    status, field = memory.recover(key)
    if field is None:
        return common(status)
    rows = common("incompatible_cue")
    active = []
    for i, (_, _, _, q) in enumerate(parsed):
        x = condition(field, q)
        if x is not None:
            active.append((i, signal(x, memory.width)))
    h = basis(memory.width)
    laws = {law.name: law for law in program.laws}
    for step, op in enumerate(path, 1):
        if not active:
            break
        if op not in laws:
            for i, _ in active:
                rows[i] = replace(rows[i], status="unknown_relation", failed_step=step)
            active = []
            break
        law = laws[op]
        z = np.column_stack([x for _, x in active])
        a, b = h[:, law.source], h[:, law.destination]
        coeff = a.T @ z
        residual = np.max(np.abs(a @ coeff - z), axis=0)
        dest = b @ coeff
        keep = []
        for j,(i,_) in enumerate(active):
            if residual[j] > 1e-10:
                rows[i] = replace(rows[i], status="unsupported", failed_step=step)
            else:
                keep.append((i,dest[:,j]))
        active = keep
    for i,x in active:
        rows[i] = replace(rows[i], status="inferred", components=components(x))
    return rows


def read(memory, program, packet, catalog, view64, path, *, proposal=None, batched=True):
    """Wave14-compatible dispatch; the v1 single path remains unmodified."""
    require(type(memory) is Memory and type(program) is Program and type(packet) is bytes,
            "typed memory/program/packet")
    if decode(packet).get("version") != VERSION:
        return single_read(memory, program, packet, catalog, view64, path, proposal=proposal)
    require(type(path) is tuple and 1 <= len(path) <= MAX_DEPTH and
            all(name(p) for p in path), "ordered relation program")
    choices = _parse(packet)
    pins = (catalog.digest(), memory.generation, program.digest,
            memory.owner._atlas.epoch, program.calibration._atlas.epoch)
    nav = navigate_read(memory.owner, packet, catalog, view64, proposal=proposal)
    status = decode(nav.route)["semantic_spaces"]["status"]
    branches, marginals = (), ()
    if not program.content_current():
        status = "invalid_theta"
    elif not memory.current() or not program.epoch_current():
        status = "stale"
    elif not memory.content_current():
        status = "interference"
    elif status == "routed":
        require(type(batched) is bool, "boolean batch selector")
        run = _batch if batched else _reference
        rows = run(memory, program, path, choices, nav.joint.facts)
        if not all(b.status == "inferred" for b in rows):
            # Preserve diagnostics and mass, but withhold successful branch
            # content too. Never silently renormalize onto surviving paths.
            branches = tuple(replace(b, components=()) for b in rows)
            status = "alternative_refused"
        else:
            maps = [dict(b.components) for b in rows]
            if any(set(m) != set(maps[0]) for m in maps):
                branches = tuple(replace(b, components=()) for b in rows)
                status = "support_mismatch"
            else:
                branches = tuple(rows)
                marginals = tuple(
                    (k, tuple(fsum(b.mass * m[k][j] for b, m in zip(rows, maps, strict=True))
                              for j in range(3)))
                    for k in sorted(maps[0], key=LABELS.index)
                )
                status = "inferred_alternatives"
    require(pins == (catalog.digest(), memory.generation, program.digest,
                     memory.owner._atlas.epoch, program.calibration._atlas.epoch)
            and nav.atlas_digest == pins[0], "generation changed during read")
    return JointTrajectory(sha256(packet).hexdigest(), *pins[:3], path, status,
                           nav.wire(), branches, marginals)


def current(memory, program, packet, catalog, view64, path, prior, *, proposal=None, batched=True):
    return (memory.current() and program.current() and memory.content_current()
            and prior == read(memory, program, packet, catalog, view64, path, proposal=proposal, batched=batched))
