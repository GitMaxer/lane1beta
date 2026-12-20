"""Transactional local recalibration for the two-perspective language profile.

Run at a consolidation boundary on authenticated paired teaching tapes. It
has no access to free evaluation or the next question. The gate here governs
publication of a learning update only. It never vetoes a generated token.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
import torch

from .experience import ActiveExperience
from .local_projector import LocalProjector
from .partner_trace import counterpart, read_population, validate_gate
from .role_product import fit_ordered_basis, role_product, validate_product


@dataclass(frozen=True)
class PairedEvent:
    """Teacher-owned ordered identities, plus two verified pre-read tapes.

    The supervisor supplies role order independently of presentation order.
    No names or token IDs are supplied to the inference-time role operator.
    """
    uid: str
    outgoing: int
    incoming: int
    observations: tuple


def _replay(bank, basis, gate):
    rows = []
    for x, *_ in bank:
        seq = x.clone()
        seq[0,384:512] = role_product(x[0,:64], basis)
        trace = counterpart(seq[0,384:512])
        for i in range(1,len(seq)):
            seq[i,384:512] = read_population(x[i], trace, gate)
        rows.append(seq)
    return torch.cat(rows)


def _accuracy(onsets, basis):
    # The canonical sign can change at an argmax crossing. Infer it only
    # from the teaching block, never from a held-out query.
    values = (onsets.double() - basis["center"]) @ basis["axis"]
    signs = values.new_tensor([1.,-1.]).repeat(len(values)//2)
    return int(((values * signs) * torch.sign(values @ signs) > 0).sum())


def _check_bank(profile, episodes):
    journal = ActiveExperience.from_state(profile["experience"])
    expected = {key:tuple(sorted(pair)) for key,pair,_,_ in
                journal.state_dict()["receipts"] if journal.contains(key)}
    if len(set(expected.values()))<2 or len(episodes)!=len(expected):
        raise ValueError("Incomplete paired replay")
    edges, bank = [], []
    for event in episodes:
        if (not isinstance(event, PairedEvent) or len(event.observations)!=2 or
                event.uid not in expected or
                expected.pop(event.uid)!=tuple(sorted((event.outgoing,event.incoming)))):
            raise ValueError("Missing, duplicate or inconsistent teaching receipt")
        rows = {r[1][0]:r for r in event.observations if r[1]}
        if set(rows)!={event.outgoing,event.incoming}:
            raise ValueError("Both directed views are required")
        a,b = rows[event.outgoing],rows[event.incoming]
        if not (a[1][0]==b[2] and b[1][0]==a[2] and a[3]==b[3]==tuple(sorted((a[2],b[2])))):
            raise ValueError("Paired event mismatch")
        for x,tokens,peer,edge in (a,b):
            if (x.shape!=(len(tokens),516) or x.dtype!=torch.float32 or
                    x.device.type!="cpu" or tokens.count(peer)!=1 or
                    not torch.isfinite(x).all() or not (x.norm(dim=1)>0).all()):
                raise ValueError("Incomplete teaching evidence")
        edges.append(a[3])
        bank.extend((a,b))
    return bank,edges


@torch.no_grad()
def consolidate_focus(profile, observations):
    """Return a new profile and diagnostics, or the unchanged input.

    observations are PairedEvent objects matching the committed receipts.
    Each view is (pre-read features, tokens, partner, sorted edge).
    The caller verifies the physical tape hashes. Reconstruct the prior fit
    to prevent skipped, duplicate or already mixed evidence. Re-estimate only
    for a signed transfer gain with no lost correct teacher decisions.
    """
    from .coincidence_sll import CoincidenceLanguageLoop
    stats, ids = profile["statistics"], profile["ids"]
    if (profile["architecture_id"] != CoincidenceLanguageLoop.PARTNER_TRACE
            or profile["cfg"]["onset_code"]!="partner-trace"
            or "retention" in stats or stats["ids"]!=ids):
        raise ValueError("Expected an unconstrained partner-trace profile")
    bank,edges = _check_bank(profile, list(observations))
    basis, gate = profile["role_basis"], profile["partner_gate"]
    validate_product(basis)
    validate_gate(gate)
    x = _replay(bank,basis,gate)
    labels = [t for _,row,*_ in bank for t in row]
    classes = torch.tensor([ids.index(t) for t in labels])
    y = torch.nn.functional.one_hot(classes,len(ids)).double()
    if (not torch.equal(y.sum(0).long(),stats["counts"])
            or not torch.allclose(x.double().T@x.double(),stats["gram"],atol=1e-10,rtol=1e-10)
            or not torch.allclose(x.double().T@y,stats["cross"],atol=1e-10,rtol=1e-10)):
        raise ValueError("Replay does not reconstruct the prior sufficient statistics")
    loop = SimpleNamespace(w_projector=torch.empty_like(profile["W"]), token_ids=ids,
                           d_features=x.shape[1],last_spike_nonzero=True)
    LocalProjector.resume(loop,stats).commit(loop)
    if not torch.equal(loop.w_projector,profile["W"]):
        raise ValueError("Prior weights do not match statistics")
    u = torch.stack([seq[0,:64] for seq,*_ in bank])
    correct = _accuracy(u,basis)
    record = dict(views=len(u),edges=len(set(edges)),prior_signs=correct,
                  accepted=False,reason="no_observed_gap")
    if correct==len(u):
        return profile,record
    target = u.new_tensor([1.,-1.]).repeat(len(edges))
    held = 0
    for edge in sorted(set(edges)):
        mask = torch.tensor([e==edge for e in edges]).repeat_interleave(2)
        if int((~mask).sum()) < 4:
            return profile,dict(record,reason="insufficient_alternatives")
        candidate,orientation = fit_ordered_basis(u[~mask],stats["ridge"])
        pred = (u[mask].double()-candidate["center"])@candidate["axis"]
        held += int((pred * orientation * target[mask] > 0).sum())
    record["excluded_edge_signs"] = held
    if held<=correct:
        return profile,dict(record,reason="no_transfer_gain")
    updated,_ = fit_ordered_basis(u,stats["ridge"])
    z = _replay(bank,updated,gate)
    # Rebuild from pre-read evidence once. Never count replay as new experience.
    fit = LocalProjector(loop.d_features,ids,stats["ridge"])
    for row,t in zip(z,labels,strict=True):
        loop.last_features = row
        fit.observe(loop,t)
    fit.commit(loop)
    before = (x @ profile["W"]).argmax(1)==classes
    after = (z @ loop.w_projector).argmax(1)==classes
    record.update(prior_correct=int(before.sum()),new_correct=int(after.sum()),
                  decisions=len(labels),lost=int((before & ~after).sum()),
                  updated_signs=_accuracy(u,updated))
    if record["lost"] or record["updated_signs"]<=correct:
        return profile,dict(record,reason="prior_decision_or_focus_regression")
    return (dict(profile,role_basis=updated,W=loop.w_projector,statistics=fit.state_dict()),
            dict(record,accepted=True,reason="recalibrated"))
