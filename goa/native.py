"""Opt-in boundary to Lane 1 NKB-3 GeometricKnowledgePort. No tick or write."""
from hkb.core import digest
from .atlas import State


def from_port(port, lease, question, *, energy, recurrent, chemistry, max_zones):
    """Call on each read. A plan is ephemeral and cannot stand in for delivery."""
    roles = ("object", "relation", "context")
    demand = {role: sum(t.weight for t in question.terms if t.axis.role == role)
              for role in roles}
    choice = port.adapt(lease, energy, recurrent, chemistry, demand, max_budget=max_zones)
    plan = port.plan(lease, choice.activation)
    pairs = port.interaction(lease, choice.activation)
    gains = tuple((route.address.role, float(route.lane.weight)) for route in plan.routes)
    pin = digest([lease.lineage, lease.bank_revision, lease.context_epoch,
                  choice.budget, gains, list(choice.activation.zones),
                  [int(p.pair_index) for p in pairs]])
    port.validate(lease)
    return State(len(question.terms), gains, pin), choice, pairs


def interpret(port, lease, engine, graph, question, origin, candidates, **signals):
    state, choice, pairs = from_port(port, lease, question, **signals)
    proposal = engine.rank(graph, question, state, origin, candidates)
    port.validate(lease)
    return proposal, choice, pairs
