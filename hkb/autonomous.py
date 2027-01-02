"""One bounded theory-formation loop with an observation-only callback."""
from dataclasses import dataclass
from .formation import Contest, Design, form
from .grouping import assemble, group_laws
from .witness import Unresolved


@dataclass(frozen=True)
class InvestigationResult:
    status: str
    design: Design | None
    contest: Contest | None

    def audit(self, first, second):
        """Both panels must be new (residual samples, target sample) pairs."""
        if self.status != "ready":
            raise Unresolved(self.status)
        return self.contest.audit(assemble(self.design, *first), assemble(self.design, *second))


def build_theory(samples, target_name, calibration, menus, measure, *, design=None):
    """Infer groups unless supplied, then issue one target-free query per menu.

    measure(point, number) returns only the named residual samples for that
    particular intervention. Neither audit nor the hidden outcome is an input.
    """
    menus = tuple(menus)
    if not menus:
        raise ValueError("reserve at least one intervention")
    if target_name in samples or (design is not None and design.target != target_name):
        raise ValueError("check target identity and remove target from the opening")
    current = None
    try:
        if design is None:
            design = group_laws(samples, target_name)
        current = form(assemble(design, samples), calibration)
        for k, menu in enumerate(menus):
            question = current.ask(menu, challenge=True)
            data = measure(question.point, k)
            current = current.answer(question, assemble(design, data))
            if not current.candidates:
                if k+1 == len(menus) or current.revised_at:
                    raise Unresolved("all_refuted")
                current = current.revise()
        status = "ready" if len(current.candidates) == 1 else "ambiguous"
    except Unresolved as exc:
        status = str(exc)
    return InvestigationResult(status, design, current)
