"""Local contrast traces for compact CA3 profiles. No decoder or token targets."""
from __future__ import annotations

import torch

from .word_address import word_addresses


def _atoms(text):
    return set(word_addresses(text.casefold()))


def _unit(x):
    norm = x.norm()
    if not torch.isfinite(norm) or not norm:
        raise ValueError("Missing or non-finite sensory direction")
    return x / norm


class ContrastMemory:
    """Bind the cue elements missing in a counterexample to its sensory trace.

    The teacher supplies counterexamples for an existing memory. At recall the
    proportion of missing discriminants controls the competing sensory drive.
    There is no global rejection threshold and nothing here can emit a word.
    """

    def __init__(self, rows):
        self.rows = rows

    @classmethod
    @torch.no_grad()
    def fit(cls, bank, contrasts, *, bind_context=False):
        rows = {}
        for row, familiar, mistaken, sensory in contrasts:
            if type(row) is not int or not 0 <= row < len(bank):
                raise ValueError("Unknown CA3 row")
            known, other = _atoms(familiar), _atoms(mistaken)
            difference = known - other
            if not difference or not other - known:
                raise ValueError("Contrast needs a replaced cue")
            if sensory.shape != bank[row].shape:
                raise ValueError("Sensory direction has wrong width")
            if row not in rows:
                rows[row] = dict(pole=bank[row].detach().clone(), atoms=set(),
                                 drive=torch.zeros_like(bank[row]), observations=0)
            item = rows[row]
            if bind_context:
                shared = known & other
                item["context"] = sorted(shared.intersection(item.get("context", shared)))
            item["atoms"].update(difference)
            item["drive"].add_(_unit(sensory.to(bank)))
            item["observations"] += 1
        if not rows:
            raise ValueError("Empty calibration")
        for item in rows.values():
            item["drive"] = _unit(item["drive"])
            item["atoms"] = sorted(item["atoms"])
        return cls(rows)

    def state_dict(self):
        return dict(version=1, rows={
            row: dict(pole=v["pole"].clone(), atoms=list(v["atoms"]),
                      context=list(v.get("context", ())),
                      drive=v["drive"].clone(), observations=v["observations"])
            for row, v in self.rows.items()})

    @classmethod
    def restore(cls, bank, state):
        if state.get("version") != 1 or not state.get("rows"):
            raise ValueError("Missing CA3 contrast state")
        for row, item in state["rows"].items():
            if (type(row) is not int or not 0 <= row < len(bank)
                    or not torch.equal(item["pole"], bank[row])):
                raise ValueError("CA3 row changed since calibration")
            atoms = item["atoms"]
            context = item.get("context", [])
            drive = item["drive"]
            if (not atoms or any(type(a) is not int or not 2**64 <= a < 2**65 for a in atoms + context)
                    or context != sorted(set(context)) or set(atoms).intersection(context)
                    or atoms != sorted(set(atoms)) or type(item["observations"]) is not int
                    or item["observations"] < 1 or drive.shape != bank[row].shape
                    or drive.dtype != bank.dtype or not torch.allclose(drive, _unit(drive))):
                raise ValueError("Corrupt contrast trace")
        return cls(cls(state["rows"]).state_dict()["rows"])

    def _context(self, words):
        # A conjunction can evoke a trace even when sparse CA3 recall misses.
        # Abstain from context completion for ambiguous or partial frames.
        keys = {tuple(v["context"]) for v in self.rows.values()
                if v.get("context") and words.issuperset(v["context"])}
        if len(keys) != 1:
            return []
        key, = keys
        return [r for r, v in self.rows.items() if tuple(v.get("context", ())) == key]

    def extend(self, bank, additions):
        """Learn a new relation without overwriting established signatures."""
        state = self.state_dict()
        extra = additions.state_dict()["rows"]
        if state["rows"].keys() & extra.keys():
            raise ValueError("Repeated CA3 contrast owner: explicit revision required")
        state["rows"].update(extra)
        return type(self).restore(bank, state)

    def bind_new(self, row, prompt, pole):
        """Bind the remaining elements of a newly imprinted cue in a learned frame."""
        words = _atoms(prompt)
        family = self._context(words)
        if not family or row in self.rows:
            return
        parent = self.rows[family[0]]
        atoms = sorted(words.difference(parent["context"]))
        if not atoms:
            return
        self.rows[row] = dict(pole=pole.detach().clone(), atoms=atoms,
                              drive=_unit(torch.stack([self.rows[r]["drive"] for r in family]).mean(0)),
                              context=list(parent["context"]), observations=parent["observations"])

    def transmit(self, row, prompt, pole):
        item = self.rows.get(row)
        words = _atoms(prompt)
        if item is None:
            family = self._context(words)
            if family and not any(words.intersection(self.rows[r]["atoms"]) for r in family):
                cue = _unit(torch.stack([self.rows[r]["drive"] for r in family]).mean(0))
                return cue, dict(row=row, calibrated=True, context_rows=family,
                                 missing=1.0, shift=float((cue - pole).norm()))
        if item is None:
            return pole, dict(row=row, calibrated=False, missing=0.0, shift=0.0)
        if not torch.allclose(item["pole"], pole):
            raise ValueError("Selected pole differs from calibrated row")
        absent = sum(atom not in words for atom in item["atoms"])
        missing = absent / len(item["atoms"])
        query = pole if not absent else _unit(torch.lerp(pole, item["drive"], missing))
        return query, dict(row=row, calibrated=True, missing=missing,
                           discriminants=len(item["atoms"]), observations=item["observations"],
                           shift=float((query - pole).norm()))
