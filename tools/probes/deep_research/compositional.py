"""Balanced order-sensitive symbol challenge; evaluation only, no answer routing."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import random

from .native_continual import SequenceCase, assert_disjoint_sequence_families

N_ATOMS = 11
EOS = 31
OPS = ('copy', 'swap')
TRAIN_SPLITS = ('old_train', 'new_train', 'continued_train')
HOLDOUT_SPLITS = ('old_holdout', 'new_holdout', 'continued_holdout')
WORDS = tuple([f'cue{i}' for i in range(N_ATOMS)] +
              [f'out{i}' for i in range(N_ATOMS)] +
              list(OPS) + [f'tag{i}' for i in range(7)] + ['<|endoftext|>'])


@dataclass(frozen=True)
class CompositionCase:
    sequence: SequenceCase
    pair: tuple[int, int]
    order: int
    operation: str
    wrapper: int


def inventory(seed: int):
    """Five disjoint unordered-pair offsets, two orders and two operations.

    Training and known-pair retention differ only in wrapper; development
    and reserve use the training wrapper and entirely new unordered pairs.
    The fixed arbitrary cue-to-output permutation is teaching data only.
    """
    if type(seed) is not int:
        raise ValueError('integer seed required')
    outputs = list(range(N_ATOMS, 2*N_ATOMS))
    random.Random(seed).shuffle(outputs)
    groups = {}
    for offset in range(1, 6):
        plans = ((f'train{offset}', TRAIN_SPLITS[offset-1], 0),
                 (f'known{offset}', HOLDOUT_SPLITS[offset-1], 1)) if offset <= 3 else (
                    ('development' if offset == 4 else 'reserve', 'continued_holdout', 0),)
        for group, split, wrapper in plans:
            cases = []
            for i in range(N_ATOMS):
                j = (i+offset) % N_ATOMS
                pair = tuple(sorted((i, j)))
                family = f'{seed}:{group}:{pair[0]}:{pair[1]}'
                for order, (a,b) in enumerate((pair, pair[::-1])):
                    for op in OPS:
                        target = (outputs[a], outputs[b]) if op == 'copy' else (outputs[b], outputs[a])
                        seq = SequenceCase(f'{family}:{order}:{op}', family,
                                           f'{op} cue{a} cue{b} tag{wrapper}', split, target+(EOS,))
                        cases.append(CompositionCase(seq, pair, order, op, wrapper))
            groups[group] = tuple(cases)
    assert_disjoint_sequence_families(*(tuple(c.sequence for c in group) for group in groups.values()))
    pairsets = [{c.pair for c in groups[g]} for g in ('train1','train2','train3','development','reserve')]
    if len(set.union(*pairsets)) != sum(map(len,pairsets)) or len(set.union(*pairsets)) != 55:
        raise RuntimeError('unordered pair leakage')
    return groups


def score_contrasts(cases, report):
    """Strict completed pair/quadruple and identical-output collapse counts.

    For each operation two order-reversed prompts have identical bags and
    opposite, distinct gold sequences. An order-insensitive deterministic
    producer can never complete both. The operation contrast independently
    requires both COPY and SWAP to be correct for the same ordered pair.
    """
    cases = tuple(cases)
    if not cases or any(type(c) is not CompositionCase for c in cases):
        raise ValueError('explicit nonempty composition inventory required')
    rows = {r['case_id']: r for r in report['rows']}
    if len(rows) != len(report['rows']) or set(rows) != {c.sequence.case_id for c in cases}:
        raise ValueError('mismatched composition receipts')
    groups = {}
    bag_exact=0;order_errors=0
    for c in cases:
        row = rows[c.sequence.case_id]
        if (tuple(row['expected_ids']) != c.sequence.target_ids
                or row['family_id'] != c.sequence.family_id):
            raise ValueError('mismatched composition target identity')
        observed=tuple(row['decision_ids'])
        finished=(row['finish_reason']=='learned_eos' and not row['eventless_decisions'])
        if row['completed_exact'] is not (finished and observed==c.sequence.target_ids):
            raise ValueError('inconsistent exact native receipt')
        same_bag=(finished and len(observed)==3 and observed[-1]==EOS and
                  Counter(observed[:2])==Counter(c.sequence.target_ids[:2]))
        bag_exact+=int(same_bag)
        order_errors+=int(same_bag and observed!=c.sequence.target_ids)
        key = (c.order, c.operation)
        group = groups.setdefault(c.pair, {})
        if key in group:
            raise ValueError('duplicate minimal contrast')
        group[key] = (c, row)
    order_exact = op_exact = quad = order_collapsed = op_collapsed = 0
    for group in groups.values():
        if set(group) != {(o,op) for o in (0,1) for op in OPS}:
            raise ValueError('incomplete contrast family')
        for op in OPS:
            (a,ra),(b,rb)=group[0,op],group[1,op]
            if (Counter(a.sequence.prompt.split()) != Counter(b.sequence.prompt.split())
                    or a.sequence.target_ids[:2] != b.sequence.target_ids[:2][::-1]
                    or a.sequence.target_ids[0] == a.sequence.target_ids[1]):
                raise ValueError('invalid same-bag reversal contrast')
            order_exact += int(ra['completed_exact'] and rb['completed_exact'])
            order_collapsed += int(tuple(ra['decision_ids']) == tuple(rb['decision_ids']))
        for order in (0,1):
            (a,ra),(b,rb)=group[order,'copy'],group[order,'swap']
            if a.sequence.target_ids[:2] != b.sequence.target_ids[:2][::-1]:
                raise ValueError('invalid operation contrast')
            op_exact += int(ra['completed_exact'] and rb['completed_exact'])
            op_collapsed += int(tuple(ra['decision_ids']) == tuple(rb['decision_ids']))
        quad += int(all(r['completed_exact'] for _,r in group.values()))
    return dict(order_pairs=2*len(groups),order_pair_exact=order_exact,
                order_pair_collapsed=order_collapsed,operation_pairs=2*len(groups),
                operation_pair_exact=op_exact,operation_pair_collapsed=op_collapsed,
                quadruples=len(groups),quadruple_exact=quad,bag_exact=bag_exact,
                wrong_order_given_correct_bag=order_errors,release_permitted=False)
