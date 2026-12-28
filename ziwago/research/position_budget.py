"""Target-free V.15 allocation of actual training-prefix acquisitions.

This policy is fixed for the 88-prompt synthetic fixture. Costs are a
pre-registered hypothesis from V.14 and are checked against actual clocks
for every capture; a mismatch aborts instead of silently exceeding budget.
"""
from __future__ import annotations
import random
from .active_coverage import _blocks, capture_with_cost
from .reuse_prefill import capture_reused_sequence
from .native_continual import feature_coordinates
from ziwago.organism.trainer_handoff import data_sha256

# (observed input cases, full three-position cases, legacy path)
PLANS = {'legacy44': (44,44,True), 'reuse56': (56,56,False),
         'balanced74': (74,41,False), 'broad86': (86,31,False),
         'full88': (88,88,False)}


def allocate(options, *, arm, seed, stage):
    if arm not in PLANS or type(seed) is not int or type(stage) is not int or stage < 1:
        raise ValueError('invalid position allocation config')
    options = tuple(options); groups = _blocks(options)
    blocks = sorted({o.block for o in options}); modes = sorted({o.mode for o in options})
    ops = sorted({o.operation for o in options})
    if len(options) != 88 or len(blocks) != 11 or len(modes) != 2 or len(ops) != 2 or len(groups) != 22:
        raise ValueError('expected complete 11-block input panel')
    rng = random.Random(seed*1009+stage); rng.shuffle(blocks)
    # First 44: each operation/mode for every family with complementary
    # orientations. Then remaining 44; spread by rotated directed cells.
    ranked = []
    for phase in (0,1):
        for offset in range(4):
            for i, block in enumerate(blocks):
                cell = (offset+i+stage)%4
                mode, op = modes[cell//2], ops[cell%2]
                ori = (block+cell+stage+phase)%2
                ranked.append(groups[block, mode][op, ori].case_id)
    if len(set(ranked)) != 88:
        raise RuntimeError('invalid nested input ranking')
    n, full, legacy = PLANS[arm]
    chosen = {k: 3 if i < full else 1 for i,k in enumerate(ranked[:n])}
    # Keep one physical capture per prompt in the same original inventory
    # ordering across arms. No future target, logits or reserve input used.
    plans = tuple((o.case_id, chosen[o.case_id]) for o in options if o.case_id in chosen)
    cost = sum(14 if legacy else 5+3*(p-1) for _, p in plans)
    if cost != (968 if arm == 'full88' else 616):
        raise RuntimeError('unequal pre-registered physical budget')
    return plans, dict(arm=arm, cases=n, full_cases=full, prefix_only_cases=n-full,
                       plan_sha256=data_sha256(plans), planned_ticks=cost, selector_physical_ticks=0)


def acquire(core, case, positions, *, legacy=False, query_preparation_mode='scope_gate'):
    if len(case.target_ids) != 3 or type(positions) is not int or positions not in (1,3) or type(legacy) is not bool:
        raise ValueError('invalid fixture prefix plan')
    if legacy:
        if positions != 3:
            raise ValueError('legacy full sequence required')
        capture, cost = capture_with_cost(core, case, query_preparation_mode=query_preparation_mode)
        receipt = dict(cost=cost, planned_positions=3, omitted_positions=[], capture_sha256=data_sha256(vars(capture)))
        expected = 14
    else:
        capture, receipt = capture_reused_sequence(core, case, query_preparation_mode=query_preparation_mode, max_positions=positions)
        expected = 5+3*(positions-1)
    if (receipt['cost']['physical_acquisition_ticks'] != expected
            or capture.physical_ticks != 3*positions or capture.observed_positions != positions
            or capture.case_id != case.case_id or capture.family_id != case.family_id or capture.split != case.split
            or capture.vocabulary != tuple(core.spiking_language_loop.token_ids)
            or capture.coordinates_sha256 != feature_coordinates(core.spiking_language_loop)
            or receipt['capture_sha256'] != data_sha256(vars(capture))
            or receipt['omitted_positions'] != list(range(positions, 3))):
        raise RuntimeError('actual native acquisition violated fixed position budget or binding')
    if legacy:
        if not capture.eventless_positions and tuple(capture.targets.tolist()) != case.target_ids:
            raise RuntimeError('legacy label mismatch')
    else:
        rows = receipt['positions']
        if (len(rows) != positions or [r['position'] for r in rows] != list(range(positions))
                or any(r['prefix'] != list(case.target_ids[:i]) for i,r in enumerate(rows))
                or tuple(capture.targets.tolist()) != tuple(case.target_ids[i] for i,r in enumerate(rows) if r['eventful'])):
            raise RuntimeError('native observed position/label mismatch')
    return capture, receipt
