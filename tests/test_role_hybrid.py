"""Contracts for transporting events with token and variable-span maps."""
from __future__ import annotations

from ziwago.cognition.language.role_alignment import (
    fit_alignment,
    fit_span_alignment,
    transport_event,
)


TOKEN_PAIRS = [
    ([11, 90, 21, 7], [21, 91, 11, 7]),
    ([12, 90, 22, 7], [22, 91, 12, 7]),
    ([13, 90, 23, 7], [23, 91, 13, 7]),
]

SPAN_PAIRS = [
    ([5, 11, 12, 6, 21, 7, 31, 32, 99],
     [5, 21, 7, 31, 32, 8, 11, 12, 99]),
    ([5, 13, 6, 22, 23, 7, 33, 99],
     [5, 22, 23, 7, 33, 8, 13, 99]),
    ([5, 14, 15, 16, 6, 24, 7, 34, 35, 99],
     [5, 24, 7, 34, 35, 8, 14, 15, 16, 99]),
]


def test_legacy_and_span_maps_transport_independent_signals_and_keep_question_tail():
    alignment = fit_alignment(TOKEN_PAIRS)
    span_map = fit_span_alignment(SPAN_PAIRS)
    tail = [301, 302, 303]

    legacy_signal = [42, 91, 31, 7, *tail]
    span_signal = [5, 81, 7, 91, 92, 8, 71, 99, *tail]

    assert transport_event(legacy_signal, [span_map], alignment=alignment) == [31, 90, 42, 7, *tail]
    assert transport_event(span_signal, [span_map], alignment=alignment) == [
        5, 71, 6, 81, 7, 91, 92, 99, *tail
    ]


def test_conflicting_legacy_and_span_outputs_and_unknown_input_pass_through():
    alignment = fit_alignment(TOKEN_PAIRS)
    span_map = fit_span_alignment([
        ([11, 92, 21, 7], [21, 91, 11, 7]),
        ([12, 92, 22, 7], [22, 91, 12, 7]),
    ])
    # Both maps recognize this event, but propose different transported forms.
    conflict = [45, 91, 31, 7, 301]
    unknown = [45, 94, 31, 7, 301]
    assert transport_event(conflict, [span_map]) == [31, 92, 45, 7, 301]
    assert transport_event(conflict, [], alignment=alignment) == [31, 90, 45, 7, 301]

    assert transport_event(conflict, [span_map], alignment=alignment) == conflict
    assert transport_event(unknown, [span_map], alignment=alignment) == unknown


def test_live_phase_accepts_alignment_and_spans_without_widths():
    import torch
    from ziwago.cognition.language.query_preparation import (
        fit_phase_map,
        prepare_ordered_residual_input,
        validate_phase_map,
    )

    class Core:
        def encode_text(self, row):
            return row

        def get_vec64(self, token):
            return torch.eye(64)[token % 64]

    core = Core()
    phase = fit_phase_map(core, [row + [i + 40] for i, (row, _) in enumerate(TOKEN_PAIRS)])
    hybrid = validate_phase_map({
        **phase,
        "alignment": fit_alignment(TOKEN_PAIRS),
        "span_maps": [fit_span_alignment(SPAN_PAIRS)],
    })
    assert "span_widths" not in hybrid

    raw = [42, 91, 31, 7, 40]
    native = torch.arange(64, dtype=torch.float32)
    _, report = prepare_ordered_residual_input(core, raw, native, phase=hybrid)
    assert report["prompt_ids"] == raw
    assert report["sensory_ids"] == [31, 90, 42, 7, 40]
