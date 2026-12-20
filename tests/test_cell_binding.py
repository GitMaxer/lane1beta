from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from ziwago.cognition.language.cell_binding import bind_contacts
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop


def _frame(tick=1):
    # Physical cortical IDs 7, 83 and 94 deliberately differ from Mesh IDs 30, 31.
    spikes = torch.zeros(2, 1, 128)
    spikes[0, 0, [7, 83]] = 1
    spikes[1, 0, 94] = 1
    mass = torch.zeros(2, 128)
    mass[0, 7] = 2
    mass[0, 83] = 1
    mass[1, 94] = 3
    ff = torch.zeros(2, 1, 64)
    ff[0, 0, 2] = 1
    ff[1, 0, 3] = 1
    a = torch.zeros(2, 64)
    a[0, 0], a[0, 1] = 1, -2
    a[1, 0], a[1, 1] = -1, 2
    b = torch.zeros(1, 64)
    b[0, 4], b[0, 5] = 1, -1
    activity = torch.zeros(1, 128)
    activity[0, 30:32] = 3
    source = torch.full((1, 128), -1, dtype=torch.long)
    source[0, 30:32] = torch.tensor([0, 1])
    return SimpleNamespace(
        tick_id=tick, spikes_by_zone=spikes, cell_source_mass=mass,
        cell_contacts={0: (torch.tensor([7, 83]), a), 1: (torch.tensor([94]), b)},
        zone_afferents=ff, mesh_activity=activity, mesh_final_source=source,
    )


def _loop(code):
    cortex = SimpleNamespace(n_columns=2, neurons_per_column=128, n_in=64)
    loop = CoincidenceLanguageLoop(cortex, seed=19)
    loop.select_onset_code(code)
    return loop


def _out(*frames, onset=True):
    return SimpleNamespace(zone_event_frames=frames, language_onset=onset)


def test_on_off_split_before_sum_and_unrouted_cells_do_not_contribute():
    frame = _frame()
    # A spiking cell with no final winning Mesh mass must have no contribution.
    frame.spikes_by_zone[0, 0, 101] = 1
    indices, values = frame.cell_contacts[0]
    extra = torch.full((1, 64), 1000.)
    frame.cell_contacts[0] = (torch.cat((indices, torch.tensor([101]))),
                              torch.cat((values, extra)))
    expected = torch.zeros(128)
    expected[0], expected[1] = 2, 2
    expected[64], expected[65] = 1, 4
    expected[4], expected[64 + 5] = 3, 3
    torch.testing.assert_close(bind_contacts((frame,)), F.normalize(expected, dim=0))


def test_rotate_and_zone_controls_preserve_routed_row_norms():
    frame = _frame()
    native = bind_contacts((frame,))
    rotated = bind_contacts((frame,), control="rotate")
    zone = bind_contacts((frame,), control="zone")
    expected = torch.zeros(128)
    expected[0], expected[1] = 1, 4
    expected[64], expected[65] = 2, 2
    expected[4], expected[69] = 3, 3
    torch.testing.assert_close(rotated, F.normalize(expected, dim=0))
    expected.zero_()
    expected[2] = 3 * (5 ** 0.5)
    expected[3] = 3 * (2 ** 0.5)
    torch.testing.assert_close(zone, F.normalize(expected, dim=0))
    assert not torch.allclose(native, rotated)
    assert not torch.allclose(native, zone)


def test_invalid_zone_cell_and_frame_order_rejected():
    frame = _frame()
    frame.cell_contacts[0] = (torch.tensor([8]), torch.zeros(1, 64))
    with pytest.raises(ValueError):
        bind_contacts((frame,))
    frame = _frame()
    frame.cell_contacts[2] = (torch.tensor([7]), torch.zeros(1, 64))
    with pytest.raises(ValueError):
        bind_contacts((frame,))
    with pytest.raises(ValueError):
        bind_contacts((_frame(2), _frame(1)))
    with pytest.raises(ValueError):
        bind_contacts((_frame(1), _frame(1)))
    with pytest.raises(ValueError):
        bind_contacts((_frame(),), control="unknown")


def test_sll_rejects_winner_without_spike_in_same_zone_and_tick():
    first, second = _frame(1), _frame(2)
    first.spikes_by_zone[1].zero_()
    with pytest.raises(ValueError, match="same-tick"):
        _loop("cell-contacts").predict(_out(first, second), [101, 102])


def test_cell_contacts_changes_only_onset_population_block():
    frame = _frame()
    native, contacts = _loop("native"), _loop("cell-contacts")
    native.predict(_out(frame), [101, 102])
    contacts.predict(_out(frame), [101, 102])
    torch.testing.assert_close(contacts.last_features[:384], native.last_features[:384])
    torch.testing.assert_close(contacts.last_features[512:], native.last_features[512:])
    torch.testing.assert_close(contacts.last_features[384:512], bind_contacts((frame,)))
    assert not torch.allclose(contacts.last_features[384:512], native.last_features[384:512])

    native.predict(_out(_frame(2), onset=False), [101, 102])
    contacts.predict(_out(_frame(2), onset=False), [101, 102])
    torch.testing.assert_close(contacts.last_features, native.last_features)


def test_cell_code_requires_provenance_only_when_used():
    frame = _frame()
    frame.cell_source_mass = None
    loop = _loop("cell-contacts")
    with pytest.raises(ValueError, match="provenance"):
        loop.predict(_out(frame), [101, 102])
    loop.predict(_out(frame, onset=False), [101, 102])


def test_native_profile_cannot_load_contact_weights():
    old, new = _loop("native"), _loop("cell-contacts")
    assert new.moe_cortex.capture_cell_contacts
    assert not old.moe_cortex.capture_cell_contacts
    new.ensure_tokens([101,102])
    with pytest.raises(ValueError):
        old.validate_state_dict(new.export_state_dict())
    with pytest.raises(ValueError):
        new.select_onset_code("native")


def test_carrier_uses_zone_direction_with_selected_sender_strengths():
    carrier = _loop("cell-carrier")
    frame = _frame()
    carrier.predict(_out(frame), [101,102])
    torch.testing.assert_close(carrier.last_features[384:512], bind_contacts((frame,),control="zone"))
    assert carrier.architecture_id != _loop("cell-contacts").architecture_id
    with pytest.raises(ValueError):
        _loop("cell-contacts").validate_state_dict(carrier.export_state_dict())


def test_mass_requires_actual_source_and_complete_zone_reports():
    frame = _frame()
    del frame.cell_contacts[1]
    with pytest.raises(ValueError,match="provenance"):
        bind_contacts((frame,))
    frame = _frame()
    frame.cell_source_mass[1, 0] = 1
    with pytest.raises(ValueError,match="provenance"):
        bind_contacts((frame,))


def test_no_direct_input_never_reuses_previous_contact():
    loop = _loop("cell-contacts")
    loop.predict(_out(_frame()), [101,102])
    assert loop.last_features[384:512].any()
    empty = _frame(2)
    empty.cell_contacts = {z:(ids[:0],v[:0]) for z,(ids,v) in empty.cell_contacts.items()}
    loop.predict(_out(empty), [101,102])
    assert not loop.last_features[384:512].any()
    assert loop.last_features[:384].any()
