"""Contracts for per-cell contacts from a single physical tick."""

import unittest

import torch

from ziwago.core.synapse import SPARSE_INPUT_THRESHOLD
from ziwago.cortex.cell_contacts import spike_contacts
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse


class SpikeContactsTests(unittest.TestCase):
    def test_drive_buffer_is_not_kept_in_the_event(self):
        syn=GenesisSynapse(n_pre=8,n_post=4,cfg=USSynapseCfg(density=1.0,sign="exc"),seed=17)
        syn.mask.fill_(True)
        syn.w_slow.fill_(0.25)
        syn.w_fast.zero_()
        syn.u_syn.fill_(1)
        syn.stp_gain = 1.0
        x=torch.ones(1,8)
        y,gate=syn.drive(x,return_transmission_gate=True)
        ids,contacts=spike_contacts(x,torch.ones_like(y),syn.borrow_drive_weight(),y,gate)
        self.assertEqual(len(ids),4)
        syn.u_syn.zero_()
        syn.drive(x)
        self.assertFalse(syn.borrow_drive_weight().any())
        torch.testing.assert_close(contacts,torch.full((4,8),0.25))

    def test_signed_contacts_and_original_cell_indices(self):
        x = torch.tensor([[2.0, -1.0, 0.5]])
        weight = torch.tensor([[1.0, -2.0, -2.0], [3.0, 1.0, 2.0],
                               [-1.0, 1.0, 1.0], [0.0, 2.0, 1.0]])
        spikes = torch.tensor([[1.0, 0.0, 1.0, 1.0]])
        drive = torch.tensor([[3.0, 6.0, -2.5, -1.5]])
        indices, contacts = spike_contacts(x, spikes, weight, drive)
        self.assertEqual(indices.dtype, torch.long)
        torch.testing.assert_close(indices, torch.tensor([0]))
        torch.testing.assert_close(contacts, torch.tensor([[2.0, 2.0, -1.0]]))

    def test_gate_and_sparse_input_threshold(self):
        x = torch.tensor([[2.0, -1.0, 3.0, SPARSE_INPUT_THRESHOLD, 0.0]])
        weight = torch.tensor([[1.0, 2.0, 4.0, 100.0, 1.0],
                               [2.0, 1.0, 1.0, 1.0, 1.0]])
        spikes = torch.ones(1, 2)
        pre = torch.tensor([[True, True, False, True, True]])
        post = torch.tensor([[True, False]])
        drive = torch.tensor([[0.0, 0.0]])
        indices, contacts = spike_contacts(x, spikes, weight, drive, (pre, post))
        self.assertEqual(tuple(indices.shape), (0,))
        self.assertEqual(tuple(contacts.shape), (0, 5))

        weight[0, 0] = 3.0
        drive[0, 0] = 4.0
        indices, contacts = spike_contacts(x, spikes, weight, drive, (pre, post))
        torch.testing.assert_close(indices, torch.tensor([0]))
        torch.testing.assert_close(contacts, torch.tensor([[6.0, -2.0, 0.0, 0.0, 0.0]]))

    def test_empty_when_no_firing_positive_drive(self):
        x = torch.tensor([[1.0, 2.0]])
        weight = torch.tensor([[1.0, 1.0], [-1.0, 0.0]])
        indices, contacts = spike_contacts(
            x, torch.tensor([[0.0, 1.0]]), weight, torch.tensor([[3.0, -1.0]]))
        self.assertEqual(indices.dtype, torch.long)
        self.assertEqual(tuple(indices.shape), (0,))
        self.assertEqual(tuple(contacts.shape), (0, 2))
        self.assertEqual(contacts.dtype, x.dtype)

    def test_positive_firing_drive_must_match_contacts(self):
        with self.assertRaises(ValueError):
            spike_contacts(torch.tensor([[1.0, 2.0]]), torch.ones(1, 1),
                           torch.tensor([[1.0, 1.0]]), torch.tensor([[4.0]]))

    def test_single_batch_required(self):
        with self.assertRaises(ValueError):
            spike_contacts(torch.ones(2, 3), torch.ones(2, 2), torch.ones(2, 3),
                           torch.full((2, 2), 3.0))


if __name__ == "__main__":
    unittest.main()
