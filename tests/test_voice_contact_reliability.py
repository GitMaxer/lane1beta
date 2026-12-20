"""Contracts for event-wise voice contact reliability."""

import unittest

import torch

from tools.voice_contact_reliability import estimate, event_contrasts, project


class VoiceContactReliabilityTests(unittest.TestCase):
    def test_zero_event_and_limits(self):
        x=torch.tensor([1.,0.])
        y=x.flip(0)
        torch.testing.assert_close(project(x,y,x*0),y)
        torch.testing.assert_close(project(x,y,torch.ones_like(x)),x)
        self.assertFalse(project(x*0,y*0,x).any())
        with self.assertRaises(ValueError):
            project(x,y,x*2)

    def test_only_complete_events_in_deterministic_question_order(self):
        x=torch.tensor([1.,0.])
        a=dict(cell=x,zone=x*0)
        b=dict(cell=x.flip(0),zone=x*0)
        missing=dict(cell=x*0,zone=x*0)
        rows=[("B. Second",b,a),("A. First",a,b),("B. First",a,b),("A. Second",b,a),
              ("C. First",missing,a),("C. Second",b,b)]
        left,right=event_contrasts(rows)
        torch.testing.assert_close(left,torch.tensor([[1.,-1.],[1.,-1.]]))
        torch.testing.assert_close(right,-left)
        with self.assertRaises(ValueError):
            event_contrasts(rows[:-1])

    def test_manual_centered_examples(self):
        cold = torch.tensor([[1., 1., 8., 2.], [2., 2., 8., 0.], [3., 3., 8., -2.]])
        warm = torch.tensor([[4., 8., 1., 0.], [5., 10., 1., 2.], [6., 12., 1., 4.]])
        # Equal centered columns, doubled amplitude, constant, opposite sign.
        expected = torch.tensor([1., 0.8, 0., 0.], dtype=torch.float64)
        result = estimate(cold, warm)
        self.assertEqual(result.dtype, torch.float64)
        torch.testing.assert_close(result, expected)

    def test_symmetric_and_joint_event_permutation(self):
        cold = torch.tensor([[2., 1.], [0., 3.], [4., -1.], [1., 2.]])
        warm = torch.tensor([[1., 2.], [1., 4.], [5., 0.], [2., 1.]])
        result = estimate(cold, warm)
        torch.testing.assert_close(estimate(warm, cold), result)
        order = torch.tensor([2, 0, 3, 1])
        torch.testing.assert_close(estimate(cold[order], warm[order]), result)

    def test_negative_correlation_and_constant_columns(self):
        cold = torch.tensor([[1., 5., 1.], [2., 5., 2.], [3., 5., 3.]])
        warm = torch.tensor([[3., 7., 9.], [2., 7., 9.], [1., 7., 9.]])
        torch.testing.assert_close(estimate(cold, warm), torch.zeros(3, dtype=torch.float64))

    def test_invalid_inputs(self):
        good = torch.ones(3, 2)
        invalid_pairs = [
            (good, torch.ones(2, 2)),
            (torch.ones(1, 2), torch.ones(1, 2)),
            (torch.ones(0, 2), torch.ones(0, 2)),
            (torch.ones(3), torch.ones(3)),
            (torch.tensor([[float('nan'), 0.], [1., 1.]]), torch.ones(2, 2)),
            (torch.ones(2, 2), torch.tensor([[0., 1.], [float('nan'), 2.]])),
            (torch.ones(3, 2, dtype=torch.long), good),
            (good, torch.ones(3, 2, dtype=torch.long)),
        ]
        for cold, warm in invalid_pairs:
            with self.subTest(cold=cold, warm=warm):
                with self.assertRaises(ValueError):
                    estimate(cold, warm)


if __name__ == '__main__':
    unittest.main()
