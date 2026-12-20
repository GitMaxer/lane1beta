"""Regression checks for confirmed findings in the language module review."""
from __future__ import annotations

import unittest
import warnings
from unittest.mock import patch

import torch

from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.syntax import BA44AttractorSyntaxBridge
from ziwago.cognition.language.tdr import TokenCandidateIndex


class _TinyEncoder:
    n_sdr = 16

    def encode_token_id(self, token_id: int) -> torch.Tensor:
        out = torch.zeros(self.n_sdr)
        out[int(token_id) % self.n_sdr] = 1.0
        return out

    def project_token_to_cortex(self, token_id: int) -> torch.Tensor:
        out = torch.zeros(4)
        out[int(token_id) % 4] = 1.0
        return out


class LanguageReviewFixTests(unittest.TestCase):
    def test_fallback_verb_stemming_handles_vowels_and_double_consonants(self):
        cases = {
            "seeing": "see",
            "agreeing": "agree",
            "doing": "do",
            "going": "go",
            "runs": "run",
            "says": "say",
            "stopped": "stop",
            "planned": "plan",
            "dropped": "drop",
            "agreed": "agree",
        }
        with patch.object(BA44AttractorSyntaxBridge, "SNN_UD_VERB_FORM_LEMMAS", {}):
            for surface, expected in cases.items():
                with self.subTest(surface=surface):
                    self.assertEqual(BA44AttractorSyntaxBridge._snn_word_info(surface),
                                     ("verb", expected))

    def test_missing_clause_marker_encodings_emit_one_actionable_warning(self):
        bridge = BA44AttractorSyntaxBridge(d_vec=64, seed=1)
        connector_ids = {" while": [1], " before": [2], " after": [3],
                         " because": [4], " and": [5]}

        def encode(surface):
            return connector_ids.get(surface, [])

        def get_vec(token_id):
            vec = torch.zeros(64)
            vec[int(token_id)] = 1.0
            return vec

        with self.assertWarnsRegex(RuntimeWarning, "BA44 clause markers"):
            bridge.initialize_synaptic_connectors(encode, str, get_vec, {})

    def test_spiking_syntax_scores_must_align_with_shortlist(self):
        bridge = BA44AttractorSyntaxBridge(d_vec=64, seed=2)
        with self.assertRaisesRegex(ValueError, "aligned one-to-one"):
            bridge.modulate_snn_candidates(
                torch.ones(64), [1], [2, 3], torch.zeros(2), str,
                lambda _token_id: torch.ones(64),
                spiking_logits=torch.zeros(3), frame_state={},
                active_context=torch.ones(64),
            )

    def test_tdr_zero_budget_does_not_report_an_unselected_forced_target(self):
        index = TokenCandidateIndex(_TinyEncoder())
        tokens = [0, 1, 2, 3]
        proposal = index.propose(
            torch.ones(4), [], tokens, budget=0, pool_a=0, pool_b=0,
            target_token=2,
        )
        self.assertEqual(proposal.cols, [])
        self.assertEqual(proposal.report["selected_candidates"], 0)
        self.assertEqual(proposal.report["forced_target"], 0)

    def test_tdr_forced_target_survives_a_nonzero_budget(self):
        index = TokenCandidateIndex(_TinyEncoder())
        proposal = index.propose(
            torch.ones(4), [], [0, 1, 2, 3], budget=1,
            pool_a=0, pool_b=1, target_token=2,
        )
        self.assertEqual(proposal.tokens, [2])
        self.assertEqual(proposal.report["forced_target"], 1)

    def test_tdr_reports_reserved_tokens_dropped_by_a_tight_budget(self):
        index = TokenCandidateIndex(_TinyEncoder())
        proposal = index.propose(
            torch.ones(4), [], [0, 1, 2, 3], budget=1,
            pool_a=0, pool_b=0, reserved_tokens=[3, 2],
        )
        self.assertEqual(proposal.tokens, [3])
        self.assertEqual(proposal.report["reserved_requested"], [3, 2])
        self.assertEqual(proposal.report["reserved_selected"], [3])
        self.assertEqual(proposal.report["reserved_dropped"], [2])

    def test_tdr_rejects_encoder_dimension_change_without_partial_vocab_mutation(self):
        encoder = _TinyEncoder()
        index = TokenCandidateIndex(encoder)
        index.ensure_vocab([0])

        def changed_projection(_token_id):
            return torch.ones(5)

        encoder.project_token_to_cortex = changed_projection
        with self.assertRaisesRegex(ValueError, "projection dimension changed"):
            index.ensure_vocab([0, 1])
        self.assertEqual(index.token_ids, [0])
        self.assertEqual(index.token_to_col, {0: 0})
        self.assertEqual(len(index._sdr_bits), 1)

    def test_readout_shield_facade_always_tracks_regulator_instance(self):
        readout = DendriticPlateauMatrixReadout(d_vec=8, d_dend=16, max_pos=4, seed=3)
        replacement = object()
        readout._regulators.shield = replacement
        self.assertIs(readout.shield, replacement)

        replacement2 = object()
        readout.shield = replacement2
        self.assertIs(readout._regulators.shield, replacement2)
        self.assertIs(readout.shield, replacement2)


if __name__ == "__main__":
    unittest.main()
