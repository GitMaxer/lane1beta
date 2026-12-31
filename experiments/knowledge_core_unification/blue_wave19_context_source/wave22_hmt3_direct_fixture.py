"""Exact tiny_core and small_moe bodies from test_v19_spiking_language.py.
Compatibility imports resolved directly to their canonical ziwago definitions.
No production behavior or test assertion changed.
"""
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.son_reflection import SONReflectiveColumn
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cognition.language.syntax import BA44AttractorSyntaxBridge
from ziwago.cognition.dialogue import ConversationalDialogueState
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cognition.language.predictive_readout import PredictiveCodingCorticalReadout
from ziwago.cognition.memory.role_filler import ThetaGammaRoleFillerBinder
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
ROOT=Path(__file__).resolve().parents[1]
def small_moe(n_in=8, selective=False):
    # This helper backs tests that inspect telemetry; runtime constructors keep
    # telemetry disabled unless explicitly requested.
    moe = SparselyGatedCorticalMoE(
        n_columns=2, neurons_per_column=32, n_in=n_in, seed=19,
        collect_telemetry=True)
    for col in moe.columns:
        col.pyr.cfg.stochastic = False
        col.pyr.cfg.c_m = 0.1
        if selective:
            # A controlled *real* cortical afferent experiment, not mocked spikes.
            col.dendrite.w_syn.zero_()
            col.dendrite.alpha.zero_()
            col.w_ff.w_slow.zero_()
            col.w_ff.w_fast.zero_()
            col.w_ff.mask.fill_(True)
            col.w_ff.enable_block_sparse = False
            for category in range(4):
                col.w_ff.w_slow[8 * category:8 * (category + 1), category] = 5.0
            col.w_rec.w_slow.zero_()
            col.w_fb.w_slow.zero_()
    return moe


def tiny_core():
    core = ZiwagoPureSynapticDialogueOrganismV14.__new__(ZiwagoPureSynapticDialogueOrganismV14)
    core.root, core.seed = ROOT, 19
    core.collect_telemetry = True
    core.moe_cortex = small_moe(64)
    core.spiking_language_loop = SpikingLanguageLoop(core.moe_cortex, seed=20)
    core.son_column = SONReflectiveColumn(n_son_neurons=32, n_observed_columns=2, d_vec=64, seed=19)
    core.chemistry = OrganismPhysiology(core.moe_cortex.n_columns)
    core.pc_readout = PredictiveCodingCorticalReadout(vocab_size=32, d_token=64, d_state=256, seed=19)
    core.dendritic_plateau_readout = DendriticPlateauMatrixReadout(d_vec=64, d_dend=64, max_pos=16, seed=19)
    core.dialogue_state = ConversationalDialogueState()
    core.role_filler_binder = ThetaGammaRoleFillerBinder()
    core.ba44_syntax_bridge = BA44AttractorSyntaxBridge()
    core.vsa_encoder = SimpleNamespace(hashed_sdr=SimpleNamespace(micro_weights=torch.ones(4)),
                                       base_active_bins=torch.ones(4, dtype=torch.uint8), w_proj=torch.eye(64))
    # TDR (13.11) включён по умолчанию и обращается к энкодеру за SDR и
    # корковой проекцией токена — заглушка должна уметь то же, что и живой
    # энкодер, иначе тест проверял бы не тот контур.
    def _encode_token_id(token_id: int) -> torch.Tensor:
        sdr = torch.zeros(4)
        sdr[int(token_id) % 4] = 1.0
        return sdr
    def _project_token_to_cortex(token_id: int) -> torch.Tensor:
        vec = torch.zeros(64)
        vec[int(token_id) % 64] = 1.0
        return vec
    core.vsa_encoder.encode_token_id = _encode_token_id
    core.vsa_encoder.project_token_to_cortex = _project_token_to_cortex
    words = ["What", " neurons", " integrate", " sensory", " signals", " basal", " dendrites", ".",
             " quux", " corge", " not", " inhibit", " apical", " predictions", " bottom-up", " top-down"]
    core._id_to_token_raw = dict(enumerate(words))
    core.eos_token_id = 31
    core._id_to_token_raw[core.eos_token_id] = "<|endoftext|>"
    gen = torch.Generator().manual_seed(19)
    core._vec64_cache = {i: F.normalize(torch.randn(64, generator=gen), dim=0) for i in range(32)}
    core._vec64_cache[262] = core._vec64_cache[0].clone()
    core.encode_text = lambda text: [next((i for i, word in enumerate(words)
                                         if word.strip().lower() == w.strip(".,?!").lower()), 8)
                                    for w in text.split()] or [0]
    core.w_stimulus_to_onset = torch.zeros(64, 32)
    core.onset_pair_synapses, core.onset_pair_ctx_vec = {}, {}
    core.synaptic_bigram_g, core.synaptic_trigram_g = {}, {}
    core.synaptic_trigram_ctx, core.synaptic_fourgram_g = {}, {}
    core.use_ngrams = False
    core.chemistry_actuation_enabled = True
    core.chemistry_path_policy_enabled = True
    core.evidence_log_scales = torch.zeros(4)
    core.last_token_evidence_trace = []
    core.total_pairs_trained, core.total_tokens_trained, core.cumulative_da_reward = 0, 0, 0.0
    core.language_memory_records = []
    core.external_grounding_verifier_fn = None
    core.learning_enabled, core._evaluation_depth = True, 0
    from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer
    core.dialogue_writes_enabled = True
    core.online_learning_enabled = True
    core.temporal_codec = ThetaGammaSpikingPhaseMultiplexer(n_gamma_slots=1, bins_per_gamma=81)
    core.temporal_mode = "normal"
    core.temporal_generator = torch.Generator().manual_seed(19)
    core.last_temporal_report = {}
    core.last_ca3_top1_resonance, core.last_multi_hop_used = 1.0, False
    core.tokenizer_sha256 = "a" * 64
    # ЕДИНЫЙ КОНТУР (13.11): фикстура собирает организм вручную (минуя
    # __init__), поэтому биологический драйвер нужно поднять явно — иначе
    # тесты проверяли бы кору «без мозга» (голый шаг без таламуса, TRN,
    # AST/GW и критичности), то есть не тот контур, что живёт в проекте.
    core.enable_integrated_organism()
    # Explicitly constructed fresh in-memory fixture bypasses __init__.
    # Establish the constructor's original chemistry reference before any
    # physical learning; this is not a persisted checkpoint migration.
    core._neuromod_reference = dict(core._raw_neuromod_gains())
    return core
