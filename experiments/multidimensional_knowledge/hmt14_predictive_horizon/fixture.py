"""Small actual Lane1 owner construction; independent seeds, shared VSA chart.

Mirrors the actual fresh test_v19 fixture wiring. No mock, archive, checkpoint
or runtime import substitution. The Cortex/SLL/SON/readout owners receive
their own explicit seed; VSA dictionary/coordinates intentionally shared.
"""
from pathlib import Path
import torch
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cortex.son_reflection import SONReflectiveColumn
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer
from ziwago.core.sdr import CompositionalVSABPEEncoder
from train_ziwago_v14_pure_synaptic_dialogue import (
    BA44AttractorSyntaxBridge, ConversationalDialogueState,
    DendriticPlateauMatrixReadout, PredictiveCodingCorticalReadout,
    ThetaGammaRoleFillerBinder,ZiwagoPureSynapticDialogueOrganismV14)
from ziwago.organism import harmonic_native_probe as n
from . import core as c

ROOT=Path(__file__).resolve().parents[3]


def owner(seed,root):
    torch.manual_seed(seed)
    q=ZiwagoPureSynapticDialogueOrganismV14.__new__(ZiwagoPureSynapticDialogueOrganismV14)
    q.root,q.seed=ROOT,seed;q.collect_telemetry=True
    q.moe_cortex=SparselyGatedCorticalMoE(n_columns=2,neurons_per_column=32,n_in=64,seed=seed,collect_telemetry=True)
    for col in q.moe_cortex.columns:col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1
    q.spiking_language_loop=SpikingLanguageLoop(q.moe_cortex,seed=seed+1)
    q.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=2,d_vec=64,seed=seed)
    q.chemistry=OrganismPhysiology(q.moe_cortex.n_columns)
    q.pc_readout=PredictiveCodingCorticalReadout(vocab_size=32,d_token=64,d_state=256,seed=seed)
    q.dendritic_plateau_readout=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=16,seed=seed)
    q.dialogue_state=ConversationalDialogueState();q.role_filler_binder=ThetaGammaRoleFillerBinder();q.ba44_syntax_bridge=BA44AttractorSyntaxBridge()
    q.vsa_encoder=CompositionalVSABPEEncoder(str(root/"vocab.json"),str(root/"merges.txt"),n_base=9,seed=42)
    q._id_to_token_raw={i:chr(97+i) for i in range(9)};q.eos_token_id=8;q._vec64_cache={}
    q.encode_text=lambda text:[ord(v)-97 for v in text.lower() if "a"<=v<="h"]
    q.w_stimulus_to_onset=torch.zeros(64,32);q.onset_pair_synapses,q.onset_pair_ctx_vec={},{}
    q.synaptic_bigram_g,q.synaptic_trigram_g={},{};q.synaptic_trigram_ctx,q.synaptic_fourgram_g={},{}
    q.use_ngrams=False;q.chemistry_actuation_enabled=True;q.chemistry_path_policy_enabled=True
    q.evidence_log_scales=torch.zeros(4);q.last_token_evidence_trace=[]
    q.total_pairs_trained,q.total_tokens_trained,q.cumulative_da_reward=0,0,0.;q.language_memory_records=[]
    q.external_grounding_verifier_fn=None;q.learning_enabled,q._evaluation_depth=True,0
    q.dialogue_writes_enabled=q.online_learning_enabled=True
    q.temporal_codec=ThetaGammaSpikingPhaseMultiplexer(n_gamma_slots=1,bins_per_gamma=81)
    q.temporal_mode="normal";q.temporal_generator=torch.Generator().manual_seed(seed)
    q.last_temporal_report={};q.last_ca3_top1_resonance,q.last_multi_hop_used=1.,False
    q.tokenizer_sha256="a"*64;q.enable_integrated_organism();q._neuromod_reference=dict(q._raw_neuromod_gains())
    q.spiking_language_loop.ensure_tokens(list(range(9)));q.life.cfg.ticks_per_token=1
    return q


def weight_sha(q):
    # Explicit native parameter/contact bytes, not seed label or live state.
    mesh=q.moe_cortex.synaptic_mesh
    return c.h._digest(*(n._numpy(col.w_ff.w_slow) for col in q.moe_cortex.columns),
        n._numpy(mesh.zone_targets),n._numpy(mesh.zone_connection_weights),n._numpy(q.spiking_language_loop.w_projector))
