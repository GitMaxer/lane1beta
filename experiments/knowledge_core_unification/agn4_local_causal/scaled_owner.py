"""Parameterized native HMT14 fixture (fresh owner, not a production checkpoint).
No SLL learning/generation; only initialize its required native owner ABI.
"""
from pathlib import Path
from hashlib import sha256
import random,json
import numpy as np
import torch
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.cortex.son_reflection import SONReflectiveColumn
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer
from ziwago.core.sdr import CompositionalVSABPEEncoder
from train_ziwago_v14_pure_synaptic_dialogue import (BA44AttractorSyntaxBridge,ConversationalDialogueState,DendriticPlateauMatrixReadout,PredictiveCodingCorticalReadout,ThetaGammaRoleFillerBinder,ZiwagoPureSynapticDialogueOrganismV14)
from source_panel import N

def scaled_owner(seed,root,*,columns=4,neurons=64,stochastic=False):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);root=Path(root)
    vocab={chr(97+i):i for i in range(N)};root.joinpath('vocab.json').write_text(json.dumps(vocab));root.joinpath('merges.txt').write_text('#version: 0.2\n')
    q=ZiwagoPureSynapticDialogueOrganismV14.__new__(ZiwagoPureSynapticDialogueOrganismV14)
    q.root,q.seed=root,seed;q.collect_telemetry=True
    q.moe_cortex=SparselyGatedCorticalMoE(n_columns=columns,neurons_per_column=neurons,n_in=64,seed=seed,collect_telemetry=True)
    for c in q.moe_cortex.columns:c.pyr.cfg.stochastic=bool(stochastic);c.pyr.cfg.c_m=1.
    q.spiking_language_loop=SpikingLanguageLoop(q.moe_cortex,seed=seed+1)
    q.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=columns,d_vec=64,seed=seed)
    q.chemistry=OrganismPhysiology(columns)
    q.pc_readout=PredictiveCodingCorticalReadout(vocab_size=32,d_token=64,d_state=256,seed=seed)
    q.dendritic_plateau_readout=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=16,seed=seed)
    q.dialogue_state=ConversationalDialogueState();q.role_filler_binder=ThetaGammaRoleFillerBinder();q.ba44_syntax_bridge=BA44AttractorSyntaxBridge()
    q.vsa_encoder=CompositionalVSABPEEncoder(str(root/'vocab.json'),str(root/'merges.txt'),n_base=N,seed=seed+7000)
    q._id_to_token_raw={v:k for k,v in vocab.items()};q.eos_token_id=N-1;q._vec64_cache={}
    q.encode_text=lambda text:[ord(v)-97 for v in text.lower() if 'a'<=v<='x']
    q.w_stimulus_to_onset=torch.zeros(64,neurons);q.onset_pair_synapses,q.onset_pair_ctx_vec={},{}
    q.synaptic_bigram_g,q.synaptic_trigram_g={},{};q.synaptic_trigram_ctx,q.synaptic_fourgram_g={},{}
    q.use_ngrams=False;q.chemistry_actuation_enabled=True;q.chemistry_path_policy_enabled=True
    q.evidence_log_scales=torch.zeros(4);q.last_token_evidence_trace=[]
    q.total_pairs_trained,q.total_tokens_trained,q.cumulative_da_reward=0,0,0.;q.language_memory_records=[]
    q.external_grounding_verifier_fn=None;q.learning_enabled,q._evaluation_depth=True,0
    q.dialogue_writes_enabled=q.online_learning_enabled=True
    q.temporal_codec=ThetaGammaSpikingPhaseMultiplexer(n_gamma_slots=1,bins_per_gamma=81)
    q.temporal_mode='normal';q.temporal_generator=torch.Generator().manual_seed(seed)
    q.last_temporal_report={};q.last_ca3_top1_resonance,q.last_multi_hop_used=1.,False
    q.tokenizer_sha256=sha256(root.joinpath('vocab.json').read_bytes()+root.joinpath('merges.txt').read_bytes()).hexdigest()
    q.enable_integrated_organism();q._neuromod_reference=dict(q._raw_neuromod_gains());q.spiking_language_loop.ensure_tokens(list(range(N)));q.life.cfg.ticks_per_token=1
    return q
