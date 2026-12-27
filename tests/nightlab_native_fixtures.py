"""Reusable deterministic tiny native owners for Night Lab regressions.

No archived research datasets, external probes, or historical git objects.
"""
from __future__ import annotations
import random
import numpy as np
import torch
from test_v19_spiking_language import tiny_core, SparselyGatedCorticalMoE, OrganismPhysiology, SONReflectiveColumn
from ziwago.organism.integrated import IntegrationConfig
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop

def fixture(seed: int, *, capacitance: float, ff_strength: float, dwell: int):
    from test_v19_spiking_language import (
        tiny_core, SparselyGatedCorticalMoE, OrganismPhysiology, SONReflectiveColumn)
    from ziwago.organism.integrated import IntegrationConfig
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    core = tiny_core()
    core.moe_cortex = SparselyGatedCorticalMoE(3,128,64,seed=seed,collect_telemetry=True)
    for i, col in enumerate(core.moe_cortex.columns):
        col.pyr.cfg.stochastic=False
        col.pyr.cfg.c_m=capacitance
        # Deliberately controlled zone weight specialization. All exposed zones
        # still receive exactly the same physical afferent; no new input path.
        col.w_ff.w_slow.zero_(); col.w_ff.w_fast.zero_()
        col.w_ff.mask.fill_(True); col.w_ff.enable_block_sparse=False
        col.w_ff.w_slow[i*32:(i+2)*32].fill_(ff_strength)
    core.chemistry=OrganismPhysiology(3)
    core.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=3,d_vec=64,seed=seed)
    core.spiking_language_loop=CoincidenceLanguageLoop(core.moe_cortex,seed=seed+1)
    core.spiking_language_loop.ensure_tokens(list(range(32)))
    core.spiking_language_loop.learning_enabled=False
    core.enable_integrated_organism(IntegrationConfig(ticks_per_token=dwell,language_full_window=True))
    core._neuromod_reference=core._raw_neuromod_gains()
    return core


def controlled_inputs(windows: int):
    if windows not in (1,2):
        raise ValueError("bounded one or two logical windows required")
    return (torch.ones(64)*.1, torch.linspace(.05,.15,64))[:windows]


def son_fixture(seed=19):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    core=tiny_core(); n=6
    core.moe_cortex=SparselyGatedCorticalMoE(n,128,64,seed=seed,collect_telemetry=True)
    for col in core.moe_cortex.columns:
        col.pyr.cfg.stochastic=False;col.pyr.cfg.c_m=.1
        col.w_ff.w_slow.zero_();col.w_ff.w_fast.zero_()
        col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False;col.w_ff.w_slow.fill_(2.)
    core.chemistry=OrganismPhysiology(n)
    core.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=n,d_vec=64,seed=seed)
    core.spiking_language_loop=CoincidenceLanguageLoop(core.moe_cortex,seed=seed+1)
    core.spiking_language_loop.ensure_tokens(list(range(32)))
    core.spiking_language_loop.learning_enabled=False
    core.enable_integrated_organism(IntegrationConfig(ticks_per_token=3,language_full_window=True))
    core._neuromod_reference=core._raw_neuromod_gains()
    for i in range(32):core.dendritic_plateau_readout._ensure_token_col(i)
    return core


def configure(seed,phase):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    c=tiny_core()
    c.enable_integrated_organism(config=IntegrationConfig(ticks_per_token=1,
                                dual_hippocampus_enabled=False))
    c.learning_enabled=False
    rng=np.random.default_rng(seed)
    b=c.chemistry
    b.zone_atp[:]=torch.tensor(rng.uniform(.82,.99,2),dtype=torch.float64)
    b.zone_ado[:]=torch.tensor(rng.uniform(.01,.12,2),dtype=torch.float64)
    b.process_s=float(rng.uniform(.02,.14))
    if phase!="awake":
        b.request_sleep()
    if phase in ("rem","boundary"):
        if phase=="rem":
            b.advance(torch.zeros(2,dtype=torch.float64),dt_ms=b.physiology_cfg.nrem_min_ms)
            assert b.phase=="rem"
        else:
            # Explicit counterfactual initial dwell, physical transition is real.
            b.phase_elapsed_ms=b.physiology_cfg.nrem_min_ms-.25
    return c


VOCAB=32
EOS=31
ENTITIES=('alpha','beta','gamma','delta')
WORDS={w:i+1 for i,w in enumerate(ENTITIES)}|{'gives':8,'shows':9,'query':16,'agent':17,'recipient':18}
WORDS.update({f'scene{i}':20+i for i in range(8)})
WORDS.update({f'tok{i}':i for i in range(EOS) if i not in WORDS.values()})

def owner(seed=19):
    core=fixture(seed,capacitance=.1,ff_strength=2.,dwell=3)
    # Stand-in exact text codec; every synthetic token has a unique native ID.
    # This is not a real BPE vocabulary or pretrained language model.
    core.encode_text=lambda text:[WORDS[w] for w in text.lower().split()]
    core._id_to_token_raw={v:(' '+k) for k,v in WORDS.items()}
    core._id_to_token_raw[EOS]='<|endoftext|>'
    for i in range(VOCAB):core.dendritic_plateau_readout._ensure_token_col(i)
    return core
