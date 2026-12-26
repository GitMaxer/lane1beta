"""Фаза медленноволнового сна (SWS / SHY Тонони–Чирелли) — слой организма.

Вынесено из train_ziwago_v15_omniscient_marathon.py (#32, 2026-11-12):
единственная живая v15-функция, нужная v19-режиму плоского организма
(ZiwagoOrganism(integrated=False)). Self-contained: только torch.
"""
from __future__ import annotations

import math
from numbers import Real
from typing import TYPE_CHECKING, Dict

import torch

if TYPE_CHECKING:
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14


def retain_ca3_pole_identity(organism, indices):
    """Prepare optional pole-addressed contrast records before mutating CA3."""
    readout=organism.dendritic_plateau_readout
    old_count=int(readout.w_ca3_attractors.shape[0])
    if len(set(indices))!=len(indices) or any(type(i) is not int or not 0<=i<old_count for i in indices):
        raise ValueError("Invalid CA3 address map")
    remap={old:new for new,old in enumerate(indices)}
    contrast=getattr(organism,"ca3_contrast_memory",None)
    mapped=None
    if contrast is not None:
        from ..cognition.language.contrast_memory import ContrastMemory
        if type(contrast) is not ContrastMemory:
            raise ValueError("Unsupported pole-addressed contrast state")
        state=contrast.state_dict()
        ContrastMemory.restore(readout.w_ca3_attractors,state)
        state["rows"]={remap[old]:row for old,row in state["rows"].items() if old in remap}
        bank=readout.w_ca3_attractors[indices]
        mapped=ContrastMemory.restore(bank,state) if state["rows"] else None
    readout.retain_ca3_poles(indices)
    if contrast is not None:
        organism.ca3_contrast_memory=mapped
    if hasattr(readout,"last_top_pole_idx"):
        previous_idx = readout.last_top_pole_idx
        readout.last_top_pole_idx=remap.get(previous_idx,-1)
        if previous_idx >= 0 and readout.last_top_pole_idx < 0:
            # The measured winner was removed. Its old score/salience no
            # longer describe any current pole; clear only the stale receipt.
            readout.last_top_pole_resonance = 0.0
            readout.last_top_pole_salience = 1.0
            readout.last_consolidated_boost_applied = False
    if hasattr(organism,"_apical_episode_cache"):
        organism._apical_episode_cache=None
    # These are transient records, not knowledge. Avoid keeping stale row IDs.
    for attr in ("last_selected_ca3_pole_indices","last_selected_ca3_pole_saliences","last_selected_ca3_pole_resonances"):
        if hasattr(organism,attr): setattr(organism,attr,[])
    return remap


def execute_sws_synaptic_homeostasis_and_pruning(
    organism: ZiwagoPureSynapticDialogueOrganismV14,
    downscale_factor: float = 0.985,
) -> Dict[str, float]:
    r"""Фаза медленноволнового сна Тонони–Чирелли (`Slow-Wave Sleep Synaptic Homeostasis / SHY`):
      1. Пропорционально ослабляет фоновый синаптический шум в `w_dend_out` (`w_dend_out *= downscale_factor`),
         сохраняя пиковые консолидированные NMDA-связи;
      2. Сортирует полюса аттракторов `W_CA3` по их дофаминовой значимости (`w_ca3_salience`),
         чтобы фундаментальные законы и высоконаграждённые диалоги никогда не вытеснялись шумом!"""
    if isinstance(downscale_factor, bool) or not isinstance(downscale_factor, Real):
        raise TypeError("downscale_factor must be a real scalar")
    downscale_factor = float(downscale_factor)
    if not math.isfinite(downscale_factor) or not 0.0 < downscale_factor <= 1.0:
        raise ValueError("downscale_factor must be finite and in (0, 1]")

    readout = organism.dendritic_plateau_readout
    w_dend_out = getattr(readout, "w_dend_out", None)
    if (not isinstance(w_dend_out, torch.Tensor) or w_dend_out.ndim != 2
            or w_dend_out.layout != torch.strided or w_dend_out.is_complex()
            or not w_dend_out.is_floating_point()):
        raise ValueError("SWS requires w_dend_out to be a dense floating-point matrix")

    # Validate the whole CA3 pole triplet before changing any weight. A partial
    # legacy snapshot must not leave w_dend_out downscaled before failing sort.
    pole_names = ("w_ca3_attractors", "w_ca3_sdr", "w_ca3_salience")
    poles = {name: getattr(readout, name, None) for name in pole_names}
    if any(not isinstance(value, torch.Tensor) for value in poles.values()):
        raise ValueError("SWS requires all three CA3 pole tensors")
    if any(value.ndim < 1 or value.layout != torch.strided or value.is_complex()
           or value.dtype == torch.bool for value in poles.values()):
        raise ValueError("CA3 pole tensors must be dense real tensors with a row dimension")
    row_counts = {int(value.shape[0]) for value in poles.values()}
    if len(row_counts) != 1:
        raise ValueError("CA3 attractor, SDR, and salience row counts must match")
    if poles["w_ca3_salience"].ndim != 1:
        raise ValueError("CA3 salience must be a one-dimensional score per pole")
    if not bool(torch.isfinite(poles["w_ca3_salience"]).all()):
        raise ValueError("CA3 salience must be finite before SWS sorting")
    n_poles = row_counts.pop()

    with torch.no_grad():
        if n_poles > 1:
            sorted_idx = torch.argsort(poles["w_ca3_salience"], descending=True, stable=True)
            indices = sorted_idx.tolist()
            if indices != list(range(n_poles)):
                retain = getattr(readout, "retain_ca3_poles", None)
                if callable(retain):
                    retain_ca3_pole_identity(organism, indices)
                else:
                    if any(hasattr(readout, k) for k in ("w_episode_trace", "w_episode_trace_len", "w_ca3_episode_links")):
                        raise ValueError("SWS cannot reorder unremappable CA3 episode state")
                    replacements = {name: value.index_select(0, sorted_idx.to(value.device))
                                    for name, value in poles.items()}
                    for name, value in replacements.items():
                        setattr(readout, name, value)
                if hasattr(organism, "_apical_episode_cache"):
                    organism._apical_episode_cache = None
        before_norm = float(w_dend_out.norm().item())
        # Мягкое гомеостатическое подавление слабого синаптического шума (< 0.05) при сохранении сильных связей
        weak_mask = w_dend_out.abs() < 0.05
        w_dend_out[weak_mask] *= 0.85
        w_dend_out[~weak_mask] *= downscale_factor
        after_norm = float(w_dend_out.norm().item())


    return {
        "ca3_poles_sorted": n_poles,
        "w_dend_out_norm_before": round(before_norm, 2),
        "w_dend_out_norm_after": round(after_norm, 2),
    }
