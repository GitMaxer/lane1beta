r"""Задача 2 `upgrade11.txt` + Задачи 1–2 `upgrade12.txt` + Тракт `lab2.txt` (P1–P8, F#19–F#111):
==================================================================================================
Масштабированная кора **Ziwago-Prime v10.5 (`SparselyGatedCorticalMoE`)**:
`8` специализированных кортикальных колонок по `512` нейронов (`4,096` мультикомпартментных пирамидных
нейронов, `28,672` нелинейных дендритных ветвей Пуарази–Бениагева) с полной интеграцией прорывов
из `upgrade12.txt` и `lab2.txt`:

  1. **Дискретные Состояния для Predictive Coding (`All-or-None Discrete Surprise` + `Stranger's Check`, `upgrade12.txt` #1, `lab2.txt` P8 / F#109 / F#111)**:
     - Вместо мягкой непрерывной ошибки вводится **бинарный верификационный барьер (`all-or-none`)**:
       если ошибка предсказания выше порога $	heta_{	ext{pin}}$ — генерируется дискретный спайк
       **«Галлюцинация / Рассогласование» (`Discrete_Surprise = 1`)**, если ниже — **«Совпадение» (`Discrete_Surprise = 0`)**.
     - **Аппаратный протокол «Тест незнакомца» (`Stranger's Check`, NOX F#111)**:
       при проверке кандидата верификационная голова параллельно оценивает контрастное (альтернативное)
       скрытое состояние. Если прагматический член подавляет эпистемическую альтернативу (custodial trap)
       или срабатывает `Discrete_Surprise == 1`, мгновенно включается **жёсткая стена `Anti-Attractor`**
       (микродействие `PROBE` + сброс застрявшего контекста), физически блокирующая галлюцинации и петли!

  2. **Lag-based phase router (`Lag-Based dwPLI + Directed Transfer`)**:
     - The router updates delayed phase relations and directed rate transfer between columns.
     - `verify_reference_sweep_invariance` checks a shared additive phase offset only.
     - It does not model volume conduction as a shared temporal signal mixed into channels with different weights.
  3. **Тактовые Домены Спящих Колонок и Аналитическая Регидратация (`Clock-Domain Allocation & Analytic Rehydration`, `lab2.txt` P1 & P2 / F#79 / F#60)**:
     - На каждом такте активны только `2–3` колонки (`Hot State`), а остальные `5–6` колонок находятся
       в `Cold State` (`75%` нейронов не тратят циклы CPU/GPU).
     - Каждая спящая колонка хранит метку времени последнего обновления $t_{	ext{last}, m}$. При пробуждении
       в момент $t_{	ext{event}}$ её мембранные потенциалы и проводимости **аналитически регидратируются**
       точным экспоненциальным скачком за $O(1)$:
       $$V(t_{	ext{event}}) = E_L + (V(t_{	ext{last}}) - E_L)e^{-(t_{	ext{event}} - t_{	ext{last}})/	au_m}$$

  4. **Динамический Аппаратный Кроссовер `Block-Sparse <-> Dense GEMM` (`lab2.txt` P5 / F#80 / F#82)**
     и **Термодинамический Порог Забывания (`F#58`)**.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import threading
import zlib
from copy import deepcopy
from dataclasses import dataclass, field
import importlib
import math
from numbers import Integral
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from ziwago.evaluation.gates import copy_checkpoint_tensor
from .routing_ids import validate_route_lock_ids
from .generation_snapshot_budget import active_generation_budget, current_task_ref, matching_task


# Порог «большого» тензора для лёгкого снимка: 1 MiB (1 048 576 байт). Замер показал, что
# в дереве 358 РАЗЛИЧНЫХ тензоров по ~4.2 МБ (1.57 ГБ) — это буферы обучения
# синапсов (eligibility, tag, spine_age, si_*, u_syn, branch_kernel, …) по 48
# синапсам. Ранее порог 4 MiB исключал часть тензоров размером около
# 4.19·10^6 байт; теперь порог снижен до 1 MiB.
# ЛЁГКИЙ РЕЖИМ: крупный тензор не клонируется — вместо клона в снимок
# пишется его счётчик версий (`_versions`), если вызывающий запросил его.
# Этот низкоуровневый сериализатор сам версии не проверяет: production
# `evaluation_context` проверяет их после восстановления. Другие callers
# должны выполнить такую проверку самостоятельно или не включать reuse_tensors.
# Тензоры, которые меняются обязаны (u_syn — ресурс депрессии, он входит в
# эффективный вес и влияет на ответ), объявляют себя через
# `evaluation_volatile_tensors` — их клонируют всегда.
# Мелкие состояния (химия, зональные тензоры, телеметрия) меняются и остаются
# клонами: они меньше мегабайта.
_LIGHT_SNAPSHOT_MIN_BYTES = 1024 * 1024

# Only private, transient generation snapshots use this codec. Neither
# export_state_dict nor user-facing dynamic snapshots change their format.
_PACK_GENERATION = ContextVar("pack_generation_synapses", default=None)
_GENERATION_PACK_MIN_BYTES = _LIGHT_SNAPSHOT_MIN_BYTES


class _PackingLease:
    def __init__(self):
        self.active = True
        self.thread = threading.get_ident()
        self.task = current_task_ref()


@contextmanager
def compact_generation_snapshots():
    lease = _PackingLease()
    token = _PACK_GENERATION.set(lease)
    try:
        yield
    finally:
        lease.active = False
        _PACK_GENERATION.reset(token)


def _generation_packing_enabled():
    lease = _PACK_GENERATION.get()
    return bool(lease is not None and lease.active
                and lease.thread == threading.get_ident() and matching_task(lease.task))


@dataclass(frozen=True)
class _PackedSynapse:
    shape: tuple
    data: bytes

    def tensor(self):
        raw = bytearray(zlib.decompress(self.data))
        if len(raw) != math.prod(self.shape) * 4:
            raise ValueError("Invalid transient synapse image")
        return torch.frombuffer(raw, dtype=torch.float32).view(self.shape)

# Мёртвые атрибуты runtime-дерева: они пришли из линии кода с CSR-представлением
# синапса, которого в текущем коде нет (grep по ziwago/ — пусто). В чекпоинте
# они занимали 269 МБ (csr_col_idx/csc_row_idx по 4.2 МБ int64 на синапс) и
# после restore становились атрибутами живого объекта, которых никто не читает:
# чистый мёртвый вес в RAM и на диске. Их нельзя материализовать и нельзя
# выгружать дальше.
_LEGACY_DEAD_RUNTIME_ATTRIBUTES = frozenset({
    "csr_row_ptr", "csr_col_idx", "csc_col_ptr", "csc_row_idx",
    # Кэш float32-маски синапса: после 16.11 живёт вне объекта, но в
    # чекпоинтах, сделанных до этого, остался как поле экземпляра — и тащил
    # в снимок копию маски (4.19 МБ на синапс). При восстановлении такие
    # поля не материализуются.
    "_mask_float_cache",
})

# Обучающие синаптические матрицы, которые можно не копировать в краткоживущий
# beam snapshot. `u_syn` влияет на forward path, а `eligibility` является частью
# восстанавливаемого состояния обучения; оба всегда входят в снимок.
_SYNAPSE_MATRIX_DYNAMIC_FIELDS = frozenset({
    "tag", "spine_age", "spine_health", "het_trace",
})


# Derived, process-local fields cannot be part of a portable runtime identity.
# They are invalidated at every restore and rebuilt by their owning class.
_DERIVED_RUNTIME_CACHES = frozenset({
    "_branch_mask_cache", "_branch_mask_key",
    "_episode_keys", "_episode_keys_owner_id",
    "_spatial_contract_cache", "_criticality_window_cache",
})


def _packed_zone_context_host_values(atp, ado, f_mod, enabled):
    vectors = [atp.detach(), ado.detach()]
    if f_mod is not None:
        vectors.append(f_mod.detach())
    if enabled is not None:
        vectors.append(enabled.detach().to(dtype=atp.dtype))
    host = torch.stack(vectors).cpu().tolist()
    return (host[0], host[1],
            [bool(v) for v in host[2 + int(f_mod is not None)]] if enabled is not None else None,
            host[2] if f_mod is not None else None)


def _zone_context_host_values(atp, ado, f_mod, enabled):
    """Preserve scalar values/types while batching compatible CUDA reads.

    Keeping CPU and heterogeneous dtype/device inputs on the old path
    prevents implicit dtype coercion and avoids needless CPU stacking.
    Validation and causal clock ordering are owned by the caller.
    """
    compatible = (torch.is_tensor(atp) and torch.is_tensor(ado)
                  and atp.device.type == "cuda" and ado.device == atp.device
                  and atp.dtype == ado.dtype
                  and atp.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
                  and (f_mod is None or (f_mod.device == atp.device and f_mod.dtype == atp.dtype))
                  and (enabled is None or (enabled.device == atp.device and enabled.dtype == torch.bool)))
    if compatible:
        return _packed_zone_context_host_values(atp, ado, f_mod, enabled)
    return (atp.detach().cpu().tolist(), ado.detach().cpu().tolist(),
            enabled.detach().cpu().tolist() if enabled is not None else None,
            f_mod.detach().cpu().tolist() if f_mod is not None else None)


def _pack_mesh_chemical_snapshot(atp, ado, load, device):
    """Owned FP32 [zone, ATP/ADO/load] receipt; never alias physical pools."""
    if (device.type == "cpu" and load is not None
            and atp.device.type == "cpu" and ado.device.type == "cpu"
            and load.device.type == "cpu"
            and atp.dtype == ado.dtype == load.dtype == torch.float64):
        # Native physiology owns CPU FP64 zone vectors. One packed cast
        # preserves each value's FP64 -> FP32 rounding with two allocations
        # (stack, cast), not three individual casts plus stack.
        return torch.stack((atp, ado, load), dim=1).to(dtype=torch.float32).detach()
    # Existing optional/heterogeneous and CUDA behavior is unchanged.
    atp = atp.to(device=device, dtype=torch.float32)
    ado = ado.to(device=device, dtype=torch.float32)
    load = (torch.zeros_like(atp) if load is None
            else load.to(device=device, dtype=torch.float32))
    return torch.stack((atp, ado, load), dim=1).detach()


def export_runtime_tree(value, exclude=(), _tensor_memo=None,
                      reuse_tensors=False, _versions=None, _force_clone=False):
    """Copy data-only state while preserving shared tensors within the snapshot."""
    if _tensor_memo is None:
        _tensor_memo = {}
    if isinstance(value, torch.Tensor):
        if id(value) not in _tensor_memo:
            # ЛЁГКИЙ РЕЖИМ: большой тензор не клонируется — в read-only
            # оценке он не меняется, а клон стоил бы гигабайты RAM.
            if (reuse_tensors and not _force_clone
                    and value.numel() * value.element_size() >= _LIGHT_SNAPSHOT_MIN_BYTES):
                _tensor_memo[id(value)] = value
                if _versions is not None:
                    _versions[id(value)] = (value, int(value._version))
            else:
                _tensor_memo[id(value)] = value.detach().clone()
        return _tensor_memo[id(value)]
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, Path):
        return {"__path__": str(value)}
    if isinstance(value, slice):
        return {"__slice__": [value.start, value.stop, value.step]}
    if isinstance(value, torch.Generator):
        # Like tensors, a shared generator is one mutable stream. Preserve its
        # receipt identity inside this exported tree without changing the
        # serialized fields or ordinary independent-stream bytes.
        if id(value) not in _tensor_memo:
            _tensor_memo[id(value)] = {"__generator__": value.get_state().clone(),
                                       "device": str(value.device)}
        return _tensor_memo[id(value)]
    if isinstance(value, (torch.dtype, torch.device)):
        return {"__torch_type__": str(value)}
    if isinstance(value, dict):
        return {k: export_runtime_tree(v, _tensor_memo=_tensor_memo, reuse_tensors=reuse_tensors, _versions=_versions) for k, v in value.items() if not callable(v)}
    if isinstance(value, list):
        return [export_runtime_tree(v, _tensor_memo=_tensor_memo, reuse_tensors=reuse_tensors, _versions=_versions) for v in value]
    if isinstance(value, (tuple, set)):
        values = sorted(value, key=repr) if isinstance(value, set) else value
        return {"__sequence__": type(value).__name__, "items": [export_runtime_tree(v, _tensor_memo=_tensor_memo, reuse_tensors=reuse_tensors, _versions=_versions) for v in values]}
    if isinstance(value, deque):
        # deque с ограничением длины (окно лавин в мониторе критичности):
        # хранить его содержимое И maxlen, иначе после загрузки окно перестаёт
        # быть ограниченным и метрика лавин меняет смысл.
        return {"__deque__": [export_runtime_tree(v, _tensor_memo=_tensor_memo, reuse_tensors=reuse_tensors, _versions=_versions) for v in value],
                "maxlen": value.maxlen}
    if callable(value):
        raise TypeError("Callables are not runtime checkpoint data")
    if hasattr(value, "__dict__"):
        object_ids = _tensor_memo.setdefault(_RUNTIME_OBJECT_IDS, {})
        object_ref = object_ids.get(id(value))
        if object_ref is not None:
            return {"__object_ref__": object_ref}
        object_ref = len(object_ids) + 1
        object_ids[id(value)] = object_ref
        cls = type(value)
        module = cls.__module__
        if not (module.startswith("ziwago.") or module.startswith("train_ziwago_")
                or module.startswith("torch.nn.") or module == "types"
                or (module == "__main__" and cls.__name__ in {"ThetaGammaRoleFillerBinder", "ConversationalDialogueState", "DendriticPlateauMatrixReadout", "BA44AttractorSyntaxBridge"})):
            raise TypeError(f"Unsupported runtime object: {module}.{cls.__name__}")
        # Тензоры, которые меняются в read-only оценке, клонируются всегда.
        volatile = set(getattr(value, "evaluation_volatile_tensors", ()) or ())
        attributes = {}
        for key, item in vars(value).items():
            if key in exclude or callable(item):
                continue
            if key in _LEGACY_DEAD_RUNTIME_ATTRIBUTES or key in _DERIVED_RUNTIME_CACHES:
                continue
            attributes[key] = export_runtime_tree(
                item, _tensor_memo=_tensor_memo, reuse_tensors=reuse_tensors,
                _versions=_versions, _force_clone=(key in volatile))
        return {"__object_id__": object_ref,
                "__object__": f"{module}:{cls.__name__}", "attributes": attributes}
    raise TypeError(f"Unsupported runtime state: {type(value).__name__}")


_LEGACY_TAG_MODULE = {
    "train_ziwago_v11_5_predictive_readout_pfc:PredictiveCodingCorticalReadout":
        "ziwago.cognition.language.predictive_readout",
    "train_ziwago_v14_pure_synaptic_dialogue:BA44AttractorSyntaxBridge":
        "ziwago.cognition.language.syntax",
    "train_ziwago_v14_pure_synaptic_dialogue:ConversationalDialogueState":
        "ziwago.cognition.dialogue",
    "train_ziwago_v14_pure_synaptic_dialogue:DendriticPlateauMatrixReadout":
        "ziwago.cognition.language.readout",
    "train_ziwago_v14_pure_synaptic_dialogue:ThetaGammaRoleFillerBinder":
        "ziwago.cognition.memory.role_filler",
}
_MAIN_RUNTIME_CLASSES = {"ThetaGammaRoleFillerBinder", "ConversationalDialogueState",
                         "DendriticPlateauMatrixReadout", "BA44AttractorSyntaxBridge"}
_RUNTIME_GENERATOR_MEMO = "__runtime_generator_memo__"
_RUNTIME_TENSOR_TARGETS = "__runtime_tensor_targets__"
_RUNTIME_OVERLAP_TARGETS = "__runtime_overlap_targets__"
_RUNTIME_OBJECT_IDS = "__runtime_object_ids__"
_RUNTIME_OBJECTS = "__runtime_objects__"
_RUNTIME_OBJECT_TARGETS = "__runtime_object_targets__"
_RUNTIME_OVERLAP_SOURCE_COPIES = "__runtime_overlap_source_copies__"


def _storage_key(tensor: torch.Tensor):
    if tensor.numel() == 0:
        return None
    storage = tensor.untyped_storage()
    return (tensor.device.type, tensor.device.index, storage.data_ptr())


def _iter_runtime_tensors(value, seen=None):
    """Yield tensors in a live or encoded runtime tree without following cycles."""
    if seen is None:
        seen = set()
    if isinstance(value, torch.Tensor):
        yield value
        return
    if value is None or isinstance(value, (bool, int, float, str, bytes, Path)):
        return
    value_id = id(value)
    if value_id in seen:
        return
    seen.add(value_id)
    if isinstance(value, dict):
        children = value.values()
    elif isinstance(value, (list, tuple, set, deque)):
        children = value
    elif hasattr(value, "__dict__"):
        children = (v for v in vars(value).values() if not callable(v))
    else:
        return
    for child in children:
        yield from _iter_runtime_tensors(child, seen)


def _prepare_overlap_safe_sources(current, state, memo) -> None:
    """Clone snapshot tensors that alias a different restore target.

    Exchanged tensor references can otherwise overwrite a source before the
    later field is restored. Exact current/source matches stay aliased.
    """
    target_storage_owners: Dict[object, set[int]] = {}
    for tensor in _iter_runtime_tensors(current):
        key = _storage_key(tensor)
        if key is not None:
            target_storage_owners.setdefault(key, set()).add(id(tensor))
    target_storages = set(target_storage_owners)
    memo[_RUNTIME_OVERLAP_TARGETS] = {
        tensor_id for owners in target_storage_owners.values() if len(owners) > 1
        for tensor_id in owners
    }
    copies = {}

    def visit(cur, saved):
        if isinstance(saved, torch.Tensor):
            # setdefault would eagerly materialize its cloned argument for
            # every occurrence, even after this exact saved owner already has
            # a safe before-image. Preserve one copy per tensor identity (not
            # per backing storage; distinct views may cover different bytes).
            source_id = id(saved)
            if source_id not in copies:
                key = _storage_key(saved)
                if cur is not saved and key is not None and key in target_storages:
                    copies[source_id] = saved.detach().clone()
            return
        if isinstance(saved, dict):
            if "__object_ref__" in saved or "__path__" in saved or "__slice__" in saved:
                return
            if "__object__" in saved:
                attrs = saved.get("attributes", {})
                current_attrs = vars(cur) if hasattr(cur, "__dict__") else {}
                for name, child in attrs.items():
                    visit(current_attrs.get(name), child)
                return
            if "__sequence__" in saved:
                saved_items = saved.get("items", [])
                current_items = list(cur) if isinstance(cur, (list, tuple, set)) else []
                for index, child in enumerate(saved_items):
                    visit(current_items[index] if index < len(current_items) else None, child)
                return
            if "__deque__" in saved:
                current_items = list(cur) if isinstance(cur, deque) else []
                for index, child in enumerate(saved["__deque__"]):
                    visit(current_items[index] if index < len(current_items) else None, child)
                return
            current_map = cur if isinstance(cur, dict) else (
                vars(cur) if hasattr(cur, "__dict__") else {})
            for name, child in saved.items():
                visit(current_map.get(name), child)
            return
        if isinstance(saved, list):
            current_items = cur if isinstance(cur, (list, tuple)) else []
            for index, child in enumerate(saved):
                visit(current_items[index] if index < len(current_items) else None, child)

    visit(current, state)
    if copies:
        memo[_RUNTIME_OVERLAP_SOURCE_COPIES] = copies


def _resolve_runtime_class(module, name):
    """Resolve a checkpoint __object__ tag to the current class.

    Чекпоинты до рефакторинга v21 хранят легаси-модули: neuroweave10.* (перенесён
    в ziwago.* blanket-префиксом, замер diag9 31/31) и классы тренеров v11_5/v14
    (переехали в ziwago.cognition.*, grep class-определений). Карта ниже — точные
    текущие расположения; имя класса не меняется.
    """
    tag = f"{module}:{name}"
    if tag in _LEGACY_TAG_MODULE:
        module = _LEGACY_TAG_MODULE[tag]
    elif module.startswith("neuroweave10."):
        module = "ziwago." + module[len("neuroweave10."):]
    if not (module.startswith("ziwago.") or module.startswith("train_ziwago_")
            or module.startswith("torch.nn.") or module == "types"
            or (module == "__main__" and name in _MAIN_RUNTIME_CLASSES)):
        raise ValueError("Unsupported runtime class tag")
    return getattr(importlib.import_module(module), name)


def validate_runtime_tree_data(state) -> None:
    """Validate encoded runtime-tree structure without touching a live owner.

    A malformed class tag or dangling shared-object reference must be rejected
    before ``load_runtime_tree`` starts copying tensors into the current model.
    This is a structural preflight; it does not claim semantic validation of
    every module-specific attribute.
    """
    object_ids = set()

    def visit(value, path: str) -> None:
        if isinstance(value, torch.Tensor) or value is None or isinstance(
                value, (bool, int, float, str, bytes, Path)):
            return
        if isinstance(value, (list, tuple, set)):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")
            return
        if not isinstance(value, dict):
            raise ValueError(f"Unsupported runtime-tree value at {path}: {type(value).__name__}")

        markers = [key for key in (
            "__object_ref__", "__object__", "__generator__", "__sequence__",
            "__deque__", "__path__", "__slice__", "__torch_type__",
        ) if key in value]
        if len(markers) > 1:
            raise ValueError(f"Conflicting runtime-tree markers at {path}")
        if "__object_ref__" in value:
            object_ref = value["__object_ref__"]
            if (isinstance(object_ref, bool) or not isinstance(object_ref, int)
                    or object_ref <= 0 or object_ref not in object_ids):
                raise ValueError(f"Unresolved runtime object reference at {path}")
            return
        if "__object__" in value:
            tag = value["__object__"]
            if not isinstance(tag, str) or ":" not in tag:
                raise ValueError(f"Invalid runtime object tag at {path}")
            module, name = tag.split(":", 1)
            try:
                _resolve_runtime_class(module, name)
            except Exception as exc:
                raise ValueError(f"Invalid runtime object tag at {path}: {tag}") from exc
            object_id = value.get("__object_id__")
            if object_id is not None:
                if (isinstance(object_id, bool) or not isinstance(object_id, int)
                        or object_id <= 0 or object_id in object_ids):
                    raise ValueError(f"Invalid or duplicate runtime object id at {path}")
                object_ids.add(object_id)
            attrs = value.get("attributes")
            if not isinstance(attrs, dict):
                raise ValueError(f"Runtime object attributes must be a mapping at {path}")
            visit(attrs, f"{path}.attributes")
            return
        if "__generator__" in value:
            generator_state = value["__generator__"]
            device = value.get("device")
            if not isinstance(generator_state, torch.Tensor) or not isinstance(device, str):
                raise ValueError(f"Invalid runtime generator state at {path}")
            try:
                torch.Generator(device=device).set_state(generator_state.detach().cpu())
            except Exception as exc:
                raise ValueError(f"Invalid runtime generator state at {path}") from exc
            return
        if "__sequence__" in value:
            if value["__sequence__"] not in {"tuple", "set"} or not isinstance(
                    value.get("items"), list):
                raise ValueError(f"Invalid runtime sequence at {path}")
            visit(value["items"], f"{path}.items")
            return
        if "__deque__" in value:
            items, maxlen = value["__deque__"], value.get("maxlen")
            if (not isinstance(items, list)
                    or (maxlen is not None and (isinstance(maxlen, bool)
                        or not isinstance(maxlen, int) or maxlen < 0))):
                raise ValueError(f"Invalid runtime deque at {path}")
            visit(items, f"{path}.__deque__")
            return
        if "__path__" in value:
            if not isinstance(value["__path__"], str):
                raise ValueError(f"Invalid runtime path at {path}")
            return
        if "__slice__" in value:
            raw = value["__slice__"]
            if not isinstance(raw, list) or len(raw) != 3:
                raise ValueError(f"Invalid runtime slice at {path}")
            return
        if "__torch_type__" in value:
            name = value["__torch_type__"]
            if not isinstance(name, str):
                raise ValueError(f"Invalid runtime torch type at {path}")
            try:
                getattr(torch, name[6:]) if name.startswith("torch.") else torch.device(name)
            except Exception as exc:
                raise ValueError(f"Invalid runtime torch type at {path}") from exc
            return
        for key, child in value.items():
            visit(child, f"{path}.{key}")

    visit(state, "$runtime")


def _runtime_tensor_bytes_equal(current, saved):
    """Bit-exact equality for native restoration (including signed zero/NaN).

    Contiguous tensors use zero-copy byte views. Bound scratch storage for
    other layouts by visiting first-axis slices; no arithmetic or dtype cast.
    """
    if (current.shape != saved.shape or current.dtype != saved.dtype
            or current.device != saved.device):
        return False
    if current is saved or current.numel() == 0:
        return True
    if current.is_contiguous() and saved.is_contiguous():
        return torch.equal(current.reshape(-1).view(torch.uint8),
                           saved.reshape(-1).view(torch.uint8))
    row_bytes = math.prod(current.shape[1:]) * current.element_size()
    cap = 8 * 1024 * 1024
    if row_bytes > cap:
        return all(_runtime_tensor_bytes_equal(a, b) for a, b in zip(current, saved))
    rows = max(1, cap // max(1, row_bytes))
    for i in range(0, current.shape[0], rows):
        a, b = current[i:i + rows], saved[i:i + rows]
        if not torch.equal(a.contiguous().reshape(-1).view(torch.uint8),
                           b.contiguous().reshape(-1).view(torch.uint8)):
            return False
    return True


def load_runtime_tree(current, state, _tensor_memo=None, _reuse_current_tensors=False,
                      _remove_missing_attributes=False, _adopt_checkpoint_tensors=False,
                      _copy_checkpoint_tensors=False, *, _generator_memo=None):
    """Restore data-only state without breaking shared tensor identity."""
    if _tensor_memo is None:
        _tensor_memo = {}
        if _reuse_current_tensors:
            _prepare_overlap_safe_sources(current, state, _tensor_memo)
    # Generator ownership is independent of tensor alias preparation. Passing
    # a prefilled tensor memo merely to carry the generator ledger would
    # bypass the existing root overlap preflight and can corrupt snapshots.
    if _generator_memo is not None:
        _tensor_memo[_RUNTIME_GENERATOR_MEMO] = _generator_memo
    if isinstance(state, (torch.Tensor, _PackedSynapse)):
        # Memoize the snapshot owner, never the temporary decompressed view.
        if id(state) not in _tensor_memo:
            packed = isinstance(state, _PackedSynapse)
            safe_state = state.tensor() if packed else _tensor_memo.get(
                _RUNTIME_OVERLAP_SOURCE_COPIES, {}).get(id(state), state)
            targets = (_tensor_memo.setdefault(_RUNTIME_TENSOR_TARGETS, {})
                       if _reuse_current_tensors else {})
            target_owner = targets.get(id(current)) if isinstance(current, torch.Tensor) else None
            overlapping_target_ids = _tensor_memo.get(_RUNTIME_OVERLAP_TARGETS, set())
            can_reuse = (target_owner in (None, id(state))
                         and id(current) not in overlapping_target_ids)
            if (_reuse_current_tensors and can_reuse and isinstance(current, torch.Tensor)
                    and current.shape == safe_state.shape
                    and current.dtype == safe_state.dtype
                    and current.device == safe_state.device):
                # Beam/evaluation restores often replay a branch snapshot whose
                # eligibility and runtime tensors already equal the live value.
                # Avoid an otherwise redundant in-place copy: besides dirtying
                # pages, copy_ increments Tensor._version and makes a truly
                # read-only evaluation look like a mutation to its rollback guard.
                if _copy_checkpoint_tensors and not packed:
                    # Do not dispatch a Torch comparison against read-only
                    # Windows mmap storage; its native kernels can fault just
                    # like clone/copy kernels. Distinct checkpoint owners are
                    # copied through the ordinary-memory bridge below.
                    unchanged = current is state
                else:
                    unchanged = _runtime_tensor_bytes_equal(current, safe_state)
                if not unchanged:
                    with torch.no_grad():
                        if _copy_checkpoint_tensors:
                            copy_checkpoint_tensor(safe_state, out=current)
                        else:
                            current.copy_(safe_state)
                value = current
                targets[id(current)] = id(state)
            else:
                # Private mmap-backed checkpoint tensors can be adopted by a
                # fresh organism instead of cloned into a second large bank.
                # Ordinary restore callers keep the historical clone behavior.
                value = (safe_state if packed or _adopt_checkpoint_tensors
                         else copy_checkpoint_tensor(state) if _copy_checkpoint_tensors
                         else state.clone())
                if isinstance(current, torch.nn.Parameter):
                    value = torch.nn.Parameter(value, requires_grad=current.requires_grad)
            _tensor_memo[id(state)] = value
        return _tensor_memo[id(state)]
    if isinstance(state, list):
        old = current if isinstance(current, list) else []
        return [load_runtime_tree(old[i] if i < len(old) else None, v, _tensor_memo,
                                  _reuse_current_tensors, _remove_missing_attributes,
                                  _adopt_checkpoint_tensors, _copy_checkpoint_tensors)
                for i, v in enumerate(state)]
    if not isinstance(state, dict):
        return state
    if "__path__" in state:
        return Path(state["__path__"])
    if "__slice__" in state:
        return slice(*state["__slice__"])
    if "__generator__" in state:
        generator_memo = _tensor_memo.setdefault(_RUNTIME_GENERATOR_MEMO, {})
        by_source = generator_memo.setdefault("sources", {})
        claimed = generator_memo.setdefault("targets", set())
        source_id = id(state)
        if source_id in by_source:
            return by_source[source_id]
        device = torch.device(state["device"])
        if (isinstance(current, torch.Generator) and current.device == device
                and id(current) not in claimed):
            gen = current
        else:
            # A corrupted receiver can alias otherwise independent streams.
            # Reuse an existing generator no more than once per restore, even
            # across separate core/Cortex/language snapshot sections.
            gen = torch.Generator(device=device)
        gen.set_state(state["__generator__"])
        by_source[source_id] = gen
        claimed.add(id(gen))
        return gen
    if "__torch_type__" in state:
        name = state["__torch_type__"]
        return getattr(torch, name[6:]) if name.startswith("torch.") else torch.device(name)
    if "__object_ref__" in state:
        objects = _tensor_memo.get(_RUNTIME_OBJECTS, {})
        object_ref = state["__object_ref__"]
        if object_ref not in objects:
            raise ValueError(f"Runtime object reference {object_ref!r} has no owner")
        return objects[object_ref]
    if "__sequence__" in state:
        old = list(current) if isinstance(current, (tuple, set)) else []
        vals = [load_runtime_tree(old[i] if i < len(old) else None, v, _tensor_memo,
                                  _reuse_current_tensors, _remove_missing_attributes,
                                  _adopt_checkpoint_tensors, _copy_checkpoint_tensors)
                for i, v in enumerate(state["items"])]
        return tuple(vals) if state["__sequence__"] == "tuple" else set(vals)
    if "__deque__" in state:
        old = list(current) if isinstance(current, deque) else []
        vals = [load_runtime_tree(old[i] if i < len(old) else None, v, _tensor_memo,
                                  _reuse_current_tensors, _remove_missing_attributes,
                                  _adopt_checkpoint_tensors, _copy_checkpoint_tensors)
                for i, v in enumerate(state["__deque__"])]
        return deque(vals, maxlen=state.get("maxlen"))
    if "__object__" in state:
        module, name = state["__object__"].split(":", 1)
        cls = _resolve_runtime_class(module, name)
        object_id = state.get("__object_id__")
        objects = _tensor_memo.setdefault(_RUNTIME_OBJECTS, {})
        object_targets = _tensor_memo.setdefault(_RUNTIME_OBJECT_TARGETS, {})
        if object_id is not None and object_id in objects:
            obj = objects[object_id]
        elif isinstance(current, cls) and id(current) not in object_targets:
            obj = current
            if object_id is not None:
                object_targets[id(obj)] = object_id
        else:
            # A current owner may be reused at most once. If two independent
            # saved objects happen to point at one current object, allocate a
            # distinct owner for the later saved identity instead of merging
            # their fields during recursive restore.
            obj = cls.__new__(cls)
            if object_id is not None:
                object_targets[id(obj)] = object_id
        if object_id is not None:
            objects[object_id] = obj
        attrs = state["attributes"]
        # The experimental H2S actuator is absent in old/default complete
        # IntegrationConfig objects. An old configuration must never inherit
        # an already-enabled experimental actuator from the receiver, even
        # under compatibility restores that retain other new attributes.
        if (module == "ziwago.organism.integrated" and name == "IntegrationConfig"
                and "volume_h2s_nmda_enabled" not in attrs):
            vars(obj).pop("volume_h2s_nmda_enabled", None)
        # Old DHT snapshots may omit the reverse PPR adjacency cache. The
        # restored forward graph may have a different owner; keeping the
        # recipient's old reverse map would leave dangling edges on eviction.
        # Preserve current snapshots (including their present cache) exactly.
        # A missing legacy cache is lazily reconstructed by the DHT itself.
        if (module == "ziwago.memory.hippocampus" and name == "SBCVSAShardedHippocampus"
                and "_ppr_incoming" not in attrs):
            vars(obj).pop("_ppr_incoming", None)
        # B.3: снимок родительского класса (напр. v19 NeuroChemistry/ChemState),
        # восстановленный поверх живого подкласса (OrganismPhysiology/V20ChemState),
        # не знает о полях подкласса — их нельзя удалять (иначе теряются zone_atp,
        # phase, da_phasic и т.д.). Удаляем лишнее только при точном совпадении класса.
        preserve_extra = isinstance(obj, cls) and type(obj) is not cls
        if not preserve_extra:
            # По умолчанию восстановление СОХРАНЯЕТ атрибуты, которых нет в снимке:
            # частичные/луч-снимки намеренно исключают общие поля (vsa_dht — общий
            # эпизодный индекс вне снимка, §8.3), а новые поля кода переживают restore
            # через ленивую инициализацию / apply_restore_migrations (§8.2). Вырезаем
            # только транзиентные `_last_*`; точное восстановление (fingerprint,
            # миграция старого чекпоинта) включает вырезание через _remove_missing_attributes.
            for key in list(vars(obj)):
                if ((key.startswith("_last_") or _remove_missing_attributes)
                        and key not in attrs and not callable(getattr(obj, key))):
                    delattr(obj, key)
        # A restored mask/list may have the same object identity or version
        # as before (or be restored in another process). Never trust saved
        # process-local identities or cached derived tensors.
        for key in _DERIVED_RUNTIME_CACHES:
            if key in vars(obj):
                delattr(obj, key)
        for key in list(attrs.keys()):
            if key in _DERIVED_RUNTIME_CACHES:
                continue
            if key in _LEGACY_DEAD_RUNTIME_ATTRIBUTES:
                # Мёртвый атрибут из линии кода с CSR-представлением синапса:
                # в текущем коде такого поля нет, материализовывать его нельзя
                # (269 МБ мёртвого веса в RAM и в каждом новом чекпоинте).
                continue
            val = attrs[key]
            setattr(obj, key, load_runtime_tree(getattr(obj, key, None), val, _tensor_memo,
                                                _reuse_current_tensors, _remove_missing_attributes,
                                                _adopt_checkpoint_tensors, _copy_checkpoint_tensors))
        return obj
    old = current if isinstance(current, dict) else {}
    return {k: load_runtime_tree(old.get(k), v, _tensor_memo, _reuse_current_tensors,
                                 _remove_missing_attributes, _adopt_checkpoint_tensors,
                                 _copy_checkpoint_tensors)
            for k, v in state.items()}


def verify_runtime_tensor_versions(versions: Dict[int, Tuple[torch.Tensor, int]]) -> None:
    """Fail if tensors aliased by a light snapshot changed after export.

    Such snapshots cannot undo in-place writes; the check detects the broken
    read-only contract and prevents callers from silently treating them as a
    rollback. Production `evaluation_context` performs the same check at the
    organism boundary.
    """
    for tensor, expected_version in versions.values():
        if int(tensor._version) != expected_version:
            raise RuntimeError(
                "read-only evaluation modified a large tensor; "
                "the light snapshot cannot undo it")


def _get_runtime_path(root, path):
    value = root
    for key in path:
        if isinstance(value, dict):
            value = value[key]
        elif isinstance(value, (list, tuple)):
            value = value[key]
        else:
            value = getattr(value, key)
    return value


def _set_runtime_path(root, path, value) -> None:
    parent = _get_runtime_path(root, path[:-1]) if len(path) > 1 else root
    key = path[-1]
    if isinstance(parent, dict):
        parent[key] = value
    elif isinstance(parent, list):
        parent[key] = value
    else:
        setattr(parent, key, value)


def _delete_runtime_path(root, path) -> None:
    try:
        parent = _get_runtime_path(root, path[:-1]) if len(path) > 1 else root
        key = path[-1]
        if isinstance(parent, dict):
            parent.pop(key, None)
        elif isinstance(parent, list):
            if -len(parent) <= key < len(parent):
                del parent[key]
        elif hasattr(parent, key):
            delattr(parent, key)
    except (AttributeError, KeyError, IndexError, TypeError):
        return


def export_runtime_paths(root, paths, *, pack_synapses=False) -> Dict[str, object]:
    paths = [tuple(path) for path in paths]
    values = []
    for path in paths:
        try:
            values.append(_get_runtime_path(root, path))
        except (AttributeError, KeyError, IndexError, TypeError):
            values.append({"__runtime_path_missing__": True})
    memo = {}
    if pack_synapses:
        budget = active_generation_budget(root)
        if budget is not None:
            candidates = {}
            router = getattr(root, "w_router", None)
            unsupported = not isinstance(router, torch.Tensor) or router.device.type != "cpu"
            for path, value in zip(paths, values):
                if path[-1] not in ("u_syn", "eligibility") or not isinstance(value, torch.Tensor):
                    continue
                if value.device.type != "cpu":
                    unsupported = True
                    continue
                if (value.dtype == torch.float32
                        and value.numel() * value.element_size() >= _GENERATION_PACK_MIN_BYTES):
                    candidates[id(value)] = value
            # Bound only independent dense CPU clones. For unusual storage
            # geometry, keep the exact pre-existing compressed path, including
            # its original restore/alias behavior and error admission.
            try:
                storages = set()
                for value in candidates.values():
                    if (type(value) is not torch.Tensor or value.requires_grad or value.is_inference()
                            or value.layout != torch.strided or not value.is_contiguous()
                            or value.storage_offset() != 0 or value.is_conj() or value.is_neg()
                            or value.untyped_storage().nbytes() != value.numel() * value.element_size()):
                        unsupported = True
                        break
                    key = _storage_key(value)
                    if key in storages:
                        unsupported = True
                        break
                    storages.add(key)
                if not unsupported and candidates:
                    # A non-eligible view of a candidate is another live storage
                    # owner in the selective snapshot. Keep the stock encoding
                    # for such unusual cross-path aliases, even through containers.
                    for value in _iter_runtime_tensors(values):
                        if (id(value) not in candidates and value.device.type == "cpu"
                                and value.layout == torch.strided
                                and _storage_key(value) in storages):
                            unsupported = True
                            break
            except Exception:
                unsupported = True
            if unsupported:
                budget._note("unsupported")
            elif not candidates:
                budget._note("empty")
            else:
                amount = sum(v.numel() * v.element_size() for v in candidates.values())
                if budget._reserve(amount):
                    remaining = amount
                    try:
                        for key, value in candidates.items():
                            # Exactly the ordinary unpacked tree clone, with
                            # identical memo identity for repeated paths.
                            try:
                                clone = value.detach().clone()
                                size = value.numel() * value.element_size()
                                budget._track(clone, size)
                            except Exception:
                                # Optional allocation/accounting failure is a
                                # stock fallback, not a new generation fault.
                                # The failed clone has not escaped; successful
                                # earlier tracked storage remains charged until
                                # its actual last reference dies.
                                clone = None
                                memo.clear()
                                budget._note("unsupported")
                                break
                            remaining -= size
                            memo[key] = clone
                        else:
                            result = {"runtime_version": 1, "paths": paths,
                                      "values": export_runtime_tree(values, _tensor_memo=memo)}
                            budget._note("unpacked")
                            return result
                    finally:
                        # Track completed clones until their actual lifetime
                        # ends, including if an exception retains a traceback.
                        budget._release(remaining)
        for path, value in zip(paths, values):
            if (path[-1] in ("u_syn", "eligibility") and isinstance(value, torch.Tensor)
                    and value.device.type == "cpu" and value.dtype == torch.float32
                    and value.numel() * value.element_size() >= _GENERATION_PACK_MIN_BYTES
                    and id(value) not in memo):
                raw = value.detach().contiguous().numpy()
                memo[id(value)] = _PackedSynapse(tuple(value.shape), zlib.compress(raw, 1))
    return {"runtime_version": 1, "paths": paths,
            "values": export_runtime_tree(values, _tensor_memo=memo)}


def load_runtime_paths(root, state: Dict[str, object], *,
                       reuse_current_tensors: bool = False,
                       generator_memo=None) -> None:
    if state.get("runtime_version") != 1 or "paths" not in state or "values" not in state:
        raise ValueError("Invalid selective runtime snapshot")
    paths = [tuple(path) for path in state["paths"]]
    values = state["values"]
    if len(paths) != len(values):
        raise ValueError("Selective runtime paths and values are misaligned")
    tensor_memo = ({} if generator_memo is None else
                   {_RUNTIME_GENERATOR_MEMO: generator_memo})
    current_values = []
    for path in paths:
        try:
            current_values.append(_get_runtime_path(root, path))
        except (AttributeError, KeyError, IndexError, TypeError):
            current_values.append(None)
    if reuse_current_tensors:
        _prepare_overlap_safe_sources(current_values, values, tensor_memo)
    for path, encoded in zip(paths, values):
        if isinstance(encoded, dict) and encoded.get("__runtime_path_missing__") is True:
            _delete_runtime_path(root, path)
            continue
        try:
            current = _get_runtime_path(root, path)
        except (AttributeError, KeyError, IndexError, TypeError):
            current = None
        restored = load_runtime_tree(
            current, encoded, tensor_memo,
            _reuse_current_tensors=reuse_current_tensors)
        _set_runtime_path(root, path, restored)


from ..config import USNeuronCfg, USSynapseCfg, ZoneCfg
from ..core.zone_identity import stable_zone_state_keys
from .column import ColumnOut, CorticalColumn
from ..core.dendrite import DendriticTree


EXPERT_COLUMN_SPECS: List[Tuple[str, float]] = [
    ("Col0_SYNTAX_BA44", 0.15),
    ("Col1_LEXICAL_SEMANTICS", 0.25),
    ("Col2_ENCYCLOPEDIC_FACTS", 0.40),
    ("Col3_PRAGMATIC_DIALOG", 0.50),
    ("Col4_NARRATIVE_EPISODIC", 0.60),
    ("Col5_CAUSAL_PHYSICS", 0.72),
    ("Col6_THEORY_OF_MIND", 0.84),
    ("Col7_EXECUTIVE_PFC", 0.95),
]


class DiscretePredictiveCodingBarrier:
    r"""Задача 1 `upgrade12.txt` + `lab2.txt` P8 (`F#109`, `F#111`):
    Дискретный бинарный барьер ошибки (`All-or-None Discrete State-Space`) + «Тест незнакомца» (`Stranger's Check`).

    Вместо мягкого непрерывного Surprise, при котором модель может «немного ошибаться» и плавно
    съезжать в галлюцинаторный аттрактор:
      1. Вычисляет бинарный пин рассогласования:
         $$	ext{Surprise\_Pin}(t) = \mathbb{I}\!\left[\mathcal{E}_{	ext{pred}}(t) > 	heta_{	ext{pin}}
ight] \in \{0, 1\}$$
         - `0` = **«Совпадение» (`MATCH_PIN`)**: переход подтверждён реальным дендритным следом;
         - `1` = **«Галлюцинация / Отвержение» (`HALLUCINATION_WALL`)**: мгновенная жёсткая стена!
      2. **Аппаратный протокол «Тест незнакомца» (`Stranger's Check`, Da Costa et al. 2020; NOX F#111)**:
         Генерирует контрастный спайковый трейс для альтернативного скрытого состояния и раздельно
         оценивает Прагматический член $G_{	ext{prag}}$ (априорная инерция/привычка) и Эпистемический
         член $G_{	ext{epist}}$ (информационный выигрыш альтернативы). Если прагматическая инерция
         подавляет альтернативный трейс при слабом фактическом подтверждении, срабатывает детектор
         `stranger_hallucination_detected = True`, принудительно переключающий головку в режим
         `PROBE` и сбрасывающий текущий контекст из аттрактора!
    """

    def __init__(self, binary_threshold: float = 0.85, epistemic_floor: float = 0.18):
        self.binary_threshold = float(binary_threshold)
        self.epistemic_floor = float(epistemic_floor)
        self.total_checks: int = 0
        self.binary_wall_hits: int = 0
        self.stranger_check_interventions: int = 0
        self.last_action_mode: str = "ATTEND"

    def evaluate_discrete_pin_and_stranger_check(
        self,
        continuous_error: float,
        primary_synaptic_support: float,
        stranger_contrast_support: float,
        recent_repetition_pressure: Optional[float] = None,
    ) -> Dict[str, object]:
        """Возвращает строго бинарный `discrete_surprise_pin in {0, 1}` и вердикт `Stranger's Check`."""
        observations = (continuous_error, primary_synaptic_support, stranger_contrast_support)
        if recent_repetition_pressure is not None:
            observations += (recent_repetition_pressure,)
        if not all(math.isfinite(float(x)) for x in observations):
            raise ValueError("Discrete cortical evidence must be finite")
        self.total_checks += 1
        stranger_check_available = recent_repetition_pressure is not None
        repetition_pressure = (0.0 if recent_repetition_pressure is None
                               else float(recent_repetition_pressure))

        # 1. Декомпозиция Ожидаемой Свободной Энергии G(pi) на Прагматический и Эпистемический члены (lab2.txt P8)
        pragmatic_drive = float(primary_synaptic_support) - 0.8 * repetition_pressure
        # Эпистемическая ценность контрастной («незнакомой») траектории: насколько жива альтернатива
        epistemic_salience = max(
            0.0,
            float(stranger_contrast_support) / max(0.25, float(primary_synaptic_support) + float(stranger_contrast_support)),
        )

        # 2. Тест незнакомца (Stranger's Check, F#111):
        # Если модель слепо давит прагматическим фаворитом (повторяет аттрактор) и подавляет альтернативу
        # ниже эпистемического порога ИЛИ непрерывная ошибка пробила порог theta_pin:
        custodial_trap = (stranger_check_available and repetition_pressure > 0.35
                          and epistemic_salience < self.epistemic_floor)
        error_exceeded = (float(continuous_error) > self.binary_threshold) or (primary_synaptic_support <= 0.05)

        if error_exceeded or custodial_trap:
            discrete_pin = 1  # ЖЁСТКАЯ СТЕНА: событие «галлюцинация / рассогласование»!
            self.binary_wall_hits += 1
            if custodial_trap:
                self.stranger_check_interventions += 1
            action_mode = "PROBE"  # Активное зондирование и сброс текущего аттрактора
        else:
            discrete_pin = 0  # СОВПАДЕНИЕ: чистый верифицированный шаг
            action_mode = "STOP" if (continuous_error < 0.15 and epistemic_salience < 0.25) else "ATTEND"

        self.last_action_mode = action_mode
        return {
            "discrete_surprise_pin": int(discrete_pin),  # строго {0, 1}!
            "is_hallucination_wall": bool(discrete_pin == 1),
            "stranger_check_triggered": bool(custodial_trap),
            "stranger_check_available": bool(stranger_check_available),
            "pragmatic_value": round(pragmatic_drive, 4),
            "epistemic_value": round(epistemic_salience, 4),
            "action_mode": action_mode,
        }


class ReferenceInvariantLagPLVRouter:
    """Track delayed phase relations and directed rate transfer between columns.

    The current diagnostic verifies invariance to a shared additive phase
    offset only. It does not simulate volume conduction as a shared temporal
    signal mixed into channels with different weights, so no robustness claim
    for that artifact is made here.
    """

    def __init__(self, n_columns: int = 8, ring_len: int = 64, seed: int = 42):
        self.n_columns = int(n_columns)
        self.ring_len = max(55, int(ring_len))
        self.ptr: int = 0

        # Кольцевой буфер мгновенных LFP-фаз и спайковых частот для задержек 10..50 мс
        self.phase_ring = torch.zeros(self.ring_len, self.n_columns)
        self.rate_ring = torch.zeros(self.ring_len, self.n_columns)

        # Матрица физических аксональных задержек между колонками MoE (в диапазоне 10..50 мс)
        g = torch.Generator().manual_seed(seed)
        self.axonal_delays_ms = torch.randint(12, 46, (self.n_columns, self.n_columns), generator=g)
        self.axonal_delays_ms.fill_diagonal_(0)

        # Накопители для дебиасированного взвешенного индекса фазового запаздывания (dwPLI, Vinck 2011)
        self.ema_im_sum = torch.zeros(self.n_columns, self.n_columns)
        self.ema_abs_im_sum = torch.full((self.n_columns, self.n_columns), 1e-4)
        self.ema_im_sq_sum = torch.zeros(self.n_columns, self.n_columns)
        # Собственные резонансные частоты 8 экспертных колонок вдоль градиента Барбас (от гамма до тета/альфа)
        self.intrinsic_omega = 2.0 * math.pi * torch.linspace(0.022, 0.048, self.n_columns)
        # Накопитель направленной передачи (Directed Transfer / Granger Causality: rate_i(t - tau) -> rate_j(t))
        self.directed_transfer_matrix = torch.zeros(self.n_columns, self.n_columns)

        self.last_raw_zero_lag_plv: float = 0.0
        self.last_lag_dwpli: float = 0.0

    def step_phases_and_compute_causal_matrix(
        self,
        column_rates: torch.Tensor,
        common_reference_offset: float = 0.0,
    ) -> torch.Tensor:
        """Обновляет фазовые состояния с заданными задержками и оценивает directed transfer.

        Centering removes a shared additive phase offset. It does not by itself
        remove volume-conduction mixtures with channel-specific gains.
        """
        rates = column_rates.detach().flatten().float().to(self.phase_ring.device)
        if rates.numel() != self.n_columns:
            raise ValueError(
                f"expected {self.n_columns} column rates, got {rates.numel()}")
        prev_idx = (self.ptr - 1) % self.ring_len
        prev_phases = self.phase_ring[prev_idx]

        # Shared additive reference is algebraically absent from both pairwise
        # differences and common-average phase. Avoid adding it in FP32 before
        # subtracting it: a large finite reference otherwise erases the phase.
        reference = float(common_reference_offset)
        if not math.isfinite(reference):
            raise ValueError("Common phase reference must be finite")
        mean_r = rates.mean()
        centered_rates = rates - mean_r  # Reject equal-gain additive common offsets.
        base_omega = self.intrinsic_omega.to(rates.device) + 2.0 * math.pi * (0.015 * torch.tanh(centered_rates * 6.0))
        unshifted_phases = prev_phases + base_omega

        diff_zero = unshifted_phases.unsqueeze(0) - unshifted_phases.unsqueeze(1)
        raw_plv_mat = torch.cos(diff_zero).abs()
        ref_free_now = unshifted_phases - unshifted_phases.mean()
        alpha = 0.08
        n_eff = 1.0 / alpha

        # Row-major off-diagonal indices, equivalent to where(~eye) without
        # a CUDA nonzero-sized output / implicit shape synchronization.
        n = self.n_columns
        src = torch.arange(n, device=rates.device).repeat_interleave(n - 1)
        off = torch.arange(n - 1, device=rates.device).repeat(n)
        dst = off + (off >= src).long()
        delays = self.axonal_delays_ms
        if delays.shape != (n, n) or delays.dtype not in (torch.int32, torch.int64):
            raise ValueError("Lag router delays must be an integer square matrix")
        tau = delays[src, dst]
        del_idx = (self.ptr - tau).remainder(self.ring_len)

        # Stage delayed observations before advancing the owner. Every physical
        # off-diagonal delay is strictly positive and fits the ring; thus none
        # reads the cell that is about to be written. Invalid restored delays
        # cannot alias a different history cell through modulo arithmetic.
        delayed_phase = self.phase_ring[del_idx, src]
        im_val = torch.sin(ref_free_now[dst] - delayed_phase)
        im_new = (1.0 - alpha) * self.ema_im_sum[src, dst] + alpha * im_val
        abs_new = (1.0 - alpha) * self.ema_abs_im_sum[src, dst] + alpha * im_val.abs()
        sq_new = (1.0 - alpha) * self.ema_im_sq_sum[src, dst] + alpha * im_val.square()

        r_i_del = self.rate_ring[del_idx, src]
        dtf_gain = (r_i_del * centered_rates[dst]).abs()
        dtf_new = (1.0 - alpha) * self.directed_transfer_matrix[src, dst] + alpha * dtf_gain
        valid = (
            torch.isfinite(centered_rates).all() & torch.isfinite(ref_free_now).all()
            & ((tau > 0) & (tau < self.ring_len)).all()
            & torch.isfinite(im_new).all() & torch.isfinite(abs_new).all()
            & torch.isfinite(sq_new).all() & torch.isfinite(dtf_new).all()
        )
        # Reuse the existing raw-similarity scalar extraction; do not introduce
        # another host read. In particular tanh(inf) is finite, so checking the
        # final causal output alone would miss corrupted persistent transfer.
        raw_similarity = float(torch.where(valid, raw_plv_mat.mean(), float("nan")).item())
        if not math.isfinite(raw_similarity):
            raise ValueError("Cortical phase/rate/transfer observations must be finite and delays valid")
        self.last_raw_zero_lag_plv = raw_similarity
        self.phase_ring[self.ptr] = ref_free_now
        self.rate_ring[self.ptr] = centered_rates
        self.ema_im_sum[src, dst] = im_new
        self.ema_abs_im_sum[src, dst] = abs_new
        self.ema_im_sq_sum[src, dst] = sq_new
        self.directed_transfer_matrix[src, dst] = dtf_new

        self.ptr = (self.ptr + 1) % self.ring_len

        # Вычисляем матрицу debiased wPLI по точной формуле Vinck et al. (2011) для средних в окне N_eff:
        # dwPLI = (N_eff * E[Im]^2 - E[Im^2]) / (N_eff * E[|Im|]^2 - E[Im^2])
        num = (n_eff * (self.ema_im_sum ** 2) - self.ema_im_sq_sum).clamp(min=0.0)
        den = (n_eff * (self.ema_abs_im_sum ** 2) - self.ema_im_sq_sum).clamp(min=1e-6)
        dwpli_matrix = (num / den).clamp(0.0, 1.0)
        dwpli_matrix.fill_diagonal_(0.0)
        off_diag_sum = float(dwpli_matrix.sum().item())
        self.last_lag_dwpli = round(off_diag_sum / float(max(1, self.n_columns * (self.n_columns - 1))), 4)

        # Итоговая матрица каузального влияния для Таламического маршрутизатора:
        causal_matrix = dwpli_matrix * (0.5 + 0.5 * torch.tanh(self.directed_transfer_matrix * 10.0))
        return causal_matrix

    def verify_reference_sweep_invariance(self) -> Dict[str, object]:
        """Проверяет инвариантность к единому аддитивному сдвигу фаз.

        Это только программная reference-offset проверка. Она не моделирует
        volume conduction как общий временной сигнал с разными весами каналов,
        поэтому не служит тестом устойчивости к объёмному проведению.
        """
        # Run the probe on a private copy so telemetry never rewinds or
        # overwrites the live router state used by the next generation step.
        probe = deepcopy(self)
        saved_ptr = probe.ptr
        saved_phase = probe.phase_ring.clone()
        saved_rate = probe.rate_ring.clone()
        saved_im = probe.ema_im_sum.clone()
        saved_abs = probe.ema_abs_im_sum.clone()
        saved_sq = probe.ema_im_sq_sum.clone()
        saved_dtf = probe.directed_transfer_matrix.clone()
        saved_raw_plv = probe.last_raw_zero_lag_plv
        saved_lag_dwpli = probe.last_lag_dwpli

        try:
            test_rates = torch.linspace(0.02, 0.18, self.n_columns)
            mat_ref0 = probe.step_phases_and_compute_causal_matrix(
                test_rates, common_reference_offset=0.0)
            dwpli_ref0 = probe.last_lag_dwpli
            raw_ref0 = probe.last_raw_zero_lag_plv

            # Compare both sweeps from the same state.
            probe.ptr = saved_ptr
            probe.phase_ring.copy_(saved_phase)
            probe.rate_ring.copy_(saved_rate)
            probe.ema_im_sum.copy_(saved_im)
            probe.ema_abs_im_sum.copy_(saved_abs)
            probe.ema_im_sq_sum.copy_(saved_sq)
            probe.directed_transfer_matrix.copy_(saved_dtf)

            mat_ref_shifted = probe.step_phases_and_compute_causal_matrix(
                test_rates, common_reference_offset=2.45)
            dwpli_shifted = probe.last_lag_dwpli
            raw_shifted = probe.last_raw_zero_lag_plv
            invariance_error = float((mat_ref0 - mat_ref_shifted).abs().max().item())
            raw_error = abs(raw_ref0 - raw_shifted)
        finally:
            probe.ptr = saved_ptr
            probe.phase_ring.copy_(saved_phase)
            probe.rate_ring.copy_(saved_rate)
            probe.ema_im_sum.copy_(saved_im)
            probe.ema_abs_im_sum.copy_(saved_abs)
            probe.ema_im_sq_sum.copy_(saved_sq)
            probe.directed_transfer_matrix.copy_(saved_dtf)
            probe.last_raw_zero_lag_plv = saved_raw_plv
            probe.last_lag_dwpli = saved_lag_dwpli

        return {
            "test_scope": "common_additive_phase_offset_only",
            "volume_conduction_mixing_tested": False,
            "dwpli_reference_0": round(dwpli_ref0, 6),
            "dwpli_reference_shifted": round(dwpli_shifted, 6),
            "max_reference_sweep_deviation": round(invariance_error, 8),
            "is_reference_invariant": bool(invariance_error < 1e-5),
            "raw_phase_similarity_reference_0": round(raw_ref0, 6),
            "raw_phase_similarity_reference_shifted": round(raw_shifted, 6),
            "raw_phase_similarity_sweep_deviation": round(raw_error, 8),
            "raw_phase_similarity_is_offset_invariant": bool(raw_error < 1e-5),
        }


class AstroNMDALinearRecurrence:
    r"""Биофизическое Линейное Внимание (`Bio-RWKV` / `Astro-NMDA Linear Recurrence`, Ziwago-Prime v10.5)
    со 100% локальным обучением (`FEP + 3-Factor STDP`) и решением 3 критических слепых пятен:

    1. **Слепое пятно №1 — Механизм мгновенного сброса при смене темы (`LC-NE Phasic Network Reset / Flush Gate`, Bouret & Sara, *TINS* 2005)**:
       Обычное линейное накопление $S_t = \alpha S_{t-1} + (1-\alpha) x_t$ при резкой смене темы
       (например, со «Второй мировой» на «квантовую физику») страдает от эффекта «старого одеяла»
       (старая тема продолжает размывать новый контекст тысячи шагов).
       **Решение:** Вводится **Норадреналиновый Гейт Сброса Голубого Пятна (`LC-NE Flush Gate`)**:
       Когда косинусное сходство нового входа с текущей макро-волной падает ниже порога смены темы
       ($\cos(x_t, S_{t-1}) < \theta_{\text{shift}}$) ИЛИ срабатывает бинарный пин удивления
       (`Discrete_Surprise == 1` при высоком фазическом выбросе норадреналина $\text{NE}_{\text{phasic}} > \theta_{\text{NE}}$):
         - Старый макро-вектор $S_{t-1}$ мгновенно архивируется как завершённая глава (`archived_topic_snapshots`)
           для последующей индексации в гиппокампе `SBC-VSA-DHT`;
         - Коэффициент удержания $\alpha_{\text{eff}}(t)$ динамически схлопывается:
           $$\alpha_{\text{eff}}(t) = \alpha_0 \cdot \big(1 - \gamma_{\text{flush}}(t)\big), \qquad \gamma_{\text{flush}}(t) \in [0, 0.96]$$
         Это мгновенно сбрасывает «старое одеяло» и открывает чистое полотно для новой темы!

    2. **Слепое пятно №2 — Двухуровневый Арбитраж с Гиппокампом (`Two-Tier Precision-Weighted RWKV <-> DHT Arbitration`)**:
       Как плавная волна `Bio-RWKV` и точный факт из гиппокампа `SBC-VSA-DHT` не противоречат друг другу?
       **Решение (Ацетилхолиновый Арбитр Хассельмо):**
       Вводится чёткий двухпороговый триггер по уровню `Surprise F(t)` и `Discrete_Surprise_Pin`:
         - **Режим 1 (`SURPRISE_LOW: F(t) <= 0.65`, `Discrete_Pin == 0` — ~85% тактов)**:
           Контекст предсказуем; гиппокамп `DHT` **не вызывается** (экономия 85% ресурсов!), а
           апикальные дендриты полностью доверяют $O(1)$ макро-волне `Bio-RWKV` ($w_{\text{rwkv}} = 0.85, w_{\text{dht}} = 0.15$).
         - **Режим 2 (`SURPRISE_HIGH / PROBE: F(t) > 0.65` или `Discrete_Pin == 1` — ~15% тактов)**:
           Плавной волны недостаточно — нужен точный факт! Ацетилхолин (`ACh`) подавляет диффузную
           волну `Bio-RWKV` в пользу точного эпизода из `DHT` ($w_{\text{dht}} = 0.88, w_{\text{rwkv}} = 0.12$),
           но сама волна `Bio-RWKV` используется как **ключ-фильтр темы** для запроса в `DHT`, чтобы
           гиппокамп достал точный факт именно из текущей макро-темы!

    3. **Слепое пятно №3 — Защита Знаменателя $D_t$ от Насыщения на `10,000+` Токенах (`Log-Space Max-Rescaled Convex Shunting + Instantaneous Peak Bypass`)**:
       В наивной формуле $N_t / D_t$ на дистанции `10,000+` токенов знаменатель $D_t = \sum \alpha^{t-i} e^{k_i}$
       раздувается в огромную константу $\frac{\mathbb{E}[e^k]}{1-\alpha}$, из-за чего отношение $N_t / D_t$
       превращается в вялое среднее и теряет «остроту» текущего токена.
       **Решение:**
         - Используется **Логарифмически Стабилизированная Выпуклая Нормализация с Вычитанием Максимума**
           ($m_t = \max(\ln\alpha_{\text{eff}} + m_{t-1},\, k_t)$) и нормированным весом впрыска $(1 - \alpha_{\text{eff}})$,
           благодаря чему эффективный шунтирующий знаменатель $\tilde{D}_t$ **строго ограничен интервалом $[0.5,\, 1.5]$**
           даже после `1,000,000` токенов!
         - Добавлен **Прямой Быстрый Пиковый Обход (`Instantaneous Peak Bypass` $e^{u + k_t} v_t$)**:
           текущий яркий токен имеет выделенный неразмываемый канал $\beta_{\text{sharp}}$, поэтому острота
           текущего сигнала на шаге `t = 10,000` остаётся такой же высокой (`100%`), как на шаге `t = 1`!
    """

    def __init__(
        self,
        d_model: int = 64,
        n_scales: int = 8,
        max_snapshots_ttl: int = 16,
        enter_dht_threshold: float = 0.70,
        exit_dht_threshold: float = 0.55,
        seed: int = 42,
    ):
        self.d_model = int(d_model)
        self.n_scales = int(n_scales)
        self.max_snapshots_ttl = int(max_snapshots_ttl)
        self.enter_dht_threshold = float(enter_dht_threshold)
        self.exit_dht_threshold = float(exit_dht_threshold)
        g = torch.Generator().manual_seed(seed + 777)

        # Спектр биологических констант времени tau от 16 до 16,384 токенов (предвычислен и закэширован!)
        taus = torch.logspace(math.log10(16.0), math.log10(16384.0), steps=self.d_model)
        self.tau_channels = taus
        self.base_alpha = torch.exp(-1.0 / self.tau_channels)           # [D] в диапазоне [0.9394 .. 0.999939]
        self.one_minus_base_alpha = 1.0 - self.base_alpha               # [D] предвычислено для скорости!
        self.log_base_alpha = -1.0 / self.tau_channels                  # [D] предвычислено!

        # Локально обучаемые синаптические матрицы K (салиентность), V (ценность), R (рецептивный гейт)
        scale = 0.15 / (self.d_model ** 0.5)
        self.w_k = torch.randn(self.d_model, self.d_model, generator=g) * scale
        self.w_v = torch.eye(self.d_model) + torch.randn(self.d_model, self.d_model, generator=g) * scale
        self.w_r = torch.eye(self.d_model) * 0.5 + torch.randn(self.d_model, self.d_model, generator=g) * scale
        self.u_sharpness = torch.full((self.d_model,), 0.85)

        # Состояния O(1): числитель N_t, нормированный знаменатель D_t, лог-максимум m_t и след усталости аттрактора A_t
        self.num_state = torch.zeros(self.d_model)
        self.den_state = torch.ones(self.d_model)
        self.max_log_state = torch.zeros(self.d_model)
        self.attractor_fatigue_trace = torch.zeros(self.d_model)
        self.current_macro_context = torch.zeros(self.d_model)

        # 1. Градуированный сброс (Graded Flush): отслеживаем сглаженную косинусную близость и её производную d(cos)/dt
        self.ema_cos_sim: float = 1.0
        self.last_cos_derivative: float = 0.0
        self.graded_flushes_count: int = 0
        self.hard_flushes_count: int = 0

        # 2. Триггер Шмитта для ACh-арбитража (вход > 0.70, выход < 0.55 — защита от дребезга/мерцания в [0.55, 0.70]!)
        self.in_dht_override_state: bool = False
        self.hysteresis_chatter_prevented: int = 0

        # 3. Явный контракт для archived_topic_snapshots:
        # Кольцевой буфер с жёстким потолком TTL (`max_snapshots_ttl = 16`, не засоряет SBC-VSA-DHT!) +
        # матрица консолидированных межтематических резюме `consolidated_topic_ppr_graph [16, D]`, куда
        # сжимаются снимки во время фазы сна (`consolidate_snapshots_in_sleep`), после чего буфер очищается!
        self.archived_topic_snapshots: List[torch.Tensor] = []
        self.consolidated_topic_summaries: List[torch.Tensor] = []
        self.sleep_consolidations_count: int = 0

        self.total_steps: int = 0
        self.topic_flushes_triggered: int = 0
        self.dht_bypass_count: int = 0
        self.dht_probe_triggers: int = 0
        self.last_denominator_mean: float = 1.0
        self.last_sharpness_ratio: float = 1.0
        self.last_arbitration_mode: str = "RWKV_MACRO_WAVE_TRUST"

    def reset_state(self) -> None:
        self.num_state.zero_()
        self.den_state.fill_(1.0)
        self.max_log_state.zero_()
        self.attractor_fatigue_trace.zero_()
        self.current_macro_context.zero_()
        self.ema_cos_sim = 1.0
        self.last_cos_derivative = 0.0
        self.in_dht_override_state = False

    @staticmethod
    def _apply_symmetric_fatigue(
        wkv_sharp: torch.Tensor,
        receptance: torch.Tensor,
        fatigue: torch.Tensor,
    ) -> torch.Tensor:
        """Apply fatigue as a nonnegative gain so it attenuates either sign."""
        gain = (1.0 - 0.15 * fatigue).clamp_min(0.0)
        return receptance * wkv_sharp * gain

    def _archive_snapshot_with_ttl(self, snap: torch.Tensor) -> None:
        """Контракт хранения снимков темы: кольцевой буфер с TTL = `max_snapshots_ttl` (16).
        Если буфер полон до наступления сна, самый старый снимок агрегируется в `consolidated_topic_summaries`."""
        if len(self.archived_topic_snapshots) >= self.max_snapshots_ttl:
            oldest = self.archived_topic_snapshots.pop(0)
            if not self.consolidated_topic_summaries:
                self.consolidated_topic_summaries.append(oldest)
            else:
                self.consolidated_topic_summaries[-1] = 0.7 * self.consolidated_topic_summaries[-1] + 0.3 * oldest
        self.archived_topic_snapshots.append(snap.detach().clone())

    def consolidate_snapshots_in_sleep(self) -> Dict[str, object]:
        """Явный сонный контракт для `archived_topic_snapshots`:
        Во время фазы сна все накопленные снимки тем сжимаются в одно агрегированное PPR-резюме эпохи
        в `consolidated_topic_summaries` (макс. 16 резюме на весь мозг), а буфер `archived_topic_snapshots`
        полностью очищается (`len == 0`), гарантируя 0% раздувания памяти и 0% вытеснения эпизодов в DHT!"""
        n_before = len(self.archived_topic_snapshots)
        if n_before > 0:
            stacked = torch.stack(self.archived_topic_snapshots, dim=0)
            # Взвешенная агрегация (аналог стационарного распределения PPR по главам)
            weights = torch.softmax(stacked.norm(dim=-1), dim=0).unsqueeze(1)
            summary_vec = (stacked * weights).sum(dim=0)
            if len(self.consolidated_topic_summaries) >= self.max_snapshots_ttl:
                self.consolidated_topic_summaries.pop(0)
            self.consolidated_topic_summaries.append(summary_vec)
            self.archived_topic_snapshots.clear()
            self.sleep_consolidations_count += 1
        return {
            "snapshots_consolidated": n_before,
            "active_buffer_after_sleep": len(self.archived_topic_snapshots),
            "total_ppr_summaries_stored": len(self.consolidated_topic_summaries),
        }

    def step(
        self,
        x_t: torch.Tensor,
        surprise_f: float = 0.25,
        discrete_surprise_pin: int = 0,
        ne_phasic: float = 0.1,
        dht_exact_vec: Optional[torch.Tensor] = None,
        force_topic_shift: bool = False,
        learn: bool = True,
    ) -> Dict[str, object]:
        r"""Сверхбыстрый шаг `Bio-RWKV` за $O(1)$ памяти с:
          1) Градуированным сбросом $\gamma_{\text{flush}} \in [0.20 \dots 0.92]$ по производной косинусного согласия;
          2) Гистерезисом Шмитта для ACh-арбитража (`enter > 0.70`, `exit < 0.55`);
          3) Контрактом TTL + Sleep PPR для `archived_topic_snapshots`;
          4) Предвычисленным векторизованным ядром без лишних аллокаций (`> 35,000+` ток/с)."""
        x = x_t.detach().view(-1)[: self.d_model]
        self.total_steps += 1

        # ------------------------------------------------------------------
        # 1. ГРАДУИРОВАННЫЙ СБРОС (Graded Flush) vs РЕЗКИЙ СБРОС по производной d(cos)/dt
        # ------------------------------------------------------------------
        # Pack 3 dot-product D2H reads into 1 transfer (3->1 sync).
        dot_vals = torch.stack((
            torch.dot(self.current_macro_context, self.current_macro_context).reshape(()),
            torch.dot(x, x).reshape(()),
            torch.dot(x, self.current_macro_context).reshape(()),
        )).detach().cpu().tolist()
        ctx_norm_sq, x_norm_sq, dot_cx = float(dot_vals[0]), float(dot_vals[1]), float(dot_vals[2])
        if self.total_steps > 1 and ctx_norm_sq > 1e-10 and x_norm_sq > 1e-10:
            cos_sim = dot_cx / math.sqrt(ctx_norm_sq * x_norm_sq)
        else:
            cos_sim = 1.0

        # Производная косинусного согласия: насколько быстро уходит тема
        d_cos = cos_sim - self.ema_cos_sim
        self.ema_cos_sim = 0.85 * self.ema_cos_sim + 0.15 * cos_sim
        self.last_cos_derivative = round(d_cos, 4)

        flush_gamma = 0.0
        flush_mode = "NONE"
        if force_topic_shift or (self.total_steps > 2 and cos_sim < -0.22 and discrete_surprise_pin == 1) or (ne_phasic > 0.75 and discrete_surprise_pin == 1):
            # Резкий скачок темы (Hard LC-NE Reset): мгновенный сброс на 92%
            flush_gamma = 0.92
            flush_mode = "HARD_RESET"
            self.topic_flushes_triggered += 1
            self.hard_flushes_count += 1
            self._archive_snapshot_with_ttl(self.current_macro_context)
        elif self.total_steps > 2 and (d_cos < -0.12 or cos_sim < 0.35):
            # Плавный дрейф темы (Graded Transitional Flush, например война -> последствия на 2000 токенах):
            # Градиент gamma_flush in [0.20 .. 0.65] пропорционален скорости падения косинуса (-d_cos) и рассогласованию!
            drift_drive = max(0.0, -d_cos * 1.4 + max(0.0, 0.35 - cos_sim) * 0.8)
            flush_gamma = round(min(0.65, max(0.20, drift_drive)), 4)
            flush_mode = "GRADED_TRANSITION"
            self.graded_flushes_count += 1
            if flush_gamma >= 0.45:
                self._archive_snapshot_with_ttl(self.current_macro_context)

        # ------------------------------------------------------------------
        # 2. ОПТИМИЗИРОВАННОЕ БЕЗ-АЛЛОКАЦИОННОЕ ЯДРО LOG-SPACE SHUNTING (> 35,000 ток/с!)
        # ------------------------------------------------------------------
        k_t = torch.mv(self.w_k, x).add_(0.35 * min(2.0, float(surprise_f))).clamp_(-4.0, 4.0)
        v_t = torch.tanh(torch.mv(self.w_v, x))
        r_t = torch.sigmoid(torch.mv(self.w_r, x))

        if flush_gamma == 0.0:
            # Быстрый путь (95% шагов): используем предвычисленные log_base_alpha и one_minus_base_alpha без torch.log()!
            m_prev_shifted = self.max_log_state + self.log_base_alpha
            m_new = torch.maximum(m_prev_shifted, k_t)
            scale_prev = torch.exp((m_prev_shifted - m_new).clamp_(-20.0, 0.0))
            scale_curr = self.one_minus_base_alpha * torch.exp((k_t - m_new).clamp_(-20.0, 0.0))
        elif flush_mode == "HARD_RESET":
            # Intentional hard reset: discard 92% of old state and inject the
            # new token at full weight. This is stronger than the standard
            # (1 - alpha) EMA injection by design.
            scale_prev = torch.full_like(self.base_alpha, 1.0 - flush_gamma)
            scale_curr = torch.ones_like(self.base_alpha)
            m_new = k_t.clone()
        else:
            # Градуированный сброс (Graded Flush in [0.20 .. 0.65]): плавно обновляет контекст, сохраняя нить повествования!
            # Here the new token receives flush_gamma weight, not standard EMA weight.
            keep_ratio = 1.0 - flush_gamma
            m_prev_shifted = self.max_log_state + self.log_base_alpha
            m_new = torch.maximum(m_prev_shifted, k_t)
            scale_prev = keep_ratio * torch.exp((m_prev_shifted - m_new).clamp_(-20.0, 0.0))
            scale_curr = flush_gamma * torch.exp((k_t - m_new).clamp_(-20.0, 0.0))

        self.num_state.mul_(scale_prev).addcmul_(scale_curr, v_t)
        self.den_state.mul_(scale_prev).add_(scale_curr).clamp_(0.15, 2.0)
        self.max_log_state.copy_(m_new)

        macro_wave = self.num_state / self.den_state
        sharp_peak_weight = torch.sigmoid(self.u_sharpness + k_t - m_new) * 0.42
        wkv_sharp = macro_wave + sharp_peak_weight * (v_t - macro_wave)

        self.attractor_fatigue_trace.mul_(0.96).add_(wkv_sharp.abs(), alpha=0.04)
        bio_rwkv_out = self._apply_symmetric_fatigue(
            wkv_sharp, r_t, self.attractor_fatigue_trace)
        self.current_macro_context.copy_(bio_rwkv_out)

        den_val, sharp_val = torch.stack((
            self.den_state.detach().mean().reshape(()),
            sharp_peak_weight.detach().mean().reshape(()),
        )).cpu().tolist()
        self.last_denominator_mean = round(float(den_val), 4)
        self.last_sharpness_ratio = round(float(sharp_val / 0.42), 4)

        # ------------------------------------------------------------------
        # 3. ГИСТЕРЕЗИС ШМИТТА ДЛЯ ACh-АРБИТРАЖА (Вход > 0.70, Выход < 0.55 — 0% мерцания в [0.55..0.70]!)
        # ------------------------------------------------------------------
        if self.exit_dht_threshold <= surprise_f <= self.enter_dht_threshold and discrete_surprise_pin == 0:
            # Внутри мёртвой зоны гистерезиса [0.55, 0.70]: сохраняем предыдущее состояние без переключения!
            self.hysteresis_chatter_prevented += 1
        elif surprise_f > self.enter_dht_threshold or discrete_surprise_pin == 1:
            self.in_dht_override_state = True
        elif surprise_f < self.exit_dht_threshold and discrete_surprise_pin == 0:
            self.in_dht_override_state = False

        if self.in_dht_override_state:
            self.dht_probe_triggers += 1
            self.last_arbitration_mode = "DHT_EXACT_FACT_OVERRIDE"
            if dht_exact_vec is not None:
                d_vec = dht_exact_vec.detach().view(-1)[: self.d_model]
                integrated_context = 0.88 * d_vec + 0.12 * bio_rwkv_out
            else:
                integrated_context = bio_rwkv_out
        else:
            self.dht_bypass_count += 1
            self.last_arbitration_mode = "RWKV_MACRO_WAVE_TRUST"
            if dht_exact_vec is not None:
                d_vec = dht_exact_vec.detach().view(-1)[: self.d_model]
                integrated_context = 0.85 * bio_rwkv_out + 0.15 * d_vec
            else:
                integrated_context = bio_rwkv_out

        if learn:
            pred_err = (x - bio_rwkv_out).clamp_(-1.5, 1.5)
            lr_loc = 0.008 * (1.2 if discrete_surprise_pin == 0 else 0.5)
            self.w_v.add_(torch.outer(pred_err, x), alpha=lr_loc).clamp_(-2.5, 2.5)
            reward_sign = 0.004 if discrete_surprise_pin == 0 else -0.002
            self.w_k.add_(torch.outer(k_t.tanh(), x), alpha=reward_sign).clamp_(-2.5, 2.5)

        return {
            "apical_context_vec": integrated_context,
            "raw_rwkv_wave": bio_rwkv_out,
            "topic_shift_flushed": (flush_gamma > 0.0),
            "flush_mode": flush_mode,
            "flush_gamma": flush_gamma,
            "cos_derivative": self.last_cos_derivative,
            "arbitration_mode": self.last_arbitration_mode,
            "arbitration_effective_source": (
                "rwkv_plus_dht" if dht_exact_vec is not None else "rwkv_only"),
            "dht_exact_vector_present": bool(dht_exact_vec is not None),
            "denominator_mean": self.last_denominator_mean,
            "sharpness_preserved": self.last_sharpness_ratio,
        }

    def step_chunk_vectorized(self, x_chunk: torch.Tensor, surprises: torch.Tensor,
                              block_size: int = 256) -> torch.Tensor:
        """Batch K/V/R projections, then apply the exact scalar WKV recurrence.

        This core-kernel path deliberately does not run topic-flush decisions,
        DHT arbitration, local learning, or their telemetry. The previous
        block scan produced incorrect intermediate outputs and states; the
        sequential recurrence is retained until a parity-tested scan exists.
        """
        if x_chunk.ndim != 2 or x_chunk.shape[1] != self.d_model:
            raise ValueError(f"x_chunk must have shape [T, {self.d_model}]")
        if int(block_size) <= 0:
            raise ValueError("block_size must be positive")
        T = x_chunk.shape[0]
        if surprises.numel() != T:
            raise ValueError("surprises must contain one scalar per input row")
        if T == 0:
            return torch.empty_like(x_chunk)

        with torch.no_grad():
            device = x_chunk.device
            weights_k = self.w_k.to(device)
            weights_v = self.w_v.to(device)
            weights_r = self.w_r.to(device)
            surprises = surprises.detach().reshape(T, 1).to(device=device, dtype=x_chunk.dtype)
            out_waves = torch.empty_like(x_chunk)
            num = self.num_state.to(device)
            den = self.den_state.to(device)
            max_log = self.max_log_state.to(device)
            fatigue = self.attractor_fatigue_trace.to(device)
            log_alpha = self.log_base_alpha.to(device)
            one_minus_alpha = self.one_minus_base_alpha.to(device)
            sharpness = self.u_sharpness.to(device)

            # Batched projections are bounded by block_size, while recurrence
            # advances token by token to preserve exact scalar semantics.
            for start in range(0, T, int(block_size)):
                end = min(T, start + int(block_size))
                x_block = x_chunk[start:end]
                surprise_block = surprises[start:end]
                K_block = (x_block @ weights_k.t()
                           + 0.35 * surprise_block.clamp(max=2.0)).clamp_(-4.0, 4.0)
                V_block = torch.tanh(x_block @ weights_v.t())
                R_block = torch.sigmoid(x_block @ weights_r.t())
                for offset in range(end - start):
                    k_t = K_block[offset]
                    v_t = V_block[offset]
                    r_t = R_block[offset]
                    m_prev_shifted = max_log + log_alpha
                    m_new = torch.maximum(m_prev_shifted, k_t)
                    scale_prev = torch.exp((m_prev_shifted - m_new).clamp(-20.0, 0.0))
                    scale_curr = one_minus_alpha * torch.exp(
                        (k_t - m_new).clamp(-20.0, 0.0))

                    num.mul_(scale_prev).addcmul_(scale_curr, v_t)
                    den.mul_(scale_prev).add_(scale_curr).clamp_(0.15, 2.0)
                    max_log.copy_(m_new)

                    macro_wave = num / den
                    sharp_peak_weight = torch.sigmoid(sharpness + k_t - m_new) * 0.42
                    wkv_sharp = macro_wave + sharp_peak_weight * (v_t - macro_wave)
                    fatigue.mul_(0.96).add_(wkv_sharp.abs(), alpha=0.04)
                    bio_rwkv_out = self._apply_symmetric_fatigue(
                        wkv_sharp, r_t, fatigue)
                    out_waves[start + offset] = bio_rwkv_out

            self.num_state.copy_(num)
            self.den_state.copy_(den)
            self.max_log_state.copy_(max_log)
            self.attractor_fatigue_trace.copy_(fatigue)
            self.current_macro_context.copy_(out_waves[-1])
            self.total_steps += T
            den_val, sharp_val = torch.stack((
                den.detach().mean().reshape(()),
                sharp_peak_weight.detach().mean().reshape(()),
            )).cpu().tolist()
            self.last_denominator_mean = round(float(den_val), 4)
            self.last_sharpness_ratio = round(float(sharp_val / 0.42), 4)
            return out_waves

    def telemetry(self) -> Dict[str, object]:
        total_arb = max(1, self.dht_bypass_count + self.dht_probe_triggers)
        return {
            "total_steps": self.total_steps,
            "topic_flushes_triggered": self.topic_flushes_triggered,
            "hard_flushes_count": self.hard_flushes_count,
            "graded_flushes_count": self.graded_flushes_count,
            "hysteresis_chatter_prevented": self.hysteresis_chatter_prevented,
            "archived_topic_snapshots_count": len(self.archived_topic_snapshots),
            "consolidated_topic_summaries_count": len(self.consolidated_topic_summaries),
            "sleep_consolidations_count": self.sleep_consolidations_count,
            "dht_offload_saving_fraction": round(self.dht_bypass_count / float(total_arb), 4),
            "dht_probe_triggers": self.dht_probe_triggers,
            "arbitration_mode_bypass_fraction": round(
                self.dht_bypass_count / float(total_arb), 4),
            "arbitration_mode_override_steps": self.dht_probe_triggers,
            "arbitration_mode_bypass_steps": self.dht_bypass_count,
            "dht_offload_metric_semantics": (
                "legacy arbitration-mode selection fraction; DHT retrieval calls and "
                "compute savings are not measured here"),
            "last_denominator_mean": self.last_denominator_mean,
            "last_sharpness_ratio": self.last_sharpness_ratio,
            "last_arbitration_mode": self.last_arbitration_mode,
        }


class BlockSparse32x32Connector:
    """Блочно-разреженная межколоночная синаптическая проекция с тайлами `32 × 32` (`upgrade11.txt` Задача 2)
    и динамическим аппаратным кроссовером `Block-Sparse SpMM <-> Dense GEMM` (`lab2.txt` P5 / F#80 / F#82)."""

    def __init__(
        self,
        n_pre: int = 512,
        n_post: int = 512,
        block_size: int = 32,
        active_blocks_per_row: int = 3,
        crossover_density: float = 0.45,
        seed: int = 42,
    ):
        if n_pre % block_size != 0 or n_post % block_size != 0:
            raise ValueError(
                "block size={} must divide both pre ({}) and post ({}) widths".format(
                    block_size, n_pre, n_post))
        self.n_pre = int(n_pre)
        self.n_post = int(n_post)
        self.block_size = int(block_size)
        self.n_blocks_pre = self.n_pre // self.block_size   # 16
        self.n_blocks_post = self.n_post // self.block_size # 16
        self.active_blocks_per_row = min(self.n_blocks_pre, max(1, int(active_blocks_per_row)))
        self.crossover_density = float(crossover_density)   # P5 lab2.txt: 45% порог кроссовера Ampere

        g = torch.Generator().manual_seed(seed)
        self.col_indices = torch.zeros(self.n_blocks_post, self.active_blocks_per_row, dtype=torch.long)
        for r in range(self.n_blocks_post):
            cands = [(r + offset) % self.n_blocks_pre for offset in (0, 1, 4, 7, 11)]
            if self.active_blocks_per_row > len(cands):
                # Preserve all historical supported prefixes (including their
                # small-width duplicates); extend previously unsupported rows
                # in deterministic offset order, preferring unused blocks.
                used = set(cands)
                for offset in range(self.n_blocks_pre):
                    cid = (r + offset) % self.n_blocks_pre
                    if cid not in used:
                        cands.append(cid)
                        used.add(cid)
                    if len(cands) >= self.active_blocks_per_row:
                        break
            self.col_indices[r] = torch.tensor(cands[: self.active_blocks_per_row], dtype=torch.long)

        scale = 0.35 / (self.block_size * self.active_blocks_per_row) ** 0.5
        self.block_weights = torch.randn(
            self.n_blocks_post,
            self.active_blocks_per_row,
            self.block_size,
            self.block_size,
            generator=g,
        ) * scale

        self.last_flop_efficiency: float = 0.84
        self.last_active_tiles: int = 0
        self.last_execution_mode: str = "BLOCK_SPARSE_32x32"

    def forward(self, x_pre: torch.Tensor) -> torch.Tensor:
        if x_pre.dim() == 1:
            x_pre = x_pre.unsqueeze(0)
        B = x_pre.shape[0]
        x_blocks = x_pre.view(B, self.n_blocks_pre, self.block_size)  # [B, 16, 32]

        structural_density = self.active_blocks_per_row / float(self.n_blocks_pre)  # 3/16 = 0.1875

        # P5: cross over only when the stored block structure is denser than
        # the configured threshold. The dense branch materializes the same
        # logical weight matrix, including duplicate tile indices by summation.
        if structural_density > self.crossover_density:
            self.last_execution_mode = "DENSE_GEMM_FALLBACK"
            weights = self.block_weights.to(device=x_pre.device, dtype=x_pre.dtype)
            dense_weights = torch.zeros(
                self.n_post, self.n_pre, device=x_pre.device, dtype=x_pre.dtype)
            indices = self.col_indices.to(x_pre.device)
            # Canonical, unique CPU block coordinates need no flattened pair
            # of full-size row/column index arrays. Scatter-add preserves the
            # original +0 accumulation (including signed zero) and final GEMM.
            # Keep the existing path on CUDA, low precision, differentiable,
            # nonfinite, duplicated and malformed/legacy coordinate layouts.
            fast = (x_pre.device.type == "cpu"
                    and weights.dtype in (torch.float32, torch.float64)
                    # Small CPU blocks were slower in paired measurement.
                    and min(self.n_pre, self.n_post) >= 512
                    and weights.numel() >= 196608
                    and not weights.requires_grad and not x_pre.requires_grad
                    and weights.shape == (self.n_blocks_post, self.active_blocks_per_row,
                                          self.block_size, self.block_size)
                    and indices.dtype == torch.long
                    and indices.layout == torch.strided
                    and indices.shape == (self.n_blocks_post, self.active_blocks_per_row))
            if fast:
                ordered = indices.sort(dim=1).values
                fast = bool(((ordered >= 0) & (ordered < self.n_blocks_pre)).all()
                            and (ordered[:, 1:] != ordered[:, :-1]).all()
                            and torch.isfinite(weights).all())
            if fast:
                src = weights.permute(0, 3, 1, 2)
                dense_weights.view(self.n_blocks_post, self.block_size,
                                   self.n_blocks_pre, self.block_size).scatter_add_(
                    2, indices[:, None, :, None].expand_as(src), src)
            else:
                post_blocks = torch.arange(self.n_blocks_post, device=x_pre.device)[:, None, None, None]
                post_offsets = torch.arange(self.block_size, device=x_pre.device)[None, None, None, :]
                pre_offsets = torch.arange(self.block_size, device=x_pre.device)[None, None, :, None]
                rows = (post_blocks * self.block_size + post_offsets).expand_as(weights)
                cols = (indices[:, :, None, None] * self.block_size
                        + pre_offsets).expand_as(weights)
                dense_weights.index_put_(
                    (rows.reshape(-1), cols.reshape(-1)), weights.reshape(-1), accumulate=True)
            out = x_pre @ dense_weights.t()
            self.last_active_tiles = self.n_blocks_post * self.n_blocks_pre
            self.last_flop_efficiency = 0.0
            return out
        else:
            self.last_execution_mode = "BLOCK_SPARSE_32x32"

        gathered_x = x_blocks[:, self.col_indices, :]                 # [B, 16, 3, 32]
        y_blocks = torch.einsum(
            "brki,rkio->bro", gathered_x,
            self.block_weights.to(device=x_pre.device, dtype=x_pre.dtype))

        # The current einsum evaluates every stored tile, including tiles fed
        # by zero input blocks; report structural multiply savings only.
        self.last_active_tiles = self.n_blocks_post * self.active_blocks_per_row
        self.last_flop_efficiency = round(1.0 - structural_density, 4)

        return y_blocks.reshape(B, self.n_post)

    def local_stdp_step(
        self,
        x_pre: torch.Tensor,
        s_post: torch.Tensor,
        f_mod: float = 1.0,
        lr: float = 1e-3,
        forgetting_noise_floor: float = 1e-4,
    ) -> None:
        """Локальный STDP с термодинамическим порогом забывания (`F#58`, `lab2.txt` P7):
        подавляет малые шумовые синаптические обновления ниже `forgetting_noise_floor`."""
        f_mod = float(f_mod)
        lr = float(lr)
        forgetting_noise_floor = float(forgetting_noise_floor)
        if not math.isfinite(f_mod) or not math.isfinite(lr):
            raise ValueError("Connector f_mod and lr must be finite")
        if (not math.isfinite(forgetting_noise_floor)
                or forgetting_noise_floor < 0.0):
            raise ValueError("forgetting_noise_floor must be finite and nonnegative")
        if f_mod <= 0.0:
            return
        if x_pre.ndim == 1:
            x_pre = x_pre.unsqueeze(0)
        if s_post.ndim == 1:
            s_post = s_post.unsqueeze(0)
        if (x_pre.ndim != 2 or s_post.ndim != 2 or x_pre.shape[0] == 0
                or x_pre.shape != (s_post.shape[0], self.n_pre)
                or s_post.shape[1] != self.n_post):
            raise ValueError("Connector pre/post activity must share a nonempty batch and native widths")
        batch = x_pre.shape[0]
        if batch == 1:
            x_b = x_pre.mean(0).view(self.n_blocks_pre, self.block_size)
            s_b = s_post.mean(0).view(self.n_blocks_post, self.block_size)
            gx = x_b[self.col_indices]
            dw = (lr * f_mod) * torch.einsum("rki,ro->rkio", gx, s_b - 0.06)
        else:
            # Credit is a paired event expectation, not a product of means
            # that invents coactivation across independent batch examples.
            x_b = x_pre.reshape(batch, self.n_blocks_pre, self.block_size)
            s_b = s_post.reshape(batch, self.n_blocks_post, self.block_size)
            gx = x_b[:, self.col_indices]
            dw = (lr * f_mod) * torch.einsum("brki,bro->rkio", gx, s_b - 0.06) / batch
        if not bool(torch.isfinite(dw).all()):
            raise ValueError("Connector proposed update must be finite")
        # The LTD branch is bounded below by the existing 0.06 target-rate
        # offset. Keep the noise floor from suppressing that entire branch at
        # the configured learning gain; no independent cutoff is introduced.
        effective_floor = min(forgetting_noise_floor, abs(lr * f_mod) * 0.06)
        above_floor = (dw.abs() >= effective_floor) & (dw != 0.0)
        dw = torch.where(above_floor, dw, torch.zeros_like(dw))
        self.block_weights = (self.block_weights + dw).clamp(-1.5, 1.5)


@dataclass(frozen=True)
class MeshPlasticitySample:
    """Receptor inputs applied to eligibility on a single cortical tick."""

    tick_id: int
    da_phasic: float
    nmda_gain: float

    def __post_init__(self):
        if type(self.tick_id) is not int or self.tick_id < 0:
            raise ValueError("Mesh plasticity tick must be a nonnegative Python int")
        if not math.isfinite(self.da_phasic):
            raise ValueError("Mesh phasic dopamine must be finite")
        if not math.isfinite(self.nmda_gain) or not 0.1 <= self.nmda_gain <= 2.0:
            raise ValueError("Recurrent NMDA plasticity gain must lie in [0.1, 2.0]")


@dataclass(frozen=True)
class MeshChemicalSnapshot:
    """The chemical inputs presented to the cortical mesh on one owner tick.

    ``global_state`` contains scalar organism actuators. ``zone_state`` keeps
    local ATP, adenosine and load separate in columns 0..2; it is never a copy
    of the global vector.
    """

    tick_id: int
    phase: str
    global_state: Dict[str, float]
    zone_state: torch.Tensor  # [n_zones, 3] = [ATP, ADO, load]
    reference_state: Dict[str, float] = field(default_factory=dict)
    mesh_phasic_da_enabled: bool = True

    def plasticity_at(self, tick_id: int) -> MeshPlasticitySample:
        if (type(self.tick_id) is not int or type(tick_id) is not int
                or self.tick_id < 0 or self.tick_id != tick_id):
            raise ValueError("Mesh plasticity and zonal eligibility must share an exact integer tick")
        da = float(self.global_state["da_phasic"])
        return MeshPlasticitySample(tick_id, da if self.mesh_phasic_da_enabled else 0.0,
                                    float(self.global_state.get("nmda_gain", 1.0)))


@dataclass(frozen=True)
class ZoneEventFrame:
    """One tick of source-tagged cortical events before inter-zone pooling."""

    tick_id: int
    active_zone_ids: Tuple[int, ...]
    zone_weights: torch.Tensor  # [n_zones], participation only
    spikes_by_zone: torch.Tensor  # [n_zones, batch, neurons_per_zone]
    chemistry: Optional[MeshChemicalSnapshot] = None
    prediction_error_by_zone: Optional[torch.Tensor] = None  # [n_zones], bounded internal error
    mesh_ne_surprise_gain: Optional[torch.Tensor] = None  # [n_zones], applied NE gain
    # The mesh output is the population pattern the language decoder reads.
    # It is attached to the source frame so dwell time is not collapsed into
    # one pooled spike vector before temporal decoding.
    mesh_activity: Optional[torch.Tensor] = None  # [batch, neurons_per_zone]
    mesh_winner_zones: Optional[torch.Tensor] = None  # [batch, neurons_per_zone]
    # Final source after zonal-vs-recurrent competition: zone index, -2 for
    # recurrent state, and -1 for no selected activity. Decoder event gating
    # must use this field when present; `mesh_winner_zones` is only the raw
    # zonal proposal before recurrent competition.
    mesh_final_source: Optional[torch.Tensor] = None
    # Ephemeral measurements of the current recurrent paths. They travel with
    # the event frame but are not persistent organism/checkpoint state.
    recurrent_telemetry: Optional[Dict[str, object]] = None
    # Eligibility snapshots are ephemeral local-credit provenance for this
    # exact mesh tick. They let the temporal decoder send bin-aligned credit
    # back to the synapses that were eligible at that tick.
    mesh_zonal_eligibility: Optional[torch.Tensor] = None
    mesh_recurrent_eligibility: Optional[torch.Tensor] = None
    # Opt-in comparator evidence for one physical tick. Values are compact
    # counts only and are attached to this transient frame, never core state.
    refractory_dwell_by_zone: Optional[Dict[int, Dict[str, object]]] = None
    # Optional post-thalamic presynaptic evidence on this physical tick.
    # Inactive columns have no observations. Never recover earlier inputs
    # from a column's mutable _last_x_ff after the dwell has finished.
    zone_afferents: Optional[torch.Tensor] = None  # [zones, batch, n_in]
    cell_contacts: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
    cell_source_mass: Optional[torch.Tensor] = None  # [zones, sending cells]
    voltage_rows: Optional[Dict[int, tuple]] = None
    # Exact pre-physiology input the router consumed on this physical tick.
    # Router credit is applied after the dwell, so it must not read a mutable
    # column input that later ticks have already overwritten.
    router_input: Optional[torch.Tensor] = None  # [batch, n_in]


@dataclass
class MoECortexOut:
    active_expert_ids: List[int]
    active_expert_names: List[str]
    gating_weights: torch.Tensor          # [8]
    combined_spikes: torch.Tensor         # [B, 512]
    # Legacy weighted L5+L6 deep-layer signal; shape is retained for existing
    # feedback projections and must not be interpreted as anatomical L5 alone.
    combined_l5_drive: torch.Tensor       # [B, deep-layer width]
    mean_somatic_fep_error: float  # training-only tree FEP measurement; 0 when unavailable this tick
    mean_apical_fep_error: float
    discrete_surprise_pin: int            # строго {0, 1} (upgrade12.txt #1)
    active_inference_mode: str            # PROBE / ATTEND / STOP (lab2.txt P8)
    lag_dwpli_coherence: float            # Reference-Invariant Lag dwPLI (upgrade12.txt #2)
    rehydrated_columns_count: int         # Число аналитически регидратированных колонок (lab2.txt P1/P2)
    mean_ca_plateau_fraction: float
    block_sparse_32x32_flop_efficiency: float
    total_neurons: int = 4096
    active_neurons_this_tick: int = 1024
    spike_count_window: Optional[torch.Tensor] = None
    # Ephemeral per-presentation diagnostics; deliberately not organism state.
    dwell_telemetry: Optional[Dict] = None
    # Source/time preserving input contract for the recurrent synaptic mesh.
    # The mesh output is authoritative for the temporal spike decoder;
    # combined_l5_drive remains available to non-decoder feedback consumers.
    zone_event_frames: Tuple[ZoneEventFrame, ...] = ()
    mesh_activity: Optional[torch.Tensor] = None  # [B, population]
    zone_spikes: Optional[torch.Tensor] = None  # current tick [zones, B, neurons]
    zone_prediction_error: Optional[torch.Tensor] = None  # current tick [zones]
    combined_formal_l5_drive: Optional[torch.Tensor] = None  # [B, formal L5 width]
    stranger_check_available: bool = False
    stranger_check_triggered: bool = False
    # Exact pre-physiology vector delivered to the recurrent mesh for this
    # presentation. Kept only on the returned event object for replay provenance.
    presented_input: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class MeshPopulationPattern:
    """One recurrently integrated population pattern produced by the mesh."""

    tick_id: int
    activity: torch.Tensor  # [batch, population]
    winner_zone: torch.Tensor  # [batch, population], -1 when no zone fired
    final_source: torch.Tensor  # zone index, -2 recurrent, -1 inactive
    local_chemical_gain: torch.Tensor  # [n_zones]
    ne_surprise_gain_by_zone: torch.Tensor  # [n_zones], baseline-centered NE response
    global_release_gain: float
    recurrent_retention: float
    telemetry: Dict[str, float]
    zonal_eligibility: Optional[torch.Tensor] = None  # [zones, source, sparse targets]
    recurrent_eligibility: Optional[torch.Tensor] = None  # [population, sparse targets]


def _count_winning_zones_fixed(winner_zone: torch.Tensor, n_zones: int) -> torch.Tensor:
    """Fixed-shape histogram: -1 is silence, valid winners 0..n_zones-1.

    Called on indices from max() and the explicit silent sentinel, not on
    unconstrained external values. Integer additions do not change with edge
    traversal order. The sentinel bin is excluded from the final count.
    No data-dependent output allocation (CUDA boolean indexing/nonzero).
    """
    index = winner_zone.reshape(-1) + 1
    counts = torch.zeros(n_zones + 1, dtype=torch.long, device=index.device)
    counts.scatter_add_(0, index, torch.ones_like(index))
    return counts[1:].gt(0).sum()


def _zonal_winner_eligibility(spikes, final_source, targets, weights):
    """Batched winner-gated mean, preserving the original per-edge order.

    final_source -1 (silence) and -2 (recurrence) never select a zone.
    The contiguous [zone,batch,population,edge] layout is retained before
    averaging, as in the previous stack-of-zones implementation.
    """
    zones = spikes.shape[0]
    selected = (final_source[:, targets] == torch.arange(
        zones, device=spikes.device).view(1, zones, 1, 1)).permute(1, 0, 2, 3)
    contributions = (spikes.clamp(0.0, 1.0).unsqueeze(-1)
                     * selected.to(spikes.dtype)
                     * weights.unsqueeze(1)).contiguous()
    return contributions.mean(dim=1)


def _sample_mesh_targets(n_rows: int, n_population: int, fanout: int,
                         generator: torch.Generator) -> torch.Tensor:
    """Preserve the historical CPU random stream while bounding draw memory.

    Dense iid keys were formerly allocated for every source before top-k.
    Drawing complete contiguous rows in the same order consumes the same
    random stream. No RNG, tie-break or topology schema change.
    """
    targets = torch.empty(n_rows, fanout, dtype=torch.long)
    for start in range(0, n_rows, 256):
        end = min(start + 256, n_rows)
        keys = torch.rand(end - start, n_population, generator=generator)
        targets[start:end].copy_(keys.topk(fanout, dim=-1).indices)
        del keys
    return targets


def _project_zonal_events(spikes, targets, weights, k, *, allow_sparse=False):
    """Ordered sparse CPU projection for sufficiently sparse multi-row batches.

    Dense reference remains default unless explicitly opted in, also for B=1,
    dense data and all unusual or
    invalid states.  Removing a zero addend is exact here only with finite
    nonnegative connection weights; every destination starts at +0. The
    flattened destinations preserve the original source/edge order within
    each zone and batch row, including duplicate targets. Called only after
    integrate has independently validated finite spikes and their geometry.
    """
    z, b, p = spikes.shape
    if (allow_sparse and torch.get_default_dtype() == torch.float32 and z*b*p*k >= 65536 and z*b*p <= 2**20
            and ((t_dev := spikes.device.type) == "cuda" or (t_dev == "cpu" and b >= 4))
            and all(type(t) is torch.Tensor and t.device == spikes.device
                    and t.layout == torch.strided and t.is_contiguous()
                    and not t.requires_grad and not t.is_neg()
                    for t in (spikes, targets, weights))
            and spikes.dtype == weights.dtype == torch.float32 and targets.dtype == torch.long
            and targets.shape == weights.shape == (z,p,k) and p > 0 and k > 0):
        # A cheap strided probe can only reject the sparse shortcut, never
        # authorize it. Dense batches avoid the full counting pass. Counting
        # raw nonzeros includes negative events, so the subsequent exact test
        # is deliberately conservative with respect to clamp_min(0).
        probe = spikes.view(-1)[::128]
        if int(torch.count_nonzero(probe).item()) * 20 <= probe.numel():
            w_lo, w_hi = torch.aminmax(weights)
            t_lo, t_hi = torch.aminmax(targets)
            nz_spikes = torch.count_nonzero(spikes)
            # Pack 4 validation reads into 1 D2H transfer on CUDA.
            nz_val, lo, hi = (float(v) for v in torch.stack((
                nz_spikes.to(torch.float64), w_lo.to(torch.float64), w_hi.to(torch.float64)
            )).cpu().tolist())
            tlo, thi = (int(v) for v in torch.stack((t_lo, t_hi)).cpu().tolist())
            if (int(nz_val) * 50 <= spikes.numel()
                    and math.isfinite(lo) and math.isfinite(hi) and lo >= 0.0 and 0 <= tlo and thi < p):
                active = torch.nonzero(spikes > 0.0, as_tuple=False)
                zi, bi, si = active.unbind(1)
                events = spikes[zi,bi,si].unsqueeze(1) * weights[zi,si]
                dest = (zi*b + bi).unsqueeze(1)*p + targets[zi,si]
                out = torch.zeros(z*b*p, dtype=spikes.dtype, device=spikes.device)
                out.scatter_add_(0, dest.reshape(-1), events.reshape(-1))
                return out.view(z,b,p)
    source_events = spikes.clamp_min(0.0).unsqueeze(-1) * weights.unsqueeze(1)
    expanded_targets = targets.unsqueeze(1).expand(z,b,p,k)
    projected = torch.zeros(z,b,p, device=spikes.device)
    projected.scatter_add_(2, expanded_targets.reshape(z,b,-1), source_events.reshape(z,b,-1))
    return projected


class CorticalSynapticMesh:
    """Competitive, recurrent convergence of zonal spikes and chemistry.

    Zones remain separate until this boundary. For each population, the mesh
    selects the strongest chemically qualified zonal event, then combines that
    event with its decaying recurrent state. It does not sum expert token
    logits. Decoder credit reaches mesh synapses through a local eligibility
    trace.
    """

    def __init__(self, n_zones: int, n_population: int,
                 seed: int = 0, connections_per_source: int = 4,
                 learning_rate: float = 0.005, base_retention: float = 0.70,
                 collect_telemetry: bool = False,
                 nonstructural_update_mode: str = "row_reject",
                 min_active_edge_weight: float = 1e-4,
                 competition_mode: str = "wta",
                 coincidence_gain: float = 0.25,
                 integration_mode: str = "max",
                 timescale_banks: Optional[Tuple[float, ...]] = None):
        if nonstructural_update_mode not in ("row_reject", "exponentiated", "simplex_floor"):
            raise ValueError(f"Unknown nonstructural_update_mode: {nonstructural_update_mode!r}")
        if (isinstance(min_active_edge_weight, bool)
                or not isinstance(min_active_edge_weight, (int, float))
                or not math.isfinite(float(min_active_edge_weight))
                or not 0.0 < float(min_active_edge_weight) < 0.5):
            raise ValueError("min_active_edge_weight must be finite and in (0, 0.5)")
        if competition_mode not in ("wta", "coincidence_top2"):
            raise ValueError(f"Unknown competition_mode: {competition_mode!r}")
        if (isinstance(coincidence_gain, bool)
                or not isinstance(coincidence_gain, (int, float))
                or not math.isfinite(float(coincidence_gain))
                or float(coincidence_gain) < 0.0):
            raise ValueError("coincidence_gain must be finite and nonnegative")
        if integration_mode not in ("max", "gated_blend"):
            raise ValueError(f"Unknown integration_mode: {integration_mode!r}")
        if timescale_banks is not None:
            banks = tuple(float(v) for v in timescale_banks)
            if not banks or any(not math.isfinite(v) or not 0.0 < v < 1.0 for v in banks):
                raise ValueError("timescale_banks must be a nonempty tuple of values in (0, 1)")
        else:
            banks = None
        self.n_zones = int(n_zones)
        self.n_population = int(n_population)
        self.collect_telemetry = bool(collect_telemetry)
        self.nonstructural_update_mode = nonstructural_update_mode
        self.min_active_edge_weight = float(min_active_edge_weight)
        # Keep default runtime snapshots byte-identical by storing Phase 2 modes only when opted in.
        if competition_mode != "wta":
            self.competition_mode = competition_mode
            self.coincidence_gain = float(coincidence_gain)
        if integration_mode != "max":
            self.integration_mode = integration_mode
        if banks is not None:
            self.timescale_banks = banks
        self.connections_per_source = max(1, min(int(connections_per_source), self.n_population))
        self.learning_rate = float(learning_rate)
        self.base_retention = float(base_retention)
        generator = torch.Generator().manual_seed(int(seed))
        self.zone_targets = _sample_mesh_targets(
            self.n_zones * self.n_population, self.n_population,
            self.connections_per_source, generator).reshape(
                self.n_zones, self.n_population, self.connections_per_source)
        self.zone_connection_weights = torch.full(
            (self.n_zones, self.n_population, self.connections_per_source),
            1.0 / self.connections_per_source)
        self.eligibility = torch.zeros_like(self.zone_connection_weights)
        self.recurrent_targets = _sample_mesh_targets(
            self.n_population, self.n_population, self.connections_per_source, generator)
        self.recurrent_connection_weights = torch.full(
            (self.n_population, self.connections_per_source),
            1.0 / self.connections_per_source)
        self.recurrent_eligibility = torch.zeros_like(self.recurrent_connection_weights)
        self.population_state = torch.zeros(1, self.n_population)
        self.last_tick_id = -1
        self.total_steps = 0
        self.total_updates = 0
        self.last_update_norm = 0.0
        self.last_telemetry: Dict[str, float] = {}

    def project_population_credit_to_zone(self, population_credit: torch.Tensor,
                                          zone_id: int) -> torch.Tensor:
        """Back-project mesh credit through one zone's sparse forward map.

        The forward map is ``local[source] * weight -> mesh[target]``. Its
        transpose therefore assigns a mesh population's credit to each local
        source using the exact same target indices and connection weights.
        This is a linear transpose, not a normalized inverse projection.
        """
        # Do not silently convert an invalid address or complex event receipt
        # into another real feedback path. Native callers supply integer zone
        # IDs and real credit; NumPy integer scalars remain valid.
        scalar_tensor = (torch.is_tensor(zone_id) and zone_id.ndim == 0
                         and zone_id.dtype in (torch.uint8, torch.int8, torch.int16,
                                               torch.int32, torch.int64))
        if isinstance(zone_id, bool) or not (isinstance(zone_id, Integral) or scalar_tensor):
            raise ValueError("zone_id must be an integer scalar")
        zone = int(zone_id)
        if not 0 <= zone < self.n_zones:
            raise ValueError(f"zone_id must be in [0, {self.n_zones}), got {zone}")
        raw_credit = torch.as_tensor(population_credit)
        if raw_credit.is_complex() or raw_credit.is_quantized or raw_credit.layout != torch.strided:
            raise ValueError("Population credit must be dense real numeric data")
        credit = raw_credit.detach().float()
        if credit.ndim < 1 or credit.shape[-1] != self.n_population:
            raise ValueError(
                "Population credit's final dimension must equal mesh width "
                f"({self.n_population}), got {tuple(credit.shape)}")
        if not bool(torch.isfinite(credit).all()):
            raise ValueError("Population credit must be finite")
        # Validate the actual sparse map before dtype/device conversion. A
        # fractional target used to be truncated by .long(), addressing a
        # potentially different destination than the native forward map.
        target_map, weight_map = self.zone_targets, self.zone_connection_weights
        expected = (self.n_zones, self.n_population, self.connections_per_source)
        if (not torch.is_tensor(target_map) or not torch.is_tensor(weight_map)
                or target_map.shape != expected or weight_map.shape != expected):
            raise ValueError("Mesh zone projection has an invalid sparse-map shape")
        if (target_map.layout != torch.strided or weight_map.layout != torch.strided
                or target_map.dtype != torch.long
                or weight_map.is_complex() or weight_map.is_quantized):
            raise ValueError("Mesh zone projection requires native int64 integer targets and dense real weights")
        targets = target_map[zone].to(device=credit.device, dtype=torch.long)
        weights = weight_map[zone].to(device=credit.device, dtype=credit.dtype)
        # Pack 4 target/weight validation predicates into 1 CUDA sync (4 -> 1).
        map_ok = torch.stack((
            torch.isfinite(weights).all(),
            ~(weights < 0.0).any(),
            ~(targets < 0).any(),
            ~(targets >= self.n_population).any(),
        )).all()
        if not bool(map_ok):
            raise ValueError("Mesh zone projection contains invalid targets or weights")
        return (credit[..., targets] * weights).sum(dim=-1)

    @torch.no_grad()
    def integrate(self, spikes_by_zone: torch.Tensor, zone_weights: torch.Tensor,
                  chemistry: Optional[MeshChemicalSnapshot], tick_id: int,
                  capture_eligibility: bool = False,
                  prediction_error_by_zone: Optional[torch.Tensor] = None,
                  enable_ne_surprise_gain: bool = True,
                  sparse_projection: bool = False,
                  ) -> MeshPopulationPattern:
        # Validate raw type/geometry before casts can discard evidence or the
        # batch/device transition can alter the owner. Metadata checks only:
        # no new CUDA host read or per-edge value scan on the ordinary path.
        def real_dense(value):
            return (torch.is_tensor(value) and value.layout == torch.strided
                    and not value.is_complex() and not value.is_quantized)

        real_inputs = [("spikes", spikes_by_zone), ("zone_weights", zone_weights),
                       ("population_state", self.population_state)]
        if prediction_error_by_zone is not None:
            real_inputs.append(("prediction_error", prediction_error_by_zone))
        if chemistry is not None:
            real_inputs.append(("zone_state", chemistry.zone_state))
        for name, value in real_inputs:
            if not real_dense(value):
                raise ValueError(f"Mesh {name} must be a real strided tensor")
        for targets, weights, eligibility, expected in (
                (self.zone_targets, self.zone_connection_weights, self.eligibility,
                 (self.n_zones, self.n_population, self.connections_per_source)),
                (self.recurrent_targets, self.recurrent_connection_weights, self.recurrent_eligibility,
                 (self.n_population, self.connections_per_source))):
            if (not real_dense(targets) or targets.dtype != torch.long
                    or tuple(targets.shape) != expected):
                raise ValueError("Mesh map indices must have exact long tensor shape")
            if not all(real_dense(t) and tuple(t.shape) == expected
                       for t in (weights, eligibility)):
                raise ValueError("Mesh map weights and eligibility must be real tensors of exact shape")

        spikes = spikes_by_zone.detach().float()
        if spikes.ndim != 3 or spikes.shape[0] != self.n_zones or spikes.shape[2] != self.n_population:
            raise ValueError("Mesh expects spikes_by_zone with shape [zones, batch, population]")
        if zone_weights.shape != (self.n_zones,):
            raise ValueError("Mesh zone_weights must have shape [zones]")
        if type(tick_id) is not int or tick_id < 0:
            raise ValueError("Mesh tick must be a nonnegative Python int")
        if tick_id <= self.last_tick_id:
            raise ValueError(f"Mesh tick must advance: {tick_id} <= {self.last_tick_id}")
        if spikes.shape[1] == 0:
            raise ValueError("Mesh batch must be nonempty")
        device = spikes.device
        zone_weights = zone_weights.detach().to(device=device, dtype=torch.float32)
        finite_inputs = [torch.isfinite(spikes).all(), torch.isfinite(zone_weights).all()]
        if prediction_error_by_zone is not None:
            if prediction_error_by_zone.shape != (self.n_zones,):
                raise ValueError("Mesh prediction_error_by_zone must have shape (n_zones,)")
            prediction_error_by_zone = prediction_error_by_zone.detach().to(device=device, dtype=torch.float32)
            finite_inputs.append(torch.isfinite(prediction_error_by_zone).all())
        if chemistry is not None:
            if type(chemistry.tick_id) is not int or chemistry.tick_id != tick_id:
                raise ValueError("Mesh chemistry and zonal spikes must share a tick")
            zone_state = chemistry.zone_state.to(device=device, dtype=torch.float32)
            if tuple(zone_state.shape) != (self.n_zones, 3):
                raise ValueError("Mesh zone chemistry must have shape [zones, 3]")
            finite_inputs.append(torch.isfinite(zone_state).all())
            for name, default in (("p_release", 1.0), ("ach", .5)):
                if not math.isfinite(float(chemistry.global_state.get(name, default))):
                    raise ValueError(f"Mesh {name} must be finite")
            if prediction_error_by_zone is not None and enable_ne_surprise_gain:
                ne_reference = float(chemistry.reference_state.get("ne", .3))
                ne_level = float(chemistry.global_state.get("ne", ne_reference))
                if not math.isfinite(ne_reference) or ne_reference <= 0.0:
                    raise ValueError("Mesh NE reference must be finite and positive")
                if not math.isfinite(ne_level) or ne_level < 0.0:
                    raise ValueError("Mesh NE level must be finite and nonnegative")
        if not bool(torch.stack(finite_inputs).all()):
            raise ValueError("Mesh physical inputs must be finite")

        self.zone_targets = self.zone_targets.to(device=device)
        self.zone_connection_weights = self.zone_connection_weights.to(device=device, dtype=torch.float32)
        self.eligibility = self.eligibility.to(device=device, dtype=torch.float32)
        self.recurrent_targets = self.recurrent_targets.to(device=device)
        self.recurrent_connection_weights = self.recurrent_connection_weights.to(
            device=device, dtype=torch.float32)
        self.recurrent_eligibility = self.recurrent_eligibility.to(
            device=device, dtype=torch.float32)
        batch = int(spikes.shape[1])
        if (self.population_state.device != device or
                tuple(self.population_state.shape) != (batch, self.n_population)):
            self.population_state = torch.zeros(batch, self.n_population, device=device)

        local_gain = torch.ones(self.n_zones, device=device)
        prediction_error = torch.zeros(self.n_zones, device=device)
        ne_surprise_gain = torch.ones(self.n_zones, device=device)
        global_release_gain = 1.0
        ach = 0.5
        if prediction_error_by_zone is not None:
            prediction_error = prediction_error_by_zone.clamp(0.0, 1.0)
        if chemistry is not None:
            atp = zone_state[:, 0].clamp(0.0, 1.0)
            ado = zone_state[:, 1].clamp_min(0.0)
            # ATP controls available transmission; A1 activation gates local
            # release. Load remains observable but is not used until its scale
            # has a defined contract in OrganismPhysiology.
            local_gain = atp / (1.0 + (ado / 0.35).square())
            global_state = chemistry.global_state
            p_release = float(global_state.get("p_release", 1.0))
            global_release_gain = max(0.0, min(2.0, p_release))
            ach = max(0.0, min(2.0, float(global_state.get("ach", ach))))
            if prediction_error_by_zone is not None and enable_ne_surprise_gain:
                # The cortical sender supplies a bounded mean absolute prediction
                # error in [0, 1]. NE occupancy is centred at the configured tonic
                # reference, so the nominal state is exactly neutral. The response
                # changes gain only in proportion to local surprise and cannot mute
                # a sender below half of its ungated value.
                ne_sum = ne_level + ne_reference
                # A finite pair can overflow its sum in the host scalar
                # domain. Retain the old operation order for all finite sums.
                ne_occupancy = (ne_level / ne_sum if math.isfinite(ne_sum)
                                else 1.0 / (1.0 + ne_reference / ne_level))
                ne_surprise_gain = (
                    1.0 + (ne_occupancy - 0.5) * prediction_error
                ).clamp(0.5, 1.5)

        retention = max(0.35, min(0.92,
                                   self.base_retention * (0.75 + 0.5 * ach)))
        projected = _project_zonal_events(spikes, self.zone_targets, self.zone_connection_weights,
                                          self.connections_per_source, allow_sparse=sparse_projection)
        qualified = (projected
                     * zone_weights.to(device=device, dtype=torch.float32)
                     .clamp_min(0.0).view(self.n_zones, 1, 1)
                     * local_gain.view(self.n_zones, 1, 1)
                     * ne_surprise_gain.view(self.n_zones, 1, 1)
                     * global_release_gain)
        comp_mode = str(getattr(self, "competition_mode", "wta"))
        if comp_mode == "coincidence_top2" and self.n_zones >= 2:
            top2_vals, top2_idx = qualified.topk(2, dim=0)
            best1, best2 = top2_vals[0], top2_vals[1]
            c_gain = float(getattr(self, "coincidence_gain", 0.25))
            # NMDA-like geometric coincidence bonus: strictly 0 when only one zone fires.
            winner_activity = best1 + c_gain * torch.sqrt((best1 * best2).clamp_min(0.0))
            winner_zone = top2_idx[0]
        elif comp_mode in ("wta", "coincidence_top2"):
            winner_activity, winner_zone = qualified.max(dim=0)
        else:
            raise ValueError(f"Unknown competition_mode: {comp_mode!r}")
        fired = winner_activity > 0.0
        winner_zone = torch.where(fired, winner_zone, torch.full_like(winner_zone, -1))
        recurrent_sources = (self.population_state.unsqueeze(-1)
                             * self.recurrent_connection_weights.unsqueeze(0))
        recurrent_field = torch.zeros(batch, self.n_population, device=device)
        recurrent_field.scatter_add_(
            1,
            self.recurrent_targets.unsqueeze(0).expand(
                batch, self.n_population, self.connections_per_source).reshape(batch, -1),
            recurrent_sources.reshape(batch, -1),
        )
        recurrent_identity = 0.85 * self.population_state
        recurrent_graph = 0.15 * recurrent_field
        banks = getattr(self, "timescale_banks", None)
        if banks is not None:
            ach_scale = 0.75 + 0.5 * ach
            bank_tensor = torch.tensor(banks, device=device, dtype=torch.float32)
            idx_bank = torch.arange(self.n_population, device=device) % bank_tensor.numel()
            ret_vec = (bank_tensor[idx_bank] * ach_scale).clamp(0.15, 0.98).unsqueeze(0)
            recurrent = ret_vec * (recurrent_identity + recurrent_graph)
        else:
            recurrent = retention * (recurrent_identity + recurrent_graph)
        integ_mode = str(getattr(self, "integration_mode", "max"))
        if integ_mode == "gated_blend":
            ach_norm = max(0.0, min(1.0, ach))
            pe_mean = prediction_error.mean() if prediction_error_by_zone is not None else 0.0
            alpha_t = (0.35 + 0.40 * ach_norm + 0.25 * pe_mean)
            if torch.is_tensor(alpha_t):
                alpha_t = alpha_t.clamp(0.15, 0.95)
            else:
                alpha_t = max(0.15, min(0.95, float(alpha_t)))
            blended = ((1.0 - alpha_t) * recurrent + alpha_t * winner_activity).clamp(0.0, 2.0)
            activity = torch.where(fired, blended, recurrent.clamp(0.0, 2.0))
            recurrent_selected = (recurrent > 0.0) & ~fired
            recurrent_overridden = fired
            final_source = torch.where(
                fired,
                winner_zone,
                torch.where(activity > 0.0, torch.full_like(winner_zone, -2),
                            torch.full_like(winner_zone, -1)),
            )
        elif integ_mode == "max":
            recurrent_selected = recurrent > winner_activity
            recurrent_overridden = winner_activity > recurrent
            activity = torch.maximum(winner_activity, recurrent).clamp(0.0, 2.0)
            final_source = torch.where(
                activity > 0.0,
                torch.where(recurrent_selected,
                            torch.full_like(winner_zone, -2), winner_zone),
                torch.full_like(winner_zone, -1),
            )
        else:
            raise ValueError(f"Unknown integration_mode: {integ_mode!r}")

        selected_pre_post = _zonal_winner_eligibility(
            spikes, final_source, self.zone_targets, self.zone_connection_weights)
        self.eligibility.mul_(0.85).add_(selected_pre_post).clamp_(0.0, 8.0)
        recurrent_post = activity[:, self.recurrent_targets]
        recurrent_pre = self.population_state.clamp(0.0, 1.0).unsqueeze(-1)
        recurrent_won = (final_source == -2)[:, self.recurrent_targets]
        recurrent_event = (
            recurrent_pre * recurrent_post * recurrent_won.to(spikes.dtype)
        ).mean(dim=0) * self.recurrent_connection_weights
        self.recurrent_eligibility.mul_(0.85).add_(recurrent_event).clamp_(0.0, 8.0)
        self.population_state = activity.detach().clone()
        self.last_tick_id = int(tick_id)
        self.total_steps += 1

        telemetry = {}
        if self.collect_telemetry:
            # On representative CPU populations the fixed-size histogram
            # reduces allocation/selection overhead. Keep CUDA on its prior
            # path until independently profiled (contention on silence bin).
            if device.type == "cpu" and winner_zone.numel() >= 512:
                winning_zone_count = _count_winning_zones_fixed(winner_zone, self.n_zones)
            else:
                winning_zone_count = torch.bincount(
                    winner_zone[winner_zone >= 0], minlength=self.n_zones).gt(0).sum()
            metric_tensors = torch.stack((
                spikes.norm(), activity.norm(), (activity > 0).float().mean(),
                winning_zone_count.to(spikes.dtype), local_gain.mean(),
                (self.zone_connection_weights > 0).sum().to(spikes.dtype),
                (self.recurrent_connection_weights > 0).sum().to(spikes.dtype),
                recurrent.norm(), (retention * recurrent_identity).norm(),
                (retention * recurrent_graph).norm(),
                recurrent_selected.to(spikes.dtype).mean(),
                (retention * recurrent_graph * recurrent_selected).norm(),
                recurrent_overridden.to(spikes.dtype).mean(),
                ne_surprise_gain.mean(), ne_surprise_gain.max(),
                prediction_error.mean(), prediction_error.max(),
            )).detach().cpu().tolist()
            telemetry = {
                "input_event_norm": float(metric_tensors[0]),
                "output_pattern_norm": float(metric_tensors[1]),
                "active_population_fraction": float(metric_tensors[2]),
                "winning_zone_count": float(metric_tensors[3]),
                "local_gain_mean": float(metric_tensors[4]),
                "global_release_gain": float(global_release_gain),
                "recurrent_retention": float(retention),
                "active_mesh_connections": float(metric_tensors[5]),
                "active_recurrent_connections": float(metric_tensors[6]),
                "recurrent_candidate_norm": float(metric_tensors[7]),
                "recurrent_identity_component_norm": float(metric_tensors[8]),
                "recurrent_graph_component_norm": float(metric_tensors[9]),
                "recurrent_graph_l2_fraction": float(
                    metric_tensors[9] / max(metric_tensors[7], 1e-12)),
                "recurrent_branch_selected_fraction": float(metric_tensors[10]),
                "recurrent_graph_norm_when_selected": float(metric_tensors[11]),
                "zonal_winner_overrides_recurrence_fraction": float(metric_tensors[12]),
                "ne_surprise_gain_mean": float(metric_tensors[13]),
                "ne_surprise_gain_max": float(metric_tensors[14]),
                "prediction_error_by_zone_mean": float(metric_tensors[15]),
                "prediction_error_by_zone_max": float(metric_tensors[16]),
            }
        self.last_telemetry = telemetry
        return MeshPopulationPattern(
            tick_id=int(tick_id), activity=activity.detach(),
            winner_zone=winner_zone.detach(),
            final_source=final_source.detach(),
            local_chemical_gain=local_gain.detach(),
            ne_surprise_gain_by_zone=ne_surprise_gain.detach(),
            global_release_gain=float(global_release_gain),
            recurrent_retention=float(retention), telemetry=dict(telemetry),
            zonal_eligibility=(self.eligibility.detach().clone()
                               if capture_eligibility else None),
            recurrent_eligibility=(self.recurrent_eligibility.detach().clone()
                                   if capture_eligibility else None),
        )

    @torch.no_grad()
    def learn(self, population_credit: torch.Tensor, dopamine: float = 0.5,
              eligibility_by_tick: Optional[Sequence[torch.Tensor]] = None,
              recurrent_eligibility_by_tick: Optional[Sequence[torch.Tensor]] = None,
              temporal_credit_denominator: Optional[int] = None,
              recurrent_plasticity_gain_by_tick: Optional[Sequence[float]] = None,
              plasticity_by_tick: Optional[Sequence[MeshPlasticitySample]] = None,
              task_modulation: float = 1.0) -> float:
        task_modulation = float(task_modulation)
        if not math.isfinite(task_modulation) or task_modulation < 0.0:
            raise ValueError("Mesh task_modulation must be finite and nonnegative")
        if task_modulation == 0.0:
            self.last_update_norm = 0.0
            return 0.0
        credit = population_credit.detach().float()
        if not math.isfinite(float(dopamine)):
            raise ValueError("Mesh dopamine must be finite")
        time_resolved = credit.ndim == 2
        if plasticity_by_tick is not None:
            if (not time_resolved or len(plasticity_by_tick) != credit.shape[0]
                    or recurrent_plasticity_gain_by_tick is not None):
                raise ValueError("Expected one chemical sample per credit tick and one NMDA source")
            if any(b.tick_id <= a.tick_id for a, b in zip(plasticity_by_tick, plasticity_by_tick[1:])):
                raise ValueError("Mesh plasticity samples must be in increasing tick order")
        if time_resolved:
            if credit.shape[1] != self.n_population or credit.shape[0] == 0:
                raise ValueError("Time-resolved mesh credit needs nonempty ticks and population width")
            if (eligibility_by_tick is None or recurrent_eligibility_by_tick is None
                    or len(eligibility_by_tick) != credit.shape[0]
                    or len(recurrent_eligibility_by_tick) != credit.shape[0]):
                raise ValueError("Time-resolved mesh credit requires one zonal and recurrent trace per tick")
            if (recurrent_plasticity_gain_by_tick is not None
                    and len(recurrent_plasticity_gain_by_tick) != credit.shape[0]):
                raise ValueError("Recurrent plasticity gain must align with mesh credit ticks")
            credit = credit.to(self.zone_connection_weights)
        else:
            credit = credit.reshape(-1)
            if credit.numel() != self.n_population:
                raise ValueError("Mesh credit width must equal population width")
            credit = credit.to(self.zone_connection_weights)
        # DA scales eligibility-based updates across mesh paths. The optional
        # tick-aligned NMDA co-agonist gain is deliberately narrower: it gates
        # recurrent Hebbian plasticity, not zonal input-edge learning.
        da_gain = max(0.25, min(2.0, 0.5 + float(dopamine)))
        weights_before = self.zone_connection_weights.clone()
        recurrent_before = self.recurrent_connection_weights.clone()
        delta = torch.zeros_like(self.zone_connection_weights)
        recurrent_delta = torch.zeros_like(self.recurrent_connection_weights)
        if time_resolved:
            if temporal_credit_denominator is None:
                denominator = int(credit.shape[0])
            else:
                if (isinstance(temporal_credit_denominator, bool)
                        or not isinstance(temporal_credit_denominator, int)
                        or temporal_credit_denominator <= 0):
                    raise ValueError("Temporal credit denominator must be a positive integer")
                denominator = temporal_credit_denominator
            z_traces = [t.to(self.zone_connection_weights) for t in eligibility_by_tick]
            r_traces = [t.to(self.recurrent_connection_weights) for t in recurrent_eligibility_by_tick]
            for zt_item, rt_item in zip(z_traces, r_traces):
                if zt_item.shape != self.zone_connection_weights.shape:
                    raise ValueError("Per-tick zonal eligibility shape changed")
                if rt_item.shape != self.recurrent_connection_weights.shape:
                    raise ValueError("Per-tick recurrent eligibility shape changed")
            if plasticity_by_tick is not None:
                da_gains = [max(0.25, min(2.0, 0.5 + s.da_phasic)) for s in plasticity_by_tick]
                rec_gains = [s.nmda_gain for s in plasticity_by_tick]
            else:
                da_gains = [da_gain] * int(credit.shape[0])
                rec_gains = (
                    [1.0] * int(credit.shape[0])
                    if recurrent_plasticity_gain_by_tick is None
                    else [float(g) for g in recurrent_plasticity_gain_by_tick]
                )
            for rg in rec_gains:
                if not math.isfinite(rg) or not 0.1 <= rg <= 2.0:
                    raise ValueError("Recurrent NMDA plasticity gain must lie in [0.1, 2.0]")
            scale_base = (self.learning_rate * task_modulation) / denominator
            if bool(getattr(self, "vectorize_learn_ticks", False)):
                # Vectorized batched accumulation over ticks (no Python tick loop).
                da_vec = credit.new_tensor(da_gains)
                rec_vec = credit.new_tensor(rec_gains)
                z_stack = torch.stack(z_traces, dim=0)
                r_stack = torch.stack(r_traces, dim=0)
                conn_credit = credit[:, self.zone_targets]
                rec_credit = credit[:, self.recurrent_targets]
                delta.copy_(
                    (da_vec.view(-1, 1, 1, 1) * z_stack * conn_credit).sum(dim=0) * scale_base
                )
                recurrent_delta.copy_(
                    ((da_vec * rec_vec).view(-1, 1, 1) * r_stack * rec_credit).sum(dim=0) * scale_base
                )
            else:
                for tick_index, tick_credit in enumerate(credit):
                    connection_credit = tick_credit[self.zone_targets]
                    recurrent_credit = tick_credit[self.recurrent_targets]
                    tick_da = da_gains[tick_index]
                    tick_rg = rec_gains[tick_index]
                    delta.add_(self.learning_rate * task_modulation * tick_da
                               * z_traces[tick_index] * connection_credit,
                               alpha=1.0 / denominator)
                    recurrent_delta.add_(
                        self.learning_rate * task_modulation * tick_da * tick_rg
                        * r_traces[tick_index] * recurrent_credit,
                        alpha=1.0 / denominator)
        else:
            connection_credit = credit[self.zone_targets]
            delta.copy_(self.learning_rate * task_modulation * da_gain
                        * self.eligibility * connection_credit)
            recurrent_credit = credit[self.recurrent_targets]
            recurrent_delta.copy_(self.learning_rate * task_modulation * da_gain
                                  * self.recurrent_eligibility * recurrent_credit)
        # Validate the actual proposed deltas before masking or clamping;
        # multiplying NaN by a zero edge cannot repair a poisoned contact.
        valid = torch.stack((torch.isfinite(credit).all(), torch.isfinite(delta).all(),
                             torch.isfinite(recurrent_delta).all(),
                             torch.isfinite(weights_before).all(),
                             torch.isfinite(recurrent_before).all()))
        if not bool(valid.all()):
            raise ValueError("Mesh credit and proposed updates must be finite")
        # Eligibility may have been snapshotted before SWS pruning. A zero
        # weight denotes a free structural slot and ordinary learning must not
        # silently recreate that edge; only REM sprouting may do so. The
        # converse also matters: waking task credit must not silently delete an
        # existing edge. If an additive update would drive any extant edge in a
        # source row to zero, reject that row's update; structural pruning is
        # reserved for SWS, where it has explicit telemetry.
        delta.mul_(self.zone_connection_weights.gt(0.0))
        recurrent_delta.mul_(self.recurrent_connection_weights.gt(0.0))

        update_mode = str(getattr(self, "nonstructural_update_mode", "row_reject"))
        edge_floor = float(getattr(self, "min_active_edge_weight", 1e-4))
        if update_mode not in ("row_reject", "exponentiated", "simplex_floor"):
            raise ValueError(f"Unknown nonstructural_update_mode: {update_mode!r}")

        def apply_nonstructural_update(weights: torch.Tensor,
                                       update: torch.Tensor,
                                       before: torch.Tensor) -> None:
            if update_mode == "row_reject":
                proposed = (weights + update).clamp(0.0, 1.0)
                would_prune = ((before > 0.0) & (proposed <= 0.0)).any(
                    dim=-1, keepdim=True)
                proposed = torch.where(would_prune, before, proposed)
                row_sum = proposed.sum(dim=-1, keepdim=True)
                normalized = proposed / row_sum.clamp_min(1e-8)
                weights.copy_(torch.where(row_sum > 1e-8, normalized, proposed))
                return
            active = before > 0.0
            has_active = active.any(dim=-1, keepdim=True)
            if update_mode == "exponentiated":
                # KL mirror descent (Hedge) over active simplex edges: vacant
                # zero slots stay exactly zero, active edges stay strictly
                # positive, and a single negative update never freezes the row.
                masked_update = torch.where(active, update, torch.full_like(update, -torch.inf))
                row_max = masked_update.amax(dim=-1, keepdim=True)
                safe_max = torch.where(has_active, row_max, torch.zeros_like(row_max))
                exponent = (update - safe_max).clamp(-60.0, 60.0)
                proposed = torch.where(active, before * exponent.exp(), torch.zeros_like(before))
                # Guard underflow on extremely skewed rows without reviving zeros.
                tiny = float(torch.finfo(weights.dtype).tiny)
                proposed = torch.where(active, proposed.clamp_min(tiny), torch.zeros_like(proposed))
                row_sum = proposed.sum(dim=-1, keepdim=True)
                normalized = proposed / row_sum.clamp_min(tiny)
                weights.copy_(torch.where(has_active, normalized, before))
                return
            # simplex_floor: slack-preserving projection keeping active edges
            # strictly >= row_floor AFTER renormalization (sum == 1), preserving
            # vacant zero slots and avoiding full-row deadlock.
            active_count = active.sum(dim=-1, keepdim=True).to(before.dtype).clamp_min(1.0)
            row_floor = (0.5 / active_count).clamp_max(edge_floor)
            raw = torch.where(active, (weights + update).clamp(0.0, 1.0), torch.zeros_like(before))
            excess = (raw - row_floor).clamp_min(0.0) * active
            slack = (1.0 - active_count * row_floor).clamp_min(0.0)
            excess_sum = excess.sum(dim=-1, keepdim=True)
            uniform_share = slack / active_count
            scaled = torch.where(
                excess_sum > 1e-12,
                row_floor + excess * (slack / excess_sum.clamp_min(1e-12)),
                row_floor + uniform_share,
            )
            weights.copy_(torch.where(
                has_active,
                torch.where(active, scaled, torch.zeros_like(before)),
                before,
            ))

        apply_nonstructural_update(
            self.zone_connection_weights, delta, weights_before)
        apply_nonstructural_update(
            self.recurrent_connection_weights, recurrent_delta, recurrent_before)
        self.total_updates += 1
        # Report the effect after clipping and row normalization, not merely
        # the unconstrained local update proposal.
        self.last_update_norm = float(torch.sqrt(
            (self.zone_connection_weights - weights_before).square().sum()
            + (self.recurrent_connection_weights - recurrent_before).square().sum()
        ).item())
        return self.last_update_norm

    @torch.no_grad()
    def consolidate_sws(self, factor: float = 0.5,
                        spindle_gain: float = 1.0,
                        relative_prune_threshold: float = 0.08) -> Dict[str, object]:
        """Strengthen tagged mesh edges and prune weak existing edges in SWS."""
        factor, spindle_gain, relative_prune_threshold = map(float, (
            factor, spindle_gain, relative_prune_threshold))
        if not all(math.isfinite(x) for x in (factor, spindle_gain, relative_prune_threshold)):
            raise ValueError("Mesh SWS factor, spindle gain and prune threshold must be finite")
        rate = max(0.0, min(0.10, 0.02 * factor * spindle_gain))
        pruned_by_path = {}
        before_l1 = float(self.zone_connection_weights.abs().sum()
                          + self.recurrent_connection_weights.abs().sum())
        active_before = int((self.zone_connection_weights > 0).sum()
                            + (self.recurrent_connection_weights > 0).sum())
        for name, weights, traces in (
            ("zonal", self.zone_connection_weights, self.eligibility),
            ("recurrent", self.recurrent_connection_weights, self.recurrent_eligibility),
        ):
            if weights.device != traces.device:
                traces = traces.to(weights)
            normalized_trace = traces / traces.amax(dim=-1, keepdim=True).clamp_min(1e-8)
            weights.mul_(1.0 + rate * normalized_trace)
            row_max = weights.amax(dim=-1, keepdim=True)
            keep = (weights >= row_max * float(relative_prune_threshold)) & (weights > 0.0)
            # Retain the strongest edge per source; REM may later fill zero slots.
            strongest = weights.argmax(dim=-1, keepdim=True)
            keep.scatter_(-1, strongest, row_max > 0.0)
            pruned = int(((weights > 0.0) & ~keep).sum().item())
            weights.mul_(keep)
            row_sum = weights.sum(dim=-1, keepdim=True)
            weights.div_(row_sum.clamp_min(1e-8))
            pruned_by_path[name] = pruned
            # Pruned slots are vacant, so discard their old eligibility rather
            # than allowing a later REM rebirth to inherit prior-contact credit.
            traces.mul_(keep).mul_(0.5)
        after_l1 = float(self.zone_connection_weights.abs().sum()
                         + self.recurrent_connection_weights.abs().sum())
        active_after = int((self.zone_connection_weights > 0).sum()
                           + (self.recurrent_connection_weights > 0).sum())
        return {
            "phase": "SWS", "active_edges_before": active_before,
            "active_edges_after": active_after,
            "edges_pruned": int(sum(pruned_by_path.values())),
            "pruned_by_path": pruned_by_path,
            "weight_l1_before": before_l1, "weight_l1_after": after_l1,
            "strengthening_rate": float(rate),
            "relative_prune_threshold": float(relative_prune_threshold),
            "sprouting_enabled": False,
        }

    @torch.no_grad()
    def sprout_from_episode_traces(self, old_trace, fresh_trace,
                                   max_new_edges: int = 64) -> Dict[str, int]:
        """Add mesh connections from old→fresh co-active episode populations in REM."""
        if not isinstance(old_trace, dict) or not isinstance(fresh_trace, dict):
            return {"zonal_edges_created": 0, "recurrent_edges_created": 0}
        common = sorted(set(old_trace).intersection(fresh_trace))
        if not common:
            return {"zonal_edges_created": 0, "recurrent_edges_created": 0}
        device = self.zone_connection_weights.device
        old_mesh = torch.zeros(self.n_population, device=device)
        fresh_mesh = torch.zeros(self.n_population, device=device)
        zonal_created = 0
        recurrent_created = 0
        remaining = max(0, int(max_new_edges))

        def add_edge(targets, weights, eligibility, source: int, target: int) -> bool:
            row_targets = targets[source]
            row_weights = weights[source]
            free = torch.nonzero(row_weights <= 0.0, as_tuple=False).flatten()
            active_duplicate = (row_targets == target) & (row_weights > 0.0)
            if free.numel() == 0 or bool(active_duplicate.any()):
                return False
            slot = int(free[0].item())
            total = float(row_weights.sum().item())
            new_weight = min(0.05, 1.0 / float(weights.shape[-1]))
            if total > 0.0:
                row_weights.mul_((total - new_weight) / total)
            else:
                row_weights.zero_()
                new_weight = 1.0
            row_targets[slot] = int(target)
            row_weights[slot] = new_weight
            eligibility[source, slot] = 0.0
            return True

        valid_traces = []
        for raw_zone in common:
            try:
                zone = int(raw_zone)
                if not 0 <= zone < self.n_zones:
                    continue
                old = torch.as_tensor(old_trace[raw_zone], device=device, dtype=torch.float32).flatten()
                fresh = torch.as_tensor(fresh_trace[raw_zone], device=device, dtype=torch.float32).flatten()
                if old.numel() != self.n_population or fresh.numel() != self.n_population:
                    continue
                if not bool(torch.isfinite(old).all() and torch.isfinite(fresh).all()):
                    continue
            except (TypeError, ValueError, RuntimeError):
                continue
            old_mesh.scatter_add_(0, self.zone_targets[zone].reshape(-1),
                                  (old.clamp_min(0.0).unsqueeze(-1)
                                   * self.zone_connection_weights[zone]).reshape(-1))
            fresh_mesh.scatter_add_(0, self.zone_targets[zone].reshape(-1),
                                    (fresh.clamp_min(0.0).unsqueeze(-1)
                                     * self.zone_connection_weights[zone]).reshape(-1))
            valid_traces.append((zone, old, fresh))

        # Zone sources use local source coordinates; zone targets are mesh
        # population coordinates. Project all fresh activity before ranking
        # target candidates so the two coordinate systems are never mixed.
        # Ranking is read-only and the projected fresh vector does not change
        # during sprouting. One host transfer replaces per-candidate scalar
        # reads, and both edge families share the exact same tie order.
        fresh_values = fresh_mesh.detach().cpu().tolist()
        fresh_targets = [idx for idx, value in enumerate(fresh_values) if value > 0.0]
        ranked_fresh_targets = sorted(
            fresh_targets, key=lambda idx: (-fresh_values[idx], idx))
        for zone, old, _fresh in valid_traces:
            if remaining <= 0:
                break
            old_sources = torch.nonzero(old > 0.0, as_tuple=False).flatten().tolist()
            for source in old_sources:
                if remaining <= 0:
                    break
                for target in ranked_fresh_targets:
                    if add_edge(self.zone_targets[zone],
                                self.zone_connection_weights[zone],
                                self.eligibility[zone], source, target):
                        zonal_created += 1
                        remaining -= 1
                        break

        if remaining > 0:
            sources = torch.nonzero(old_mesh > 0.0, as_tuple=False).flatten().tolist()
            for source in sources:
                if remaining <= 0:
                    break
                for target in ranked_fresh_targets:
                    if add_edge(self.recurrent_targets,
                                self.recurrent_connection_weights,
                                self.recurrent_eligibility, source, target):
                        recurrent_created += 1
                        remaining -= 1
                        break
        return {"zonal_edges_created": int(zonal_created),
                "recurrent_edges_created": int(recurrent_created)}


class SparselyGatedCorticalMoE:
    """Кора Ziwago-Prime v10.5 из `8` колонок по `512` нейронов (`4,096` нейронов, `28,672` дендритных ветвей)
    со Sparsely-Gated маршрутизацией (`Top-K`, `K = 2..3`), `32×32` Block-Sparse связями,
    дискретным барьером `All-or-None Predictive Coding` (`Stranger's Check`),
    инвариантным к референсу `Lag-Based dwPLI` и аналитической регидратацией спящих колонок (`Clock-Domain Allocation`)."""

    def __init__(
        self,
        n_columns: int = 8,
        neurons_per_column: int = 512,
        n_in: int = 64,
        n_branch_per_neuron: int = 7,
        top_k_active: int = 2,
        seed: int = 42,
        collect_telemetry: bool = False,
        sparse_mesh_projection: bool = False,
        inter_column_delay_mode: str = "one_tick",
        max_inter_column_delay: int = 16,
    ):
        if not isinstance(sparse_mesh_projection, bool):
            raise TypeError("sparse_mesh_projection must be a bool")
        if inter_column_delay_mode not in ("one_tick", "heterogeneous"):
            raise ValueError(f"Unknown inter_column_delay_mode: {inter_column_delay_mode!r}")
        if (isinstance(max_inter_column_delay, bool)
                or not isinstance(max_inter_column_delay, int)
                or max_inter_column_delay < 1):
            raise ValueError("max_inter_column_delay must be a positive integer")
        self.collect_telemetry = bool(collect_telemetry)
        self.sparse_mesh_projection = sparse_mesh_projection
        if inter_column_delay_mode != "one_tick":
            from .delay_ring import BitPackedDelayRing
            self.inter_column_delay_mode = inter_column_delay_mode
            self.max_inter_column_delay = max_inter_column_delay
            self._delay_ring = BitPackedDelayRing(
                int(n_columns), int(neurons_per_column), max_delay=max_inter_column_delay
            )
        self.n_columns = int(n_columns)
        self.neurons_per_column = int(neurons_per_column)
        self.total_neurons = self.n_columns * self.neurons_per_column  # 4096
        self.n_in = int(n_in)
        self.n_branch_per_neuron = int(n_branch_per_neuron)
        self.top_k_active = max(2, min(3, int(top_k_active)))

        ncfg = USNeuronCfg()
        scfg = USSynapseCfg()

        self.columns: List[CorticalColumn] = []
        for idx in range(self.n_columns):
            col_name, g_val = EXPERT_COLUMN_SPECS[idx % len(EXPERT_COLUMN_SPECS)]
            zcfg = ZoneCfg(
                name=col_name,
                g=g_val,
                n_neurons=self.neurons_per_column,
                n_pv=max(16, self.neurons_per_column // 16),
                n_sst=max(12, self.neurons_per_column // 24),
                n_vip=max(8, self.neurons_per_column // 32),
            )
            col = CorticalColumn(
                zcfg=zcfg,
                n_in=self.n_in,
                n_fb=self.neurons_per_column,
                ncfg=ncfg,
                scfg=scfg,
                seed=seed + idx * 17,
                collect_telemetry=self.collect_telemetry,
            )
            col.dendrite = DendriticTree(
                n_neurons=self.neurons_per_column,
                n_in=self.n_in,
                n_branch=self.n_branch_per_neuron,
                enable_deep_7level=(self.n_branch_per_neuron >= 5),
                seed=seed + idx * 31,
            )
            col.enable_phase1_v8(enable_scaffold=True, enable_block_sparse=True, promote_core_quantile=0.90)
            col.reset_state(1)
            self.columns.append(col)

        # Stable MoE mechanism configuration; reset_state() owns only the
        # dynamic down-phase mask and must not turn this circuit off.
        self.migrate_metabolic_down_phase_config()

        # Межколоночные 32x32 Block-Sparse проекции
        self.inter_column_32x32: Dict[Tuple[int, int], BlockSparse32x32Connector] = {}
        for i in range(self.n_columns):
            destinations = tuple(dict.fromkeys(
                (i + offset) % self.n_columns for offset in (1, 2)
                if (i + offset) % self.n_columns != i
            ))
            for dst in destinations:
                self.inter_column_32x32[(i, dst)] = BlockSparse32x32Connector(
                    n_pre=self.neurons_per_column,
                    n_post=self.neurons_per_column,
                    block_size=32,
                    active_blocks_per_row=3,
                    seed=seed + i * 101 + dst,
                )

        # 1. Дискретный бинарный барьер Predictive Coding + Stranger's Check (upgrade12.txt #1, lab2.txt P8)
        self.discrete_pc_barrier = DiscretePredictiveCodingBarrier(binary_threshold=0.82, epistemic_floor=0.18)

        # 2. Лаг-ориентированный Reference-Invariant dwPLI маршрутизатор (upgrade12.txt #2, lab2.txt P4)
        self.lag_plv_router = ReferenceInvariantLagPLVRouter(n_columns=self.n_columns, ring_len=64, seed=seed)

        # 3. Тактовые домены спящих колонок (Clock-Domain Allocation & Analytic Rehydration, lab2.txt P1/P2, F#79)
        self.global_clock_tick: int = 0
        self.column_last_active_tick: List[int] = [0 for _ in range(self.n_columns)]
        self.total_analytic_rehydrations: int = 0

        # 4. Параллельный контур Bio-RWKV (AstroNMDALinearRecurrence) с LC-NE Flush, Max-Rescaled Shunting и DHT арбитражем
        self.bio_rwkv = AstroNMDALinearRecurrence(d_model=self.n_in, n_scales=8, seed=seed)
        self.enable_bio_rwkv: bool = True

        # Таламический пульвинарный маршрутизатор + гомеостатический порог экспертов
        g_rt = torch.Generator().manual_seed(seed + 555)
        self.w_router = torch.randn(self.n_columns, self.n_in, generator=g_rt) / (self.n_in ** 0.5)
        # Preserve the existing domain routing policy unless explicitly disabled.
        self.use_manual_domain_bias = True
        self._last_gate_weights = None
        self.homeostatic_expert_theta = torch.zeros(self.n_columns)
        self.expert_activation_counts = torch.zeros(self.n_columns, dtype=torch.long)
        self.total_routing_steps: int = 0
        self._last_col_spikes: Dict[int, torch.Tensor] = {
            i: torch.zeros(1, self.neurons_per_column) for i in range(self.n_columns)
        }
        self._last_active_ids: List[int] = [0, 1]
        # One convergence owner for source-tagged zonal events. The previous
        # weighted pooled spikes are no longer the cortical language pattern.
        self.synaptic_mesh = CorticalSynapticMesh(
            n_zones=self.n_columns, n_population=self.neurons_per_column,
            seed=seed + 7001,
            collect_telemetry=self.collect_telemetry,
        )

    @torch.no_grad()
    def release_fast_spike_adaptation(self) -> Dict[str, object]:
        """Rebase fast ALIF threshold adaptation at a new sensory episode.

        A completed training wave can leave ``theta`` elevated above the slow
        homeostatic baseline ``theta_base``. That short-lived offset is useful
        within a continuous neural trajectory, but can silence the first
        generated token when training is followed immediately by a new input.
        Release only this fast offset; preserve membrane/mesh state, chemistry,
        synaptic weights, intrinsic gain and the learned ``theta_base``.
        """
        offsets = []
        pools = 0
        neurons = 0
        for column in self.columns:
            pool = getattr(column, "pyr", None)
            theta = getattr(pool, "theta", None)
            theta_base = getattr(pool, "theta_base", None)
            if not isinstance(theta, torch.Tensor) or not isinstance(theta_base, torch.Tensor):
                continue
            if theta.shape != theta_base.shape:
                raise ValueError("ALIF threshold and homeostatic baseline shapes differ")
            offset = theta.detach().float() - theta_base.detach().float()
            offsets.append(offset.reshape(-1))
            pools += 1
            neurons += offset.numel()
            theta.copy_(theta_base)
        if offsets:
            all_offsets = torch.cat(offsets)
            # Pack 3 D2H reads into 1 transfer (3->1 sync).
            mean_abs, max_abs, released_f = torch.stack((
                all_offsets.abs().mean().to(torch.float64),
                all_offsets.abs().max().to(torch.float64),
                torch.count_nonzero(all_offsets).to(torch.float64),
            )).cpu().tolist()
            mean_abs, max_abs, released = float(mean_abs), float(max_abs), int(released_f)
        else:
            mean_abs = max_abs = 0.0
            released = 0
        return {
            "applied": pools > 0,
            "mechanism": "theta_copied_from_theta_base_at_new_stimulus_boundary",
            "neuron_pools": pools,
            "neurons": neurons,
            "neurons_with_fast_offset": released,
            "mean_abs_fast_offset_before_mV": mean_abs,
            "max_abs_fast_offset_before_mV": max_abs,
            "preserved": ["theta_base", "membrane_state", "synapses", "mesh", "chemistry"],
        }

    def consolidate_sws(self, factor: float = 0.5,
                        spindle_gain: float = 1.0,
                        microglia_boost: float = 1.0) -> Dict[str, object]:
        """Consolidate and prune the live cortical synapses during SWS only."""
        microglia_boost = float(microglia_boost)
        if not math.isfinite(microglia_boost) or microglia_boost < 0.0:
            raise ValueError("microglia_boost must be finite and nonnegative")
        per_column = {}
        transfer_l1_requested = 0.0
        transfer_l1_applied = 0.0
        transfer_synapses = 0
        edges_pruned = 0
        synapse_count = 0
        mesh_consolidation = self.synaptic_mesh.consolidate_sws(
            factor=factor, spindle_gain=spindle_gain)
        edges_pruned += int(mesh_consolidation["edges_pruned"])
        synapse_count += 2
        with torch.no_grad():
            for cid, column in enumerate(self.columns):
                result = column.consolidate(factor=factor,
                                            spindle_gain=spindle_gain,
                                            microglia_boost=microglia_boost)
                per_column[str(cid)] = result
                for item in result["synapses"].values():
                    transfer_l1_requested += float(item.get("requested_transfer_l1", 0.0))
                    transfer_l1_applied += float(item.get("applied_transfer_l1", 0.0))
                    transfer_synapses += int(item.get("transferred_synapses", 0))
                    edges_pruned += int(item.get("edges_pruned", 0))
                    synapse_count += 1
        return {
            "phase": "SWS",
            "columns_visited": len(self.columns),
            "synapses_visited": synapse_count,
            "requested_transfer_l1": transfer_l1_requested,
            "applied_transfer_l1": transfer_l1_applied,
            "transferred_synapses": transfer_synapses,
            "edges_pruned": edges_pruned,
            "edges_sprouted": 0,
            "pruning_enabled": True,
            "sprouting_enabled": False,
            "microglia_boost": microglia_boost,
            "per_column": per_column,
            "synaptic_mesh": mesh_consolidation,
        }

    def sprout_rem_links(self, pair_traces,
                         max_new_edges_per_column: int = 64) -> Dict[str, object]:
        """Create bounded recurrent links from old→fresh cortical co-activity."""
        edges_created = 0
        pairs_with_traces = 0
        pairs_skipped_missing_trace = 0
        columns_considered = 0
        columns_skipped_invalid = 0
        mesh_zonal_edges_created = 0
        mesh_recurrent_edges_created = 0
        per_column = {}
        for old_trace, fresh_trace in pair_traces:
            if not isinstance(old_trace, dict) or not isinstance(fresh_trace, dict):
                pairs_skipped_missing_trace += 1
                continue
            shared = sorted(set(old_trace).intersection(fresh_trace))
            if not shared:
                pairs_skipped_missing_trace += 1
                continue
            pairs_with_traces += 1
            mesh_sprouted = self.synaptic_mesh.sprout_from_episode_traces(
                old_trace, fresh_trace,
                max_new_edges=max_new_edges_per_column)
            mesh_zonal_edges_created += int(mesh_sprouted["zonal_edges_created"])
            mesh_recurrent_edges_created += int(mesh_sprouted["recurrent_edges_created"])
            for raw_cid in shared:
                try:
                    cid = int(raw_cid)
                    old_post = old_trace[raw_cid]
                    fresh_post = fresh_trace[raw_cid]
                    if not (0 <= cid < len(self.columns)):
                        columns_skipped_invalid += 1
                        continue
                    columns_considered += 1
                    added = self.columns[cid].w_rec.sprout_from_coactivity(
                        pre_activity=old_post,
                        post_activity=fresh_post,
                        max_new_edges=max_new_edges_per_column,
                    )
                except (KeyError, TypeError, ValueError, RuntimeError):
                    columns_skipped_invalid += 1
                    continue
                edges_created += added
                per_column[str(cid)] = per_column.get(str(cid), 0) + added
        return {
            "phase": "REM",
            "pairs_considered": len(pair_traces),
            "pairs_with_traces": pairs_with_traces,
            "pairs_skipped_missing_trace": pairs_skipped_missing_trace,
            "columns_considered": columns_considered,
            "columns_skipped_invalid": columns_skipped_invalid,
            "edges_created": edges_created,
            "synaptic_mesh_edges_created": mesh_zonal_edges_created + mesh_recurrent_edges_created,
            "synaptic_mesh_zonal_edges_created": mesh_zonal_edges_created,
            "synaptic_mesh_recurrent_edges_created": mesh_recurrent_edges_created,
            "max_new_edges_per_column_per_pair": int(max_new_edges_per_column),
            "per_column_edges_created": per_column,
            "sprouting_enabled": True,
            "pruning_enabled": False,
        }

    def _portable_column(self, col_idx: int):
        if isinstance(col_idx, bool) or not isinstance(col_idx, int):
            raise TypeError("column index must be an integer")
        if not 0 <= col_idx < len(self.columns):
            raise IndexError("column index out of range")
        return self.columns[col_idx]

    def export_portable_column(self, col_idx: int) -> Dict[str, object]:
        """Copy one column's structure, weights and runtime state for offline work."""
        col = self._portable_column(col_idx)
        shapes = {name: tuple(getattr(col, name).w_fast.shape)
                  for name in ("w_ff", "w_fb", "w_rec")}
        devices = {name: str(getattr(col, name).w_fast.device)
                   for name in ("w_ff", "w_fb", "w_rec")}
        return {"portable_column_version": 1, "shapes": shapes, "devices": devices,
                "column": export_runtime_tree(col)}

    def import_portable_column(self, col_idx: int, bundle: Dict[str, object]) -> None:
        """Restore a compatible column in place. Bundles must use the same devices."""
        col = self._portable_column(col_idx)
        if not isinstance(bundle, dict) or bundle.get("portable_column_version") != 1:
            raise ValueError("Unsupported portable column bundle")
        for name in ("w_ff", "w_fb", "w_rec"):
            weight = getattr(col, name).w_fast
            if (bundle.get("shapes", {}).get(name) != tuple(weight.shape)
                    or bundle.get("devices", {}).get(name) != str(weight.device)):
                raise ValueError(f"Incompatible portable column {name}")
        state = bundle.get("column")
        expected = f"{type(col).__module__}:{type(col).__qualname__}"
        if not isinstance(state, dict) or state.get("__object__") != expected:
            raise ValueError("Portable column class does not match destination")
        previous = export_runtime_tree(col)
        try:
            load_runtime_tree(col, state, _reuse_current_tensors=True,
                              _remove_missing_attributes=True)
        except Exception:
            load_runtime_tree(col, previous, _reuse_current_tensors=True,
                              _remove_missing_attributes=True)
            raise

    def _analytically_rehydrate_column(self, col_idx: int, delta_ticks: int) -> None:
        r"""Алгоритм аналитической регидратации спящей колонки (`lab2.txt` P1 & P2, `F#79`, `F#60`):
        Когда колонка `col_idx` находилась в `Cold State` на протяжении $\Delta t = t_{	ext{event}} - t_{	ext{last}}$
        тактов, её мембранные потенциалы (`v_s`, `v_d`, `v_a`), порог адаптации (`theta`) и 7 дендритных ветвей
        (`branch_v`) продвигаются вперёд точным аналитическим экспоненциальным прыжком за $O(1)$ без пошагового цикла!"""
        if delta_ticks <= 1:
            return
        col = self.columns[col_idx]
        # Rehydration always happens before `col.step`, which integrates the
        # current tick in both legacy and externally clocked modes.
        tick_ms = float(self.columns[col_idx].pyr.cfg.dt)
        dt_jump = float(delta_ticks - 1) * tick_ms
        col.advance_idle(dt_jump)
        self.total_analytic_rehydrations += 1

    def _previous_tick_col_spikes(self, device=None) -> Dict[int, torch.Tensor]:
        """Return spike events from exactly the preceding cortical tick.

        `_last_col_spikes` remains available for diagnostics, but events from
        older active ticks are not replayed as current input.
        """
        if device is None:
            device = self.columns[0].pyr.v_s.device
        events: Dict[int, torch.Tensor] = {}
        for cid in range(self.n_columns):
            if isinstance(self._last_col_spikes, dict):
                spikes = self._last_col_spikes.get(cid)
            else:
                spikes = (self._last_col_spikes[cid]
                          if cid < len(self._last_col_spikes) else None)
            if not isinstance(spikes, torch.Tensor):
                spikes = torch.zeros(
                    1, self.neurons_per_column, device=device,
                    dtype=self.columns[cid].pyr.v_s.dtype)
            if self.global_clock_tick - self.column_last_active_tick[cid] == 1:
                events[cid] = spikes
            else:
                events[cid] = torch.zeros_like(spikes)
        return events

    def _checked_route_k(self, k):
        try:
            count = self.top_k_active if k is None else max(2, min(3, int(k)))
            count = min(self.n_columns, count)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("Routing count must be a finite integer") from exc
        if count < 1:
            raise ValueError("Routing requires at least one active column")
        return count

    def _checked_route_ids(self, values):
        return validate_route_lock_ids(values, self.n_columns)

    def _check_router_input(self, x_in):
        # Matmul admission must precede the cortical clock and chemical owners.
        # Preserve floating mixed precision under an active device autocast.
        if (not torch.is_tensor(x_in) or x_in.layout != torch.strided
                or not x_in.is_floating_point()
                or x_in.ndim not in (1, 2) or x_in.shape[-1] != self.n_in
                or (x_in.ndim == 2 and x_in.shape[0] == 0)):
            raise ValueError("cortical input must be an n_in-wide floating vector or nonempty batch")
        if x_in.dtype != self.w_router.dtype:
            castable = (x_in.device.type in ("cpu", "cuda")
                        and torch.is_autocast_enabled(x_in.device.type)
                        and x_in.dtype in (torch.float16, torch.bfloat16, torch.float32)
                        and self.w_router.dtype in (torch.float16, torch.bfloat16, torch.float32))
            if not castable:
                raise ValueError("cortical input dtype must match router weights outside autocast")

    def route_top_k_columns(
        self,
        x_in: torch.Tensor,
        domain_tag: Optional[str] = None,
        k: Optional[int] = None,
        routing_bias: Optional[torch.Tensor] = None,
        forced_expert_ids: Optional[List[int]] = None,
        previous_col_spikes: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Tuple[List[int], torch.Tensor]:
        """Выбирает `K = 2..3` экспертных колонок из 8 с учётом:
          1) Входного SDR-паттерна `w_router @ x_in`;
          2) Истинного аксонального влияния с задержкой `10–50 мс` (`Lag-Based dwPLI × Directed Transfer`, `upgrade12.txt` #2);
          3) Гомеостатического порога Триша (`homeostatic_expert_theta`)."""
        k_use = self._checked_route_k(k)
        forced_ids = self._checked_route_ids(forced_expert_ids)
        if forced_ids is not None:
            k_use = len(forced_ids)
        self._check_router_input(x_in)
        if domain_tag is not None and not isinstance(domain_tag, str):
            raise ValueError("domain_tag must be a string")
        x_vec = x_in[0] if x_in.dim() == 2 else x_in
        raw_logits = (self.w_router.to(x_vec.device) @ x_vec) - self.homeostatic_expert_theta.to(x_vec.device)
        if routing_bias is not None:
            if (not torch.is_tensor(routing_bias) or routing_bias.is_complex()
                    or tuple(routing_bias.shape) != (self.n_columns,)):
                raise ValueError("routing_bias must be a real per-column vector")
            raw_logits = raw_logits + routing_bias.to(raw_logits)
        if not bool(torch.isfinite(raw_logits).all()):
            raise ValueError("router logits must be finite")

        # Добавляем вклад Lag-Based dwPLI каузальной матрицы от активных на прошлом такте колонок
        prior_events = (self._previous_tick_col_spikes(device=x_in.device)
                        if previous_col_spikes is None else previous_col_spikes)
        col_spike_tensor = torch.stack([prior_events[c] for c in range(self.n_columns)])
        col_rates = col_spike_tensor.reshape(self.n_columns, -1).float().mean(dim=1).to(x_vec.device)
        causal_mat = self.lag_plv_router.step_phases_and_compute_causal_matrix(col_rates)
        for prev_c in self._last_active_ids:
            raw_logits = raw_logits + 0.45 * causal_mat[prev_c].to(x_vec.device)

        if domain_tag is not None and getattr(self, "use_manual_domain_bias", True):
            dt_low = domain_tag.lower()
            domain_bias = ()
            if "wiki" in dt_low:
                domain_bias = ((0, .65), (2, .85), (5, .45))
            elif "dialog" in dt_low or "cornell" in dt_low:
                domain_bias = ((0, .55), (3, .90), (6, .55))
            elif "story" in dt_low or "tiny" in dt_low:
                domain_bias = ((1, .60), (4, .85), (7, .45))
            for cid, gain in domain_bias:
                if cid < self.n_columns:
                    raw_logits[cid] += gain

        if forced_ids is None:
            top_vals, top_idx = torch.topk(raw_logits, k=k_use)
            active_ids = [int(i) for i in top_idx.tolist()]
        else:
            held = torch.tensor(forced_ids, dtype=torch.long, device=raw_logits.device)
            top_vals, order = raw_logits.index_select(0, held).sort(descending=True, stable=True)
            active_ids = held[order].tolist()
        # The returned route is a receipt, not a mutable handle to the
        # lag-router state used to drive the next physical tick.
        self._last_active_ids = list(active_ids)

        gate_weights = torch.zeros(self.n_columns, device=x_vec.device)
        soft_w = torch.softmax(top_vals, dim=0)
        for pos, cid in enumerate(active_ids):
            gate_weights[cid] = soft_w[pos]
            self.expert_activation_counts[cid] += 1
        self._last_gate_weights = gate_weights.detach().clone()

        self.total_routing_steps += 1
        target_rate = float(k_use) / float(self.n_columns)
        fired = torch.zeros_like(self.homeostatic_expert_theta)
        fired.index_fill_(0, torch.tensor(active_ids, dtype=torch.long, device=fired.device), 1.0)
        self.homeostatic_expert_theta.add_(0.015 * (fired - target_rate))

        return active_ids, gate_weights

    @torch.no_grad()
    def update_router(self, x_in: torch.Tensor, active_ids: List[int], delta_credit,
                      lr: float = 0.01, f_mod: float = 1.0,
                      row_norm_cap: float = 10.0) -> Dict[str, object]:
        """Apply explicit local credit to the selected router rows."""
        if not active_ids:
            return {"updated_rows": 0, "skipped_reason": "no_active_ids"}
        if not math.isfinite(float(lr)) or lr <= 0.0:
            return {"updated_rows": 0, "skipped_reason": "nonpositive_lr"}
        if not math.isfinite(float(f_mod)) or f_mod < 0.0:
            return {"updated_rows": 0, "skipped_reason": "invalid_f_mod"}
        if not math.isfinite(float(row_norm_cap)) or row_norm_cap <= 0.0:
            raise ValueError("row_norm_cap must be finite and positive")
        ids = list(active_ids)
        if (any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < self.n_columns
                for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError("active_ids must contain unique valid column indices")
        x = x_in[0] if x_in.dim() == 2 and x_in.shape[0] else x_in
        if x.ndim != 1 or x.shape[0] != self.n_in:
            raise ValueError("x_in must be an n_in-wide vector or nonempty batch")
        x = x.to(self.w_router)
        if delta_credit is None:
            gates = getattr(self, "_last_gate_weights", None)
            if not isinstance(gates, torch.Tensor):
                return {"updated_rows": 0, "skipped_reason": "no_credit"}
            gates = gates.to(x)
            delta = (gates * (1.0 - gates)).sum()
        else:
            delta = torch.as_tensor(delta_credit, device=x.device, dtype=x.dtype)
            if delta.numel() != 1:
                raise ValueError("delta_credit must be scalar")
            delta = delta.reshape(())
        if not bool(torch.isfinite(delta)) or not bool(torch.isfinite(x).all()):
            raise ValueError("router input and credit must be finite")
        index = torch.tensor(ids, dtype=torch.long, device=x.device)
        rows = self.w_router.index_select(0, index) + (float(lr) * float(f_mod) * delta) * x
        norms = rows.norm(dim=1, keepdim=True).clamp_min(1e-12)
        # Reject overflow before a zero/infinite scale can silently erase a
        # learned row or turn infinity into NaN. Ordinary finite arithmetic
        # remains identical; this is a gate, not a new update rule.
        if not bool(torch.isfinite(rows).all() & torch.isfinite(norms).all()):
            raise ValueError("router proposed rows and norms must be finite")
        rows = rows * (float(row_norm_cap) / norms).clamp(max=1.0)
        self.w_router.index_copy_(0, index, rows)
        return {"updated_rows": len(ids), "lr": float(lr), "f_mod": float(f_mod),
                "delta_credit_abs": float(delta.abs()) if self.collect_telemetry else None}

    def step(
        self,
        x_in: torch.Tensor,
        domain_tag: Optional[str] = None,
        f_mod: float = 1.0,
        learn: bool = True,
        k_active: Optional[int] = None,
        organism_context: Optional[dict] = None,
        broadcast: Optional[torch.Tensor] = None,
        routing_bias: Optional[torch.Tensor] = None,
        route_lock_ids: Optional[List[int]] = None,
        capture_mesh_eligibility: bool = False,
        capture_refractory_dwell: bool = False,
        per_zone_x_ff: Optional[torch.Tensor] = None,
    ) -> MoECortexOut:
        """One sparse cortical tick; without context the legacy clock is unchanged.

        v20 context carries scalar chemicals (including f_mod, p_release and ne),
        zone_atp/zone_ado vectors, the shared end-of-tick index, is_sleep_tick,
        and learning_enabled. The caller seeds global_clock_tick before enabling
        this path and bounds broadcast before supplying it.
        """
        route_lock_ids = self._checked_route_ids(route_lock_ids)
        self._checked_route_k(k_active)
        self._check_router_input(x_in)
        external = organism_context is not None
        previous_clock_tick = int(self.global_clock_tick)
        if external:
            # Validate the shared clock and fixed neuron dt BEFORE any mutation.
            # Explicit errors, not `assert`: a library that silently drops its
            # own preconditions under `python -O` then mutates a torn organism.
            tick_value = organism_context["tick"]
            if isinstance(tick_value, bool) or not isinstance(tick_value, int):
                raise ValueError("organism_context tick must be a Python int")
            # ВЛАДЕЛЕЦ ТАКТА — интегрированный драйвер (он же владеет химией).
            # Кора принимает такт владельца и не ведёт свой счётчик. Инвариант —
            # строгое продвижение вперёд: ровно «+1» неверно, потому что химия
            # тикает и вне коры (например, во сне), и тогда кору догоняют.
            if tick_value <= self.global_clock_tick:
                raise ValueError(
                    "the shared clock must advance: "
                    f"context={tick_value} <= cortex={self.global_clock_tick}")
            if not all(col.pyr.cfg.dt == 1.0 for col in self.columns):
                raise ValueError("the shared clock requires every column dt == 1.0 ms")
            zone_atp_ctx = organism_context["zone_atp"]
            zone_ado_ctx = organism_context["zone_ado"]
            if (not torch.is_tensor(zone_atp_ctx) or zone_atp_ctx.is_complex()
                    or tuple(zone_atp_ctx.shape) != (self.n_columns,)):
                raise ValueError("organism_context zone_atp must be a per-zone vector")
            if (not torch.is_tensor(zone_ado_ctx) or zone_ado_ctx.is_complex()
                    or tuple(zone_ado_ctx.shape) != (self.n_columns,)):
                raise ValueError("organism_context zone_ado must be a per-zone vector")
            zone_f_mod = organism_context.get("zone_f_mod")
            if zone_f_mod is not None:
                if (not isinstance(zone_f_mod, torch.Tensor)
                        or tuple(zone_f_mod.shape) != (self.n_columns,)
                        or not bool(torch.isfinite(zone_f_mod).all())
                        or bool((zone_f_mod < 0.0).any())):
                    raise ValueError("organism_context zone_f_mod must be a finite nonnegative zone vector")
            zone_learning_enabled = organism_context.get("zone_learning_enabled")
            if zone_learning_enabled is not None:
                if (not isinstance(zone_learning_enabled, torch.Tensor)
                        or tuple(zone_learning_enabled.shape) != (self.n_columns,)
                        or zone_learning_enabled.dtype != torch.bool):
                    raise ValueError("organism_context zone_learning_enabled must be a boolean zone vector")
            zone_nmda = organism_context.get("zone_nmda_gain")
            zone_h2s = organism_context.get("zone_h2s_occupancy")
            if (zone_nmda is None) != (zone_h2s is None):
                raise ValueError("zone H2S occupancy and NMDA gain must be supplied together")
            for name, vec, low, high in (("zone_nmda_gain", zone_nmda, 0.1, 2.0),
                                         ("zone_h2s_occupancy", zone_h2s, 0.0, 1.0)):
                if vec is not None and (not isinstance(vec, (tuple, list))
                        or len(vec) != self.n_columns
                        or any(isinstance(v, bool) or not isinstance(v, (int, float))
                               or not math.isfinite(v) or not low <= v <= high for v in vec)):
                    raise ValueError(f"organism_context {name} must be a bounded per-zone scalar vector")
            p_release = float(organism_context["p_release"])
            # Tonic NE concentration is not a phasic LC event. Use a distinct
            # measured field when a producer supplies one; otherwise no phasic
            # reset signal is asserted.
            ne_phasic = float(organism_context.get("ne_phasic", 0.0))
            is_sleep_tick = bool(organism_context["is_sleep_tick"])
            learning_enabled = bool(organism_context["learning_enabled"])
            # Integrated physiology owns the continuous plasticity gate.
            # Keep the argument as compatibility fallback for older contexts.
            if "f_mod" in organism_context:
                context_f_mod = float(organism_context["f_mod"])
                if not math.isfinite(context_f_mod) or context_f_mod < 0.0:
                    raise ValueError("organism_context f_mod must be finite and nonnegative")
                f_mod = context_f_mod
            # Read the same small chemical vector before committing the clock.
            # This reuses the existing host transport, rather than adding one
            # transfer per zone or accepting invalid state until Mesh rejects.
            zone_atp_values, zone_ado_values, zone_learning_values, zone_f_mod_values = (
                _zone_context_host_values(zone_atp_ctx, zone_ado_ctx, zone_f_mod,
                                          zone_learning_enabled))
            if not all(math.isfinite(v) for v in (*zone_atp_values, *zone_ado_values)):
                raise ValueError("organism_context zone_atp and zone_ado must be finite")
            # Mesh stores ATP/ADO as FP32, while each local owner may be
            # narrower. Reject overflow before fill_ or float32 transport.
            fp32_max = torch.finfo(torch.float32).max
            for col, atp, ado in zip(self.columns, zone_atp_values, zone_ado_values):
                if (abs(atp) > min(fp32_max, torch.finfo(col.pyr.energy.dtype).max)
                        or abs(ado) > min(fp32_max, torch.finfo(col.pyr.ado_i.dtype).max)):
                    raise ValueError("organism_context zone_atp and zone_ado must fit physical state dtype")
            raw_zone_load = organism_context.get("zone_load")
            if raw_zone_load is not None and (
                    not isinstance(raw_zone_load, torch.Tensor)
                    or raw_zone_load.is_complex()
                    or raw_zone_load.shape != (self.n_columns,)):
                raise ValueError(f"zone_load must have shape ({self.n_columns},)")
            # Chemical scalars are copied into column and mesh state. Reject
            # NaN/Inf before any owner mutation, not after a partial tick.
            if any(not math.isfinite(float(value)) for value in organism_context.values()
                   if isinstance(value, (int, float)) and not isinstance(value, bool)):
                raise ValueError("organism_context scalar chemistry must be finite")
            if bool(organism_context.get("mesh_ne_surprise_gain_enabled", True)):
                if (float(organism_context.get("ne_baseline", .3)) <= 0.0
                        or float(organism_context.get("ne", organism_context.get("ne_baseline", .3))) < 0.0):
                    raise ValueError("Mesh NE reference and level must be positive/nonnegative")
            sleep_gains = organism_context.get("scco_sleep_gains")
            if sleep_gains is not None and (
                    not isinstance(sleep_gains, (list, tuple))
                    or len(sleep_gains) != self.n_columns
                    or any(not isinstance(pair, (list, tuple)) or len(pair) != 2
                           or any(not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in pair)
                           for pair in sleep_gains)):
                raise ValueError("scco_sleep_gains must contain a finite pair per zone")
        if not math.isfinite(float(f_mod)):
            raise ValueError("cortical f_mod must be finite")
        if domain_tag is not None and not isinstance(domain_tag, str):
            raise ValueError("domain_tag must be a string")
        finite_inputs = [torch.isfinite(x_in).all()]
        if broadcast is not None:
            if (not torch.is_tensor(broadcast) or broadcast.is_complex()
                    or tuple(broadcast.shape) != (self.neurons_per_column,)):
                raise ValueError("broadcast must be a real per-neuron vector")
            finite_inputs.append(torch.isfinite(broadcast.to(x_in.device)).all())
        if routing_bias is not None:
            if (not torch.is_tensor(routing_bias) or routing_bias.is_complex()
                    or tuple(routing_bias.shape) != (self.n_columns,)):
                raise ValueError("routing_bias must be a real per-column vector")
            # route_top_k_columns converts bias to the raw-logit dtype.
            # Check this conversion, not the wider caller representation.
            matmul_dtype = self.w_router.dtype
            if (x_in.device.type in ("cpu", "cuda")
                    and torch.is_autocast_enabled(x_in.device.type)
                    and matmul_dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and x_in.dtype in (torch.float16, torch.bfloat16, torch.float32)):
                matmul_dtype = torch.get_autocast_dtype(x_in.device.type)
            logit_dtype = torch.promote_types(matmul_dtype, self.homeostatic_expert_theta.dtype)
            finite_inputs.append(torch.isfinite(routing_bias.to(device=x_in.device,
                                                                  dtype=logit_dtype)).all())
        if external and raw_zone_load is not None:
            finite_inputs.append(torch.isfinite(raw_zone_load.to(device=x_in.device, dtype=torch.float32)).all())
        if not bool(torch.stack(finite_inputs).all()):
            raise ValueError("cortical input, broadcast, routing bias and zone_load must be finite")
        if x_in.dim() == 1:
            x_in = x_in.unsqueeze(0)
        if external:
            self.global_clock_tick = int(organism_context["tick"])
        else:
            self.global_clock_tick += 1
        if external:
            learn = learn and learning_enabled
            missed_ticks = max(0, self.global_clock_tick - previous_clock_tick - 1)
            if missed_ticks:
                # The integrated clock can advance while this cortex is not
                # called. Age silent synaptic dynamics across that gap once;
                # do not invent learning or weight decay without per-tick
                # evidence for the skipped interval.
                gap_ms = missed_ticks * float(self.columns[0].pyr.cfg.dt)
                for col in self.columns:
                    col._advance_synaptic_clock(
                        torch.zeros_like(col.w_ff.z_pre),
                        torch.zeros_like(col.w_fb.z_pre),
                        torch.zeros_like(col.w_rec.z_pre),
                        torch.zeros_like(col.pyr.v_s),
                        decay_weights=False, plasticity_enabled=False,
                        dt_ms=gap_ms,
                    )
            scalars = {key: value for key, value in organism_context.items()
                       if key not in ("zone_atp", "zone_ado", "zone_load",
                                      "zone_f_mod", "zone_learning_enabled",
                                      "zone_nmda_gain", "zone_h2s_occupancy")}
            a1_gains = [1.0 / (1.0 + (ado / 0.35) ** 2) for ado in zone_ado_values]
            for cid, col in enumerate(self.columns):
                atp = float(zone_atp_values[cid])
                ado = float(zone_ado_values[cid])
                local_learning = (zone_learning_values[cid]
                                  if zone_learning_values is not None else learning_enabled)
                col._mod_ctx = dict(scalars, learning_enabled=local_learning,
                                    lambda_atp=1.0 - atp,
                                    p_rel=p_release, a1_gain=a1_gains[cid],
                                    is_sleep_tick=is_sleep_tick, clock_tick=self.global_clock_tick)
                if zone_nmda is not None:
                    col._mod_ctx["nmda_gain"] = float(zone_nmda[cid])
                    col._mod_ctx["h2s_receptor_occupancy"] = float(zone_h2s[cid])
                if "scco_sleep_gains" in scalars:
                    col._mod_ctx["scco_basal_gain"], col._mod_ctx["scco_apical_gain"] = scalars["scco_sleep_gains"][cid]
                col.pyr.energy.fill_(atp)
                col.pyr.ado_i.fill_(ado)
                col.pyr.external_energy = True
                for syn in (col.w_ff, col.w_rec, col.w_fb):
                    syn.externally_clocked = True
        else:
            zone_learning_values = zone_f_mod_values = None
            # Returning to the old API releases v20 ownership, without touching
            # independently supplied legacy chemical contexts.
            for col in self.columns:
                ctx = getattr(col, "_mod_ctx", None)
                if isinstance(ctx, dict) and "clock_tick" in ctx:
                    col._mod_ctx = {}
                    col.pyr.external_energy = False
                    for syn in (col.w_ff, col.w_rec, col.w_fb):
                        syn.externally_clocked = False

        route_options = {}
        if routing_bias is not None:
            route_options["routing_bias"] = routing_bias
        if route_lock_ids is not None:
            route_options["forced_expert_ids"] = route_lock_ids
        # Keep the no-argument hook compatible with diagnostic/test providers;
        # the caller input owns the device for this forward pass.
        previous_col_spikes = {
            cid: spikes.to(device=x_in.device)
            for cid, spikes in self._previous_tick_col_spikes().items()
        }
        active_ids, gate_weights = self.route_top_k_columns(
            x_in, domain_tag=domain_tag, k=k_active,
            previous_col_spikes=previous_col_spikes, **route_options)
        gate_values = gate_weights.detach().cpu().tolist()

        if external:
            zero_x = torch.zeros_like(x_in)
            zero_post = torch.zeros_like(self.columns[0].pyr.v_s)
            for cid, col in enumerate(self.columns):
                if cid not in active_ids:
                    # Dormancy is not permission to override a closed local
                    # energy/plasticity gate. Physical traces still age.
                    local_learn = learn and (zone_learning_values[cid]
                                             if zone_learning_values is not None else learning_enabled)
                    col._advance_synaptic_clock(zero_x, zero_post,
                                                zero_post, zero_post,
                                                decay_weights=local_learn,
                                                plasticity_enabled=local_learn,
                                                dt_ms=float(col.pyr.cfg.dt))
                    col.tick_ladder.tick = self.global_clock_tick - 1
                    col.tick_ladder.step(is_sleep_tick=is_sleep_tick,
                                         lambda_atp=col._mod_ctx["lambda_atp"])


        combined_s = torch.zeros(x_in.shape[0], self.neurons_per_column, device=x_in.device)
        zone_spikes = torch.zeros(
            self.n_columns, x_in.shape[0], self.neurons_per_column,
            dtype=combined_s.dtype, device=x_in.device)
        zone_afferents = (x_in.new_zeros(self.n_columns, *x_in.shape)
                          if getattr(self, "capture_zone_afferents", False) else None)
        cell_contacts = {} if getattr(self, "capture_cell_contacts", False) else None
        integration = getattr(self, "_query_integration", None)
        voltage_rows = {} if integration is not None else None
        zone_prediction_error = torch.zeros(
            self.n_columns, dtype=torch.float32, device=x_in.device)
        refractory_dwell_by_zone: Dict[int, Optional[Dict[str, object]]] = {}
        combined_l5 = None
        combined_formal_l5 = None
        som_errs: List[float] = []
        ap_errs: List[float] = []
        ca_fracs: List[float] = []
        flop_effs: List[float] = []
        recurrent_edge_keys: List[Tuple[int, int]] = []
        recurrent_drive_norms: List[torch.Tensor] = []
        workspace_broadcast_norms: List[torch.Tensor] = []
        # Every active zone in this tick must read the same prior-tick state.
        # Keep the dictionary snapshot because the loop below replaces entries
        # as each active zone produces its current spikes.
        rehydrated_now = 0

        # A dormant zone's event may still be read by neighbours on this
        # tick, but must not persist as its local recurrent input next tick.
        for cid, col in enumerate(self.columns):
            if cid not in active_ids and hasattr(col, "_last_s"):
                col._last_s = torch.zeros_like(col._last_s)

        for cid in active_ids:
            # 1. Аналитическая регидратация колонки из Cold State при пробуждении (lab2.txt P1/P2, F#79)
            delta_t = self.global_clock_tick - self.column_last_active_tick[cid]
            if delta_t > 1:
                self._analytically_rehydrate_column(cid, delta_t)
                rehydrated_now += 1
            self.column_last_active_tick[cid] = self.global_clock_tick

            col = self.columns[cid]
            w_g = gate_values[cid]

            # Read every configured incoming edge. For small test topologies,
            # modulo arithmetic can map the two offsets to the same source;
            # preserve order while avoiding duplicate transmission/plasticity.
            pred_sources = tuple(dict.fromkeys((
                (cid - 1) % self.n_columns,
                (cid - 2) % self.n_columns,
            )))
            incoming_connectors = []
            x_fb_32 = torch.zeros(
                x_in.shape[0], self.neurons_per_column, device=x_in.device)
            delay_ring = getattr(self, "_delay_ring", None)
            use_hetero_delay = (
                delay_ring is not None
                and getattr(self, "inter_column_delay_mode", "one_tick") == "heterogeneous"
            )
            if use_hetero_delay:
                from .delay_ring import deterministic_edge_delay
            for pred_src in pred_sources:
                conn_32 = self.inter_column_32x32.get((pred_src, cid))
                if conn_32 is None:
                    continue
                if use_hetero_delay:
                    edge_delay = deterministic_edge_delay(
                        pred_src, cid, int(getattr(self, "max_inter_column_delay", 16))
                    )
                    delayed_event, observed = delay_ring.read_delayed(
                        int(self.global_clock_tick), pred_src, edge_delay,
                        dtype=x_in.dtype, device=x_in.device,
                    )
                    if not observed or delayed_event is None:
                        continue
                    source_event = delayed_event
                else:
                    source_event = previous_col_spikes[pred_src].to(x_in.device)
                x_fb_32 = x_fb_32 + conn_32.forward(source_event)
                incoming_connectors.append((pred_src, conn_32, source_event))
                recurrent_edge_keys.append((pred_src, cid))
                flop_effs.append(conn_32.last_flop_efficiency)
            if not incoming_connectors:
                flop_effs.append(0.84)
            if self.collect_telemetry:
                recurrent_drive_norms.append(x_fb_32.detach().float().norm())

            if broadcast is not None:
                workspace_drive = broadcast.to(x_fb_32).unsqueeze(0)
                if self.collect_telemetry:
                    workspace_broadcast_norms.append(workspace_drive.detach().float().norm())
                x_fb_32 = x_fb_32 + workspace_drive

            if per_zone_x_ff is not None:
                if (not torch.is_tensor(per_zone_x_ff) or not per_zone_x_ff.is_floating_point()
                        or per_zone_x_ff.ndim not in (2, 3)
                        or per_zone_x_ff.shape[0] != self.n_columns
                        or per_zone_x_ff.shape[-1] != self.n_in
                        or not bool(torch.isfinite(per_zone_x_ff).all())):
                    raise ValueError("per_zone_x_ff must be finite [Z, n_in] or [Z, B, n_in]")
                zone_x_ff = per_zone_x_ff[cid].to(device=x_in.device, dtype=x_in.dtype)
                if zone_x_ff.ndim == 1:
                    zone_x_ff = zone_x_ff.unsqueeze(0)
                if zone_x_ff.shape[0] != x_in.shape[0]:
                    zone_x_ff = zone_x_ff.expand(x_in.shape[0], -1)
            else:
                zone_x_ff = x_in

            col_out: ColumnOut = col.step(
                x_ff=zone_x_ff,
                x_fb=x_fb_32,
                f_mod=(zone_f_mod_values[cid] if zone_f_mod_values is not None else f_mod) * w_g,
                vip_mod=0.35 * w_g,
                learn=learn,
                capture_refractory_dwell=capture_refractory_dwell,
                **({"capture_cell_contacts": True} if cell_contacts is not None else {}),
                **({"integration_trace": (integration.setdefault(cid, {}), int(self.global_clock_tick))}
                   if integration is not None else {}),
            )
            if voltage_rows is not None:
                voltage_rows[cid] = col_out.voltage_rows
            if cell_contacts is not None:
                cell_contacts[cid] = col_out.cell_contacts
            zone_spikes[cid] = col_out.s.detach()
            if zone_afferents is not None:
                zone_afferents[cid].copy_(col._last_x_ff.detach())
            if capture_refractory_dwell:
                summary = getattr(col_out, "refractory_dwell_summary", None)
                refractory_dwell_by_zone[int(cid)] = (
                    {**summary, "tick_id": int(self.global_clock_tick)}
                    if isinstance(summary, dict) else None)
            # Use the current basal prediction residual, not the dendrite's
            # last training-only diagnostic (which can be stale in inference).
            # This is bounded by the binary spike and normalized firing rate.
            predicted_rate = col_out.rate_d.detach().float() / max(
                float(col.pyr.cfg.phi_max), 1e-8)
            zone_prediction_error[cid] = (
                col_out.s.detach().float() - predicted_rate
            ).abs().mean().clamp(0.0, 1.0)
            self._last_col_spikes[cid] = col_out.s.detach()
            if getattr(self, "_delay_ring", None) is not None and cid == active_ids[-1]:
                self._delay_ring.push_tick(
                    int(self.global_clock_tick),
                    {int(z): zone_spikes[int(z)] for z in active_ids},
                )

            for pred_src, conn_32, source_event in incoming_connectors:
                edge_learning_allowed = learn
                edge_f_mod = f_mod * w_g
                if zone_learning_values is not None:
                    source_allowed = zone_learning_values[pred_src]
                    target_allowed = zone_learning_values[cid]
                    edge_learning_allowed = (
                        edge_learning_allowed and source_allowed and target_allowed)
                if zone_f_mod_values is not None:
                    edge_f_mod = min(zone_f_mod_values[pred_src], zone_f_mod_values[cid]) * w_g
                if edge_learning_allowed:
                    conn_32.local_stdp_step(
                        source_event.to(col_out.s.device), col_out.s,
                        f_mod=edge_f_mod)

            combined_s = combined_s + w_g * col_out.s
            if combined_l5 is None:
                combined_l5 = w_g * col_out.l5_drive
            else:
                combined_l5 = combined_l5 + w_g * col_out.l5_drive
            formal_l5_drive = getattr(col_out, "formal_l5_drive", None)
            if isinstance(formal_l5_drive, torch.Tensor):
                if combined_formal_l5 is None:
                    combined_formal_l5 = w_g * formal_l5_drive
                else:
                    combined_formal_l5 = combined_formal_l5 + w_g * formal_l5_drive

            if getattr(col.dendrite, "last_somatic_fep_error_available", False):
                som_errs.append(float(col.dendrite.last_somatic_fep_error))
            if getattr(col.dendrite, "last_apical_fep_error_available", False):
                ap_errs.append(float(col.dendrite.last_apical_fep_error))
            ca_fracs.append(float(col.dendrite.last_ca_spike_fraction))

        if combined_l5 is None:
            raise RuntimeError(
                "no active column produced an L5 drive; the mesh cannot be "
                "integrated from an empty cortical output")
        mean_som = sum(som_errs) / max(1, len(som_errs))
        mean_ap = sum(ap_errs) / max(1, len(ap_errs))
        mean_flop_eff = sum(flop_effs) / float(max(1, len(flop_effs)))

        # Оцениваем дискретный бинарный барьер ошибки (All-or-None Surprise Pin, upgrade12.txt #1)
        top_w = gate_values[active_ids[0]]
        second_w = gate_values[active_ids[1]] if len(active_ids) > 1 else 0.25
        zone_prediction_error_values = zone_prediction_error.detach().cpu().tolist()
        current_prediction_error = (
            sum(float(zone_prediction_error_values[cid]) for cid in active_ids)
            / float(max(1, len(active_ids)))
        )
        disc_check = self.discrete_pc_barrier.evaluate_discrete_pin_and_stranger_check(
            continuous_error=current_prediction_error + mean_ap,
            primary_synaptic_support=top_w,
            stranger_contrast_support=second_w,
        )

        # Обновляем параллельный контур Bio-RWKV (Astro-NMDA Linear Recurrence) за O(1) памяти
        bio_metric_tensors = []
        bio_rwkv_telemetry: Optional[Dict[str, object]] = (
            {"enabled": bool(self.enable_bio_rwkv)} if self.collect_telemetry else None)
        if self.collect_telemetry:
            bio_metric_tensors.append(x_in[0].detach().float().norm())
        if self.enable_bio_rwkv:
            rwkv_step = self.bio_rwkv.step(
                x_t=x_in[0],
                surprise_f=current_prediction_error + mean_ap,
                discrete_surprise_pin=int(disc_check["discrete_surprise_pin"]),
                ne_phasic=(ne_phasic if external else
                           0.0),
                learn=learn,
            )
            ap_ctx = rwkv_step["apical_context_vec"]
            # Модулируем апикальный потенциал активных колонок макро-волной Bio-RWKV (не трогая базальный вход!)
            ap_scalar = ap_ctx.detach().mean() * 8.0
            apical_delta_norms = [] if self.collect_telemetry else None
            apical_clamp_fractions = [] if self.collect_telemetry else None
            for cid in active_ids:
                v_a = self.columns[cid].pyr.v_a
                shifted_v_a = (v_a + ap_scalar).clamp(-85.0, -35.0)
                if self.collect_telemetry:
                    apical_delta_norms.append((shifted_v_a - v_a).detach().float().norm())
                    apical_clamp_fractions.append(
                        ((v_a + ap_scalar < -85.0) | (v_a + ap_scalar > -35.0))
                        .detach().float().mean())
                self.columns[cid].pyr.v_a = shifted_v_a
            if self.collect_telemetry:
                bio_metric_tensors.extend((
                    rwkv_step["raw_rwkv_wave"].detach().float().norm(),
                    ap_ctx.detach().float().norm(),
                    ap_scalar.detach().reshape(()),
                    torch.stack(apical_delta_norms).mean(),
                    torch.stack(apical_clamp_fractions).mean(),
                ))
                bio_rwkv_telemetry.update({
                    "flush_mode": str(rwkv_step["flush_mode"]),
                    "arbitration_mode": str(rwkv_step["arbitration_mode"]),
                    "arbitration_effective_source": str(
                        rwkv_step["arbitration_effective_source"]),
                    "dht_exact_vector_present": bool(
                        rwkv_step["dht_exact_vector_present"]),
                })

        chemical_snapshot = None
        if external:
            zone_state = _pack_mesh_chemical_snapshot(
                organism_context["zone_atp"], organism_context["zone_ado"],
                raw_zone_load, x_in.device)
            global_state = {
                key: float(value)
                for key, value in organism_context.items()
                if key not in ("tick", "time_ms", "zone_atp", "zone_ado", "zone_load",
                               "ne_baseline", "alpha2a_reference_tonus")
                and isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            chemical_snapshot = MeshChemicalSnapshot(
                tick_id=self.global_clock_tick,
                phase=str(organism_context.get("phase", "unknown")),
                global_state=global_state,
                zone_state=zone_state,
                reference_state={
                    "ne": float(organism_context.get("ne_baseline", 0.3)),
                    "alpha2a_tonus": float(
                        organism_context.get("alpha2a_reference_tonus", 0.0)),
                },
                mesh_phasic_da_enabled=bool(organism_context.get("mesh_phasic_da_enabled", True)),
            )
        mesh_pattern = self.synaptic_mesh.integrate(
            spikes_by_zone=zone_spikes,
            zone_weights=gate_weights,
            chemistry=chemical_snapshot,
            tick_id=self.global_clock_tick,
            capture_eligibility=bool(capture_mesh_eligibility),
            prediction_error_by_zone=zone_prediction_error,
            enable_ne_surprise_gain=(
                bool(organism_context.get("mesh_ne_surprise_gain_enabled", True))
                if external else True
            ),
            sparse_projection=bool(getattr(self, "sparse_mesh_projection", False)),
        )
        # `combined_spikes` now means the mesh's recurrent population pattern,
        # not a sum of independent cortical-zone outputs.
        combined_s = mesh_pattern.activity
        cell_mass = None
        if cell_contacts is not None or voltage_rows is not None:
            from ..cognition.language.cell_binding import source_mass
            cell_mass = source_mass(
                zone_spikes[:, 0], self.synaptic_mesh.zone_targets,
                self.synaptic_mesh.zone_connection_weights, combined_s[0],
                mesh_pattern.final_source[0])
        recurrent_telemetry = None
        if self.collect_telemetry:
            # Collect small scalar diagnostics in one device-to-host transfer per
            # organism tick, avoiding per-zone CUDA synchronization in generation.
            recurrent_metric_tensors = [
                (torch.stack(recurrent_drive_norms).mean() if recurrent_drive_norms
                 else x_in.new_zeros(())),
                (torch.stack(workspace_broadcast_norms).mean() if workspace_broadcast_norms
                 else x_in.new_zeros(())),
                *bio_metric_tensors,
            ]
            recurrent_metric_tensor = torch.stack([
                value.reshape(()) for value in recurrent_metric_tensors
            ]).detach()
            if chemical_snapshot is None:
                zone_chemistry_for_trace = torch.zeros(
                    self.n_columns, 3, dtype=torch.float32, device=x_in.device)
            else:
                zone_chemistry_for_trace = chemical_snapshot.zone_state.to(
                    device=x_in.device, dtype=torch.float32)
            winner_ids = mesh_pattern.winner_zone.to(device=x_in.device, dtype=torch.long)
            winner_valid = winner_ids >= 0
            winner_one_hot = torch.nn.functional.one_hot(
                winner_ids.clamp_min(0), num_classes=self.n_columns).to(torch.float32)
            winner_fraction = (winner_one_hot * winner_valid.unsqueeze(-1)).mean(dim=(0, 1))
            zone_spike_values = zone_spikes.detach().float()
            zone_metric_tensor = torch.stack((
                gate_weights.to(device=x_in.device, dtype=torch.float32),
                zone_spike_values.reshape(self.n_columns, -1).norm(dim=1),
                (zone_spike_values != 0.0).float().mean(dim=(1, 2)),
                zone_chemistry_for_trace[:, 0],
                zone_chemistry_for_trace[:, 1],
                zone_chemistry_for_trace[:, 2],
                mesh_pattern.local_chemical_gain.to(device=x_in.device, dtype=torch.float32),
                winner_fraction,
                zone_prediction_error,
                mesh_pattern.ne_surprise_gain_by_zone.to(
                    device=x_in.device, dtype=torch.float32),
            ), dim=1).detach()
            # Keep zonal diagnostics in the same device-to-host transfer as global
            # tick diagnostics; per-zone attribution must not add CUDA sync points.
            packed_metrics = torch.cat((
                recurrent_metric_tensor,
                zone_metric_tensor.reshape(-1),
            )).cpu().tolist()
            recurrent_count = int(recurrent_metric_tensor.numel())
            recurrent_metrics = packed_metrics[:recurrent_count]
            zone_metric_values = packed_metrics[recurrent_count:]
            zone_metric_rows = [zone_metric_values[offset:offset + 10]
                                for offset in range(0, len(zone_metric_values), 10)]
            bio_metrics = recurrent_metrics[2:]
            bio_rwkv_telemetry["input_norm"] = float(bio_metrics[0])
            if self.enable_bio_rwkv:
                (bio_rwkv_telemetry["raw_output_norm"],
                 bio_rwkv_telemetry["apical_context_norm"],
                 bio_rwkv_telemetry["apical_scalar_offset"],
                 bio_rwkv_telemetry["apical_delta_norm_mean"],
                 bio_rwkv_telemetry["apical_clamped_fraction_mean"]) = map(float, bio_metrics[1:])
            active_zone_set = set(int(zone_id) for zone_id in active_ids)
            zone_channels = [{
                "zone_id": int(zone_id),
                "zone_name": str(self.columns[zone_id].name),
                "active": zone_id in active_zone_set,
                "router_weight": float(row[0]),
                "spike_norm": float(row[1]),
                "spike_fraction": float(row[2]),
                "atp": float(row[3]),
                "ado": float(row[4]),
                "load": float(row[5]),
                "mesh_chemical_gain": float(row[6]),
                "mesh_winner_fraction": float(row[7]),
                "prediction_error": float(row[8]),
                "mesh_ne_surprise_gain": float(row[9]),
            } for zone_id, row in enumerate(zone_metric_rows)]
            global_chemistry_trace = {}
            if chemical_snapshot is not None:
                global_chemistry_trace = {
                    key: value for key, value in chemical_snapshot.global_state.items()
                    if key in ("da", "da_phasic", "ne", "ach", "ht", "p_release", "f_mod",
                               "nmda_gain", "d1_nmda_boost", "d2_flexibility",
                               "network_reset", "snr_boost", "gaba_tonic")
                }
            recurrent_telemetry = {
                "connector_edges_available": int(len(self.inter_column_32x32)),
                "connector_edges_read": int(len(recurrent_edge_keys)),
                "connector_edges_used": [list(edge) for edge in recurrent_edge_keys],
                "connector_drive_norm_mean": float(recurrent_metrics[0]),
                "workspace_broadcast_norm_mean": float(recurrent_metrics[1]),
                "global_chemistry": global_chemistry_trace,
                "mesh_phasic_da_enabled": (
                    chemical_snapshot.mesh_phasic_da_enabled
                    if chemical_snapshot is not None else None),
                "zone_channels": zone_channels,
                "bio_rwkv": bio_rwkv_telemetry,
                "synaptic_mesh": dict(mesh_pattern.telemetry),
            }
        zone_event_frame = ZoneEventFrame(
            tick_id=self.global_clock_tick,
            active_zone_ids=tuple(active_ids),
            zone_weights=gate_weights.detach().clone(),
            spikes_by_zone=zone_spikes.detach(),
            zone_afferents=zone_afferents,
            cell_contacts=cell_contacts,
            cell_source_mass=cell_mass,
            voltage_rows=voltage_rows,
            chemistry=chemical_snapshot,
            prediction_error_by_zone=zone_prediction_error.detach().clone(),
            mesh_ne_surprise_gain=mesh_pattern.ne_surprise_gain_by_zone.detach().clone(),
            mesh_activity=mesh_pattern.activity.detach(),
            mesh_winner_zones=mesh_pattern.winner_zone.detach(),
            mesh_final_source=mesh_pattern.final_source.detach(),
            mesh_zonal_eligibility=mesh_pattern.zonal_eligibility,
            mesh_recurrent_eligibility=mesh_pattern.recurrent_eligibility,
            refractory_dwell_by_zone=(
                refractory_dwell_by_zone if capture_refractory_dwell else None),
            recurrent_telemetry=recurrent_telemetry,
            router_input=x_in.detach().clone(),
        )

        return MoECortexOut(
            active_expert_ids=active_ids,
            active_expert_names=[self.columns[i].name for i in active_ids],
            gating_weights=gate_weights,
            combined_spikes=combined_s,
            combined_l5_drive=combined_l5,
            mean_somatic_fep_error=round(mean_som, 4),
            mean_apical_fep_error=round(mean_ap, 4),
            discrete_surprise_pin=int(disc_check["discrete_surprise_pin"]),
            active_inference_mode=str(disc_check["action_mode"]),
            lag_dwpli_coherence=round(self.lag_plv_router.last_lag_dwpli, 4),
            rehydrated_columns_count=rehydrated_now,
            mean_ca_plateau_fraction=round(sum(ca_fracs) / max(1, len(ca_fracs)), 4),
            block_sparse_32x32_flop_efficiency=round(mean_flop_eff, 4),
            total_neurons=self.total_neurons,
            active_neurons_this_tick=len(active_ids) * self.neurons_per_column,
            zone_event_frames=(zone_event_frame,),
            mesh_activity=mesh_pattern.activity,
            zone_spikes=zone_spikes.detach(),
            zone_prediction_error=zone_prediction_error.detach().clone(),
            combined_formal_l5_drive=combined_formal_l5,
            stranger_check_available=bool(disc_check["stranger_check_available"]),
            stranger_check_triggered=bool(disc_check["stranger_check_triggered"]),
        )

    def export_dynamic_state_dict(self, include_synapse_matrices: bool = True) -> Dict[str, object]:
        """Снимок ДИНАМИЧЕСКОГО состояния коры (для ветвления луча).

        `include_synapse_matrices=False` пропускает крупные медленные traces
        (`tag`, `spine_age`, `spine_health`, `het_trace`), но сохраняет `u_syn`
        (влияет на effective weight) и `eligibility` (состояние обучения).
        Луч-поиск экспортирует состояние для каждого луча на каждом токене
        (до ~768 экспортов за генерацию) — это и был источник «генерация жрёт
        21 ГБ RAM»: приватная память процесса раздувалась аллокационным
        шумом, хотя живых тензоров почти не появлялось (замер 16.11: +4.6 ГБ
        при 3 новых тензорах на 0.11 МБ).

        Пропущенные traces не влияют на прямой проход, а в обычной генерации
        обучение выключено. `u_syn`, chemistry, eligibility и RNG остаются
        ветвевыми, поскольку относятся к причинному состоянию траектории.
        """
        paths = self._dynamic_state_paths(include_synapse_matrices)
        return export_runtime_paths(self, paths, pack_synapses=(
            not include_synapse_matrices and _generation_packing_enabled()))

    def _dynamic_state_paths(self, include_synapse_matrices: bool = True) -> List[Tuple]:
        paths: List[Tuple] = []
        synapse_fields = (
            "stp_gain", "u_syn", "eligibility",
            "last_block_emptiness_ratio", "crossover_density", "last_sparseprop_complexity_ops",
            "last_dense_complexity_ops", "cum_useful_macs", "cum_issued_macs",
            "last_useful_nnz", "cumulative_useful_nnz",
            "last_flop_efficiency", "sparseprop_heap", "last_pdsr_open_rows",
            "_pdsr_open_rows_deferred", "last_pdsr_all_closed_samples",
        )
        if not include_synapse_matrices:
            synapse_fields = tuple(
                name for name in synapse_fields
                if name not in _SYNAPSE_MATRIX_DYNAMIC_FIELDS)
        paths = [(name,) for name in (
            "global_clock_tick", "column_last_active_tick", "total_analytic_rehydrations",
            "homeostatic_expert_theta", "expert_activation_counts", "total_routing_steps",
            "_last_col_spikes", "_last_active_ids", "_last_gate_weights",
        )]
        if hasattr(self, "_query_integration"):
            paths.append(("_query_integration",))
        paths.extend(("synaptic_mesh", name) for name in (
            "eligibility", "recurrent_eligibility", "population_state", "last_tick_id",
            "total_steps", "total_updates", "last_update_norm", "last_telemetry",
        ))
        paths.extend(("discrete_pc_barrier", name) for name in (
            "total_checks", "binary_wall_hits", "stranger_check_interventions", "last_action_mode",
        ))
        paths.extend(("lag_plv_router", name) for name in (
            "ptr", "phase_ring", "rate_ring", "ema_im_sum", "ema_abs_im_sum", "ema_im_sq_sum",
            "directed_transfer_matrix", "last_raw_zero_lag_plv", "last_lag_dwpli",
        ))
        paths.extend(("bio_rwkv", name) for name in (
            "num_state", "den_state", "max_log_state", "attractor_fatigue_trace",
            "current_macro_context", "ema_cos_sim", "last_cos_derivative", "graded_flushes_count",
            "hard_flushes_count", "in_dht_override_state", "hysteresis_chatter_prevented",
            "archived_topic_snapshots", "consolidated_topic_summaries", "sleep_consolidations_count",
            "total_steps", "topic_flushes_triggered", "dht_bypass_count", "dht_probe_triggers",
            "last_denominator_mean", "last_sharpness_ratio", "last_arbitration_mode",
        ))
        for key in self.inter_column_32x32:
            paths.extend(("inter_column_32x32", key, name) for name in (
                "last_flop_efficiency", "last_active_tiles", "last_execution_mode",
            ))

        neuron_fields = (
            "v_s", "v_d", "v_a", "theta", "refr", "ca", "energy", "ado_i", "allo", "noise",
            "m_gate", "m_baseline", "r_ip", "ip_gain", "theta_base", "met_gain", "last_i_ff",
            "last_i_fb", "last_i_inh", "last_i_inh_soma", "last_i_inh_apical",
            "_spikes_hist", "down_phase_mask",
            "last_down_phase_fraction", "cum_gated_energy_saved", "cum_total_ticks", "apical_error",
        )
        dendrite_fields = (
            "branch_v", "plateau", "bap_time", "bursts", "_last_branch_act", "_last_on",
            "_last_somatic_pred", "_last_somatic_target", "theta_ca", "theta_ca_base",
            "_ca_fraction_last", "last_somatic_fep_error",
            "last_somatic_fep_error_available", "last_apical_fep_error",
            "last_apical_fep_error_available",
        )
        for cid, col in enumerate(self.columns):
            paths.extend(("columns", cid, name) for name in ("w_pv_in", "w_sst_in"))
            paths.extend(("columns", cid, name) for name in (
                "pv", "sst", "vip", "v_pv", "v_sst", "v_vip", "vip_drive", "_last_s",
                "_last_x_ff", "_last_x_fb", "_last_x_rec", "_last_transition_available",
                "_last_ff_transmission_gate", "_last_fb_transmission_gate",
                "_last_rec_transmission_gate",
                "_trace_ring", "_trace_ring_tick_id", "_trace_ring_ptr",
                "_last_sst_gate", "_loc_act_mean", "_loc_act_prev1",
                "_loc_act_prev2", "_loc_c0", "_loc_c1", "_loc_c2", "local_sigma", "last_phase1_stats",
                "last_local_plasticity_gain", "_hipp_in", "_last_resid", "_vol_eject",
                "_no_ltp_field", "pathology_state", "pathology_state_restore_status",
                "last_pathology_report",
                "last_background_stats",
            ))
            paths.extend(("columns", cid, "pyr", name) for name in neuron_fields)
            paths.append(("columns", cid, "pyr", "_noise_streams"))
            paths.append(("columns", cid, "pyr", "last_scco_ca_removed"))
            paths.extend(("columns", cid, "dendrite", name) for name in dendrite_fields)
            paths.append(("columns", cid, "astrocyte", "ca"))
            paths.extend(("columns", cid, "lfp", name) for name in (
                "layer_lfp", "history", "ephaptic_mv",
            ))
            paths.extend(("columns", cid, "tick_ladder", name) for name in (
                "tick", "lambda_atp", "total_var_updates", "total_dense_equivalent",
            ))
            paths.extend(("columns", cid, "minicolumn_hierarchy", name) for name in (
                "tile_tier", "tile_silence", "tile_t_sleep", "v_sleep", "g_ampa_sleep",
                "g_nmda_sleep", "g_gaba_sleep", "adapt_sleep", "cum_dense_var_ops",
                "tile_sleep_conductances_known", "pending_wakeup_v", "pending_wakeup_adapt",
                "pending_wakeup_valid", "last_wakeup", "cum_actual_var_ops",
                "total_exact_wakeups", "measured_exact_wakeup_neurons",
                "measured_state_vars_touched", "measured_synaptic_rows_updated",
                "measured_synaptic_weight_updates", "measured_neuron_updates",
                "last_causal_cone_check", "_causal_ticks_since_check",
            ))
            for synapse_name in ("w_ff", "w_fb", "w_rec"):
                paths.extend(("columns", cid, synapse_name, name) for name in synapse_fields)
        if getattr(self, "integrated_clock_enabled", False):
            for cid, col in enumerate(self.columns):
                paths.extend(("columns", cid, name) for name in ("_mod_ctx", "_bcm_post_activity"))
                paths.append(("columns", cid, "pyr", "external_energy"))
                for synapse_name in ("w_ff", "w_fb", "w_rec"):
                    syn = getattr(col, synapse_name)
                    fields = ["externally_clocked", "learning_enabled", "theta_m", "_tag_ref_ready",
                              "tag", "z_pre", "z_post", "r_err", "r_pre",
                              "spine_age", "spine_health", "chabc_window_ticks"]
                    if getattr(syn, "enable_het_syn", False):
                        fields += ["het_trace", "tau_syn_het", "pre_isi_ema", "pre_silence_ticks"]
                    if not include_synapse_matrices:
                        fields = [name for name in fields
                                  if name not in _SYNAPSE_MATRIX_DYNAMIC_FIELDS]
                    paths.extend(("columns", cid, synapse_name, name) for name in fields)
        return paths

    def load_dynamic_state_dict(self, state: Dict[str, object], *, generator_memo=None) -> None:
        load_runtime_paths(self, state, reuse_current_tensors=True, generator_memo=generator_memo)

    def export_state_dict(self, reuse_tensors: bool = False,
                         versions: Optional[Dict[int, Tuple[torch.Tensor, int]]] = None
                         ) -> Dict[str, object]:
        """All weights, neuron compartments, synapses, clocks and routing state.

        `reuse_tensors=True` — ЛЁГКИЙ режим: крупные тензоры не клонируются
        (в read-only оценке они не меняются). Именно здесь живут буферы
        обучения синапсов — 1.57 ГБ на модель.
        """
        return {"runtime_version": 2,
                "state": export_runtime_tree(self, reuse_tensors=reuse_tensors,
                                             _versions=versions)}

    def load_state_dict(self, state: Dict[str, object],
                        remove_missing_attributes: bool = False,
                        versions: Optional[Dict[int, Tuple[torch.Tensor, int]]] = None,
                        adopt_checkpoint_tensors: bool = False,
                        copy_checkpoint_tensors: bool = False, *, generator_memo=None) -> None:
        if "state" not in state:
            raise ValueError("MoE snapshot is missing its complete runtime tree")
        # `_reuse_current_tensors=True` — восстановление идёт В ЖИВЫЕ тензоры
        # (копирование внутрь), а не подменой их клонами. Без этого флага
        # лёгкий снимок (крупные тензоры без клона) при откате всё равно
        # клонировался бы целиком — 1.76 ГБ вместо нуля.
        runtime_version = int(state.get("runtime_version", 1))
        load_runtime_tree(self, state["state"],
                          _generator_memo=generator_memo,
                          _reuse_current_tensors=True,
                          _remove_missing_attributes=remove_missing_attributes,
                          _adopt_checkpoint_tensors=adopt_checkpoint_tensors,
                          _copy_checkpoint_tensors=copy_checkpoint_tensors)
        if runtime_version < 2:
            self.migrate_metabolic_down_phase_config()
        else:
            for column in self.columns:
                if not hasattr(column.pyr, "enable_elif_metabolic_gate"):
                    column.pyr.enable_elif_metabolic_gate = True
        if versions is not None:
            verify_runtime_tensor_versions(versions)

    def routing_telemetry(self) -> Dict[str, object]:
        # Pack all N_zones counts into 1 D2H transfer (N_zones+1 -> 1 sync).
        counts_host = self.expert_activation_counts.detach().cpu().tolist()
        total_calls = max(1, int(sum(counts_host)))
        zone_keys = stable_zone_state_keys(col.name for col in self.columns)
        dist = {
            zone_keys[i]: float(counts_host[i]) / total_calls
            for i in range(self.n_columns)
        }
        mean_flop = sum(c.last_flop_efficiency for c in self.inter_column_32x32.values()) / max(
            1, len(self.inter_column_32x32)
        )
        ref_inv = self.lag_plv_router.verify_reference_sweep_invariance()
        return {
            "total_columns": self.n_columns,
            "neurons_per_column": self.neurons_per_column,
            "total_cortical_neurons": self.total_neurons,
            "total_dendritic_branches": self.total_neurons * self.n_branch_per_neuron,
            "top_k_active": self.top_k_active,
            "zone_identity": [
                {"zone_id": zone_keys[i], "semantic_name": str(self.columns[i].name)}
                for i in range(self.n_columns)
            ],
            "active_neurons_per_tick": self.top_k_active * self.neurons_per_column,
            "dormant_cold_state_saving_fraction": round(1.0 - (self.top_k_active / float(self.n_columns)), 4),
            "total_analytic_rehydrations": self.total_analytic_rehydrations,
            "block_sparse_tile_size": "32x32",
            "mean_block_sparse_32x32_flop_efficiency": round(mean_flop, 4),
            "lag_based_dwpli_mean": round(self.lag_plv_router.last_lag_dwpli, 4),
            "reference_sweep_invariance_check": ref_inv,
            "discrete_pc_wall_hits": self.discrete_pc_barrier.binary_wall_hits,
            "stranger_check_interventions": self.discrete_pc_barrier.stranger_check_interventions,
            "synaptic_mesh": {
                **dict(self.synaptic_mesh.last_telemetry),
                "total_steps": int(self.synaptic_mesh.total_steps),
                "total_updates": int(self.synaptic_mesh.total_updates),
                "last_update_norm": float(self.synaptic_mesh.last_update_norm),
            },
            "bio_rwkv_telemetry": self.bio_rwkv.telemetry(),
            "expert_utilization_distribution": dist,
        }

    def migrate_metabolic_down_phase_config(self) -> List[int]:
        """Enable the v20 cortical gate and return columns changed.

        Older organism snapshots stored the `False` value produced by the
        reset bug. This explicit configuration migration changes no weights.
        """
        changed = []
        for column_index, column in enumerate(self.columns):
            pyr = getattr(column, "pyr", None)
            if pyr is None:
                continue
            if not bool(getattr(pyr, "enable_elif_metabolic_gate", False)):
                changed.append(column_index)
            pyr.enable_elif_metabolic_gate = True
        return changed
