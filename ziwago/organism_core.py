"""Flat composition organism (v20-equivalent) — H2: composition, not inheritance.

Merges the wrapper-inheritance tower
(`ZiwagoGenesisDreamOrganismV18` -> `ZiwagoVerifiedOrganismV19` -> `ZiwagoOrganismV20`)
into a single flat class that composes cortex/hippocampus/basal-ganglia and the
genesis/verified modules as independent attributes. Method bodies are copied
verbatim from the most-derived version of each method; there is NO wrapper
inheritance (base is `object` only).

NOTE: this module is named `organism_core` (not `organism`) because
`ziwago/organism/` already exists as a package (integrated.py, physiology.py);
a sibling `organism.py` module would collide with it.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import io
import math
import mmap
import os
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ziwago.cognition.language.content_form import ContentFormComposer, RoleFiller
from ziwago.cortex.genesis_engine import (
    BA10CounterfactualInterventionSimulator,
    BidirectionalMeaningClosureVerifier,
    CorticalRelationalWorldGraph,
    EmergentOntologicalRoleDiscovery,
    MDThalamusSynapticSpeechActRouter,
    SyntacticValenceWaveGenerator,
    ThetaGammaSpikingPhaseMultiplexer,
)
from ziwago.cortex.next16_core import (
    ConsciousnessMetricsDashboard, CrossDomainIsomorphismDreamer,
    DynamicNeuromodulatoryBCMGate, KnowledgeDistillery, TwoCompartmentLarkumMicrocircuit,
)
from ziwago.evaluation.gates import (
    MASTER_CKPT_REL_PATH, CheckpointCompatibilityError, resolve_master_checkpoint_path,
)
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.physiology import PhysiologyConfig
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.memory.hippocampus import SWR_ADENOSINE_THRESHOLD, SWR_ACH_MAX, valid_language_replay_payload
from ziwago.app.curriculum import FOUNDATIONAL_CURRICULUM_LESSONS_BY_EPOCH
from ziwago.organism.sleep import execute_sws_synaptic_homeostasis_and_pruning
from ziwago.organism.verified import (
    EmpiricalConfidenceCalibration, SourceGroundingAuthority, IndependentHypothesisSleep,
    file_sha256, _document_qa_from_state, validate_v19_envelope, validate_verified_envelope,
    V19_SCHEMA,
)


V20_SCHEMA = "ziwago.checkpoint.v20.0"
_READONLY_CHECKPOINT_MAPPING_LOCK = threading.RLock()


class CandidatePublishError(RuntimeError):
    pass


def _link_candidate_temp(temp: Path, destination: Path) -> None:
    try:
        os.link(temp, destination)
    except OSError as exc:
        raise CandidatePublishError(
            f"Could not publish candidate at {destination}; complete checkpoint retained at {temp}"
        ) from exc


@contextmanager
def _readonly_checkpoint_mapping():
    """Отображать файл чекпоинта как PAGE_READONLY, а не torch-Windows WRITECOPY.

    torch.load(mmap=True) на Windows вызывает UntypedStorage.from_file(shared=False),
    который создаёт PAGE_WRITECOPY-секцию: она коммитит ВЕСЬ файл (~4.5 ГБ) в Job
    commit независимо от объёма чтения. Поверх организма (~3.9 ГБ) это ~8.4 ГБ ->
    OOM или ACCESS_VIOLATION при нехватке commit на создание секции (замер diag6:
    WRITECOPY peak 7.12 ГБ; diag7/b1_readonly: READONLY peak 2.32/6.00 ГБ, без AV).

    Python mmap.ACCESS_READ даёт настоящую file-backed PAGE_READONLY-страницу
    (evictable, ~0 commit). torch.frombuffer разделяет память без копии и удерживает
    буфер живым через DataPtr, поэтому отображение переживает выход из контекста.
    Вызовы загрузчика сериализованы; подмена from_file восстанавливается после
    torch.load. Не запускайте посторонний torch.load параллельно с restore.
    """
    with _READONLY_CHECKPOINT_MAPPING_LOCK:
        original = torch.UntypedStorage.from_file
        keepalive = []

        def _from_file(filename, shared, size):
            with open(filename, "rb") as handle:
                mapping = mmap.mmap(handle.fileno(), size, access=mmap.ACCESS_READ)
            keepalive.append(mapping)
            return torch.frombuffer(mapping, dtype=torch.uint8).untyped_storage()

        torch.UntypedStorage.from_file = _from_file
        try:
            yield
        finally:
            torch.UntypedStorage.from_file = original


def _trim_resident_checkpoint_pages() -> int:
    """Сбросить рабочий набор после восстановления (Windows).

    Чекпоинт читается через mmap: страницы файла попадают в рабочий набор
    процесса, когда restore копирует из них значения в живые тензоры. Эти
    страницы ЧИСТЫЕ (file-backed, PAGE_READONLY) и вытесняемы, но до
    вытеснения они занимают место в лимите памяти Job Object. Из-за этого
    генерация сразу после restore падала с «not enough memory: you tried to
    allocate 4194304 bytes» при том, что организм занимал ~4.5 ГБ из 6.4 ГБ.

    `EmptyWorkingSet` сбрасывает чистые страницы из рабочего набора: они
    остаются корректными (при необходимости читаются заново с диска), но
    перестают занимать память процесса.

    Возвращает измеренное уменьшение working set в байтах (0 — если API
    недоступен или измерить изменение не удалось).
    """
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        process = kernel32.GetCurrentProcess()
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
        psapi.EmptyWorkingSet.restype = wintypes.BOOL
        before = ProcessMemoryCounters()
        before.cb = ctypes.sizeof(before)
        if not psapi.GetProcessMemoryInfo(process, ctypes.byref(before), before.cb):
            return 0
        if not psapi.EmptyWorkingSet(process):
            return 0
        after = ProcessMemoryCounters()
        after.cb = ctypes.sizeof(after)
        if not psapi.GetProcessMemoryInfo(process, ctypes.byref(after), after.cb):
            return 0
        return max(0, int(before.WorkingSetSize) - int(after.WorkingSetSize))
    except Exception:                                    # noqa: BLE001
        return 0


class ZiwagoOrganism:
    """Flat composition organism (v20-equivalent). Composes cortex/hippocampus/basal-ganglia
    and genesis/verified modules as independent attributes — NO wrapper inheritance (H2)."""

    def __init__(self, root: Path = ROOT, checkpoint_path: Optional[Path] = None,
                 workers: int = 4, cpu_threads: Optional[int] = None, seed: int = 42,
                 knowledge_dir: Optional[Path] = None, auto_load_checkpoint: bool = True,
                 expected_checkpoint_sha256: Optional[str] = None,
                 integration_config: IntegrationConfig | None = None,
                 physiology_config: PhysiologyConfig | None = None,
                 integrated: bool = True, *, cortical_shape=None,
                 speech_representation: str = "population"):
        # `integrated` больше НЕ выбирает контур: контур всегда биологический
        # (13.11.2026, ЕДИНЫЙ КОНТУР). Параметр оставлен для совместимости
        # вызовов; на что он влияет — только на предпочтительную СХЕМУ
        # сохранения/загрузки в очень старых сценариях.
        self._integrated = bool(integrated)
        # ── v18 __init__ body (lines 100-141); v18 auto-load block OMITTED ──
        self.root = Path(root)
        self.core_organism = ZiwagoPureSynapticDialogueOrganismV14(
            root=self.root,
            workers=workers,
            cpu_threads=cpu_threads,
            seed=seed,
            physiology_config=physiology_config,
            integration_config=integration_config,
            cortical_shape=cortical_shape,
            speech_representation=speech_representation,
        )
        self.core_organism.use_ngrams = False

        # 1. Двигатель синтаксической волны без pos_idx (0% pos_idx!)
        self.valence_wave_generator = SyntacticValenceWaveGenerator(d_vec=64, d_dend=8192, top_k_wta=32, seed=seed + 1801)

        # 2. Кристаллизующийся граф каузальных триплетов мира (E1 -> R -> E2) с собственным без-позиционным NMDA-декодером рёбер
        self.world_graph = CorticalRelationalWorldGraph(
            encode_fn=self.core_organism.encode_text,
            compute_vec64_fn=self.core_organism.compute_stimulus_vec64,
            get_vec64_fn=self.core_organism.get_vec64,
            decode_fn=self.core_organism.decode_token,
        )

        # 3. Самоорганизующаяся онтология ролей через дистрибутивную STDP (0% ручных списков!)
        self.emergent_ontology = EmergentOntologicalRoleDiscovery(n_bins=2048)

        # 4. Тета-Гамма спайковый фазовый мультиплексор (120 мс = 6 x 20 мс TTFS)
        self.theta_gamma_multiplexer = ThetaGammaSpikingPhaseMultiplexer(d_vec=64, n_gamma_slots=6, bins_per_gamma=20)
        self.content_form_composer = ContentFormComposer(d_vec=64, enabled=True, multiplexer=self.theta_gamma_multiplexer)
        self.content_form_role_dictionary: Dict[str, Dict[str, torch.Tensor]] = {}

        # 5. Верификатор двунаправленного замыкания смысла X -> Y_hat -> X_hat
        self.meaning_closure_verifier = BidirectionalMeaningClosureVerifier()

        # 6. Префронтальный Контрфактический Симулятор Интервенций BA10 (do(~X) => ~Y => ~Z)
        self.counterfactual_simulator = BA10CounterfactualInterventionSimulator()

        # 7. Нейро-Синаптический Таламический Маршрутизатор Речевых Актов (MD-Thalamus + Striatum D1/D2)
        self.thalamic_router = MDThalamusSynapticSpeechActRouter(
            encode_fn=self.core_organism.encode_text,
            compute_sdr_fn=self.core_organism.dendritic_plateau_readout._compute_cortical_sdr2048,
        )

        self._bootstrap_trajectories: List[Tuple[torch.Tensor, Sequence[int], float]] = []
        self.loaded_genesis_state_from_ckpt: bool = False
        self.loaded_checkpoint_info: Optional[Dict[str, object]] = None
        self.core_organism.external_think_resolver_fn = self._resolve_cortical_think_concept

        # ── v19 __init__ body (lines 386-422), incl. its own load dispatch ──
        self.authority = SourceGroundingAuthority(self.core_organism, self.world_graph)
        self.knowledge_distillery = KnowledgeDistillery(knowledge_dir or self.root / "data" / "Knowledge")
        self.bcm_gate = DynamicNeuromodulatoryBCMGate()
        self.larkum_microcircuit = TwoCompartmentLarkumMicrocircuit()
        self.isomorphism_dreamer = CrossDomainIsomorphismDreamer(self.knowledge_distillery)
        self.consciousness_dashboard = ConsciousnessMetricsDashboard()
        self.confidence_calibration = EmpiricalConfidenceCalibration()
        self.sleep_engine = IndependentHypothesisSleep(self)
        self.document_ranker = None
        self.document_ranker_metadata = None
        self.evaluation_depth = 0
        self.baseline_sha256 = None
        self.core_organism.external_grounding_verifier_fn = self.authority.ground
        self.core_organism.external_think_resolver_fn = self._resolve_cortical_think_concept
        self.core_organism.online_learning_enabled = True
        # Configure the live driver before restoring a checkpoint. An explicit
        # config may replace the fresh driver, but must not replace restored state.
        if integration_config is None:
            self.core_organism.enable_integrated_organism(None, physiology_config)
        # Clean Slate (H1): no master fallback. checkpoint_path=None → fresh organism
        # (v20 trains from scratch); the archived v18 master is never auto-loaded.
        if auto_load_checkpoint and checkpoint_path:
            path = Path(checkpoint_path)
            if not path.is_file():
                raise CheckpointCompatibilityError(f"Checkpoint missing: {path}")
            def restore_payload(payload):
                self.loaded_genesis_state_from_ckpt = False
                if payload.get("v20_schema_version") is not None:
                    self._load_v20_payload(path, payload)
                elif payload.get("v19_schema_version") == V19_SCHEMA:
                    self._load_v19_payload(path, payload)
                else:
                    self.core_organism.load_self_contained_checkpoint(path, preloaded_payload=payload)
                    state = payload.get("genesis_v18_state")
                    if isinstance(state, dict):
                        self.load_genesis_state_dict(state)
                        self.loaded_genesis_state_from_ckpt = True
                    self.baseline_sha256 = expected_checkpoint_sha256 or file_sha256(path)
                    self.core_organism.dialogue_state.reset_session()
                    self.loaded_checkpoint_info = {
                        "migration": "legacy assertions quarantined",
                        "source_sha256": self.baseline_sha256,
                    }
                    self._register_foundation_sources()
                    self.ingest_parsed_knowledge()
            self._consume_checkpoint_payload(
                path, expected_checkpoint_sha256, restore_payload)

        # ── ЕДИНЫЙ КОНТУР (13.11.2026) ───────────────────────────────────────
        # Контур организма всегда биологический: таламус/TRN/AST/GW/критичность/
        # интероцепция/лимбика/гиппокамп включены при рождении ядра
        # (flat.py: ZiwagoPureSynapticDialogueOrganismV14.__init__ вызывает
        # enable_integrated_organism). Переключателя «v19 / v20 контур» больше
        # нет: остались только ДВА ФОРМАТА СОСТОЯНИЯ чекпоинта (v19_schema /
        # v20_schema), которые выбираются по содержимому payload, а не флагом.
        # Версия контура — всегда 20.0; версия схемы чекпоинта — отдельное поле.
        self.version = "20.0"
        self.core_organism.external_sleep_phase_fn = self._on_sleep_phase
        self.core_organism.life.sleep_report = getattr(self.core_organism.life, "sleep_report", {})

    # ── v18 methods (not overridden) ──────────────────────────────────────────
    def sync_emergent_ontology_into_role_binder(self, utterance: str) -> Dict[str, Tuple[str, float]]:
        """Единый контур самоорганизации (Unified STDP Ontology Fusion):
        Открывает новые ролевые аналогии по Закону Невязки Схемы в `EmergentOntologicalRoleDiscovery`
        и мгновенно регистрирует их в `ThetaGammaRoleFillerBinder.dynamic_stdp_role_map`."""
        disc = self.emergent_ontology.discover_emergent_role_bindings(utterance)
        if disc:
            self.core_organism.role_filler_binder.register_emergent_stdp_bindings(disc)
        return disc

    def train_wave_with_neuromodulator_reward(self, pairs, wave_idx: int = 1,
                                             training_modules=None, *,
                                             query_preparation_mode: str = "native",
                                             mesh_recovery_extra_windows: int = 0) -> Dict[str, object]:
        """Обучение волной + накопление ролевых связей ПО КОРПУСУ.

        До 2026-11-13 `sync_emergent_ontology_into_role_binder` не вызывался
        НИ ОДНОЙ раз в production-коде: ролевая карта
        (`role_filler_binder.dynamic_stdp_role_map`) оставалась пустой, а
        живые пути `extract_slot_bindings` (flat.py) всегда возвращали `{}`.
        То есть весь аппарат переноса каузальной рамы на новый заполнитель
        (`hollandaise` → `mayonnaise`) был инертен, хотя схемы онтологии
        регистрировались только из БУТСТРЕП-урок, а не из обучающего корпуса.

        Теперь после обучения каждой пары её текст регистрируется в
        `EmergentOntologicalRoleDiscovery` (схема + STDP-поля слов), а
        найденные связи — в биндер ролей. Это НЕ круговая подстановка:
        карта растёт по обучающим репликам и применяется к НОВОЙ реплике.
        """
        pairs = list(pairs)
        result = self.core_organism.train_wave_with_neuromodulator_reward(
            pairs, wave_idx=wave_idx, training_modules=training_modules,
            **({} if query_preparation_mode == "native" else
               {"query_preparation_mode": query_preparation_mode}),
            **({} if mesh_recovery_extra_windows == 0 else
               {"mesh_recovery_extra_windows": mesh_recovery_extra_windows}))
        registered = 0
        schemas_added = 0
        decode_errors = []
        selected_modules = self.core_organism._normalize_training_modules(training_modules)
        # Role ontology is an organism-level learner beyond the six language
        # readouts. Keep it in joint training, but out of isolated-module arms
        # so their held-out comparison is not contaminated by an always-on
        # side learner.
        learn_role_ontology = selected_modules == self.core_organism._normalize_training_modules("joint")
        trained_pair_ids = set()
        if learn_role_ontology:
            statuses = result.get("pair_training_statuses", ())
            for status in statuses if isinstance(statuses, (list, tuple)) else ():
                if not isinstance(status, dict) or status.get("training_status") not in {
                        "partially_trained", "fully_trained"}:
                    continue
                pair_id = status.get("pair_id")
                if isinstance(pair_id, str) and pair_id:
                    trained_pair_ids.add(pair_id)
        for pair_index, pair in enumerate(pairs if learn_role_ontology else ()):
            if (getattr(pair, "split", "train") != "train"
                    or getattr(pair, "is_continuation", False)
                    or not getattr(pair, "is_final", True)):
                continue
            pair_id = hashlib.sha256(
                (str(pair.source_dataset) + "\0" + ",".join(map(str, pair.stimulus_ids))
                 + "\0" + ",".join(map(str, pair.response_ids))).encode("utf-8")
            ).hexdigest()[:20]
            # The organism-level learner shares the core trainer's admission:
            # a train-split item is insufficient if learning was disabled,
            # physiology blocked it, or no requested local module updated.
            if pair_id not in trained_pair_ids:
                continue
            try:
                stim_text = self.core_organism.decode_tokens(list(pair.stimulus_ids))
                resp_text = self.core_organism.decode_tokens(list(pair.response_ids))
            except Exception as exc:  # noqa: BLE001 — failure is retained in wave telemetry
                decode_errors.append({
                    "pair_index": pair_index,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
                continue
            if not stim_text or not resp_text:
                continue
            before = len(self.emergent_ontology.schema_records)
            disc = self.emergent_ontology.register_training_pair(stim_text, resp_text, lr=1.5)
            schemas_added += len(self.emergent_ontology.schema_records) - before
            if disc:
                self.core_organism.role_filler_binder.register_emergent_stdp_bindings(disc)
                registered += len(disc)
        result["role_bindings_registered"] = registered
        result["schema_records_added"] = schemas_added
        result["role_pair_decode_errors"] = decode_errors
        result["role_map_size"] = len(self.core_organism.role_filler_binder.dynamic_stdp_role_map)
        return result

    def loaded_genesis_state_from_lessons_or_ckpt(self) -> bool:
        return self.loaded_genesis_state_from_ckpt and len(self.valence_wave_generator.col_to_tok) > 0

    def _bootstrap_genesis_modules_from_lessons(self) -> None:
        """Кристаллизует базовые каузальные уроки в без-индексный генератор валентностей `SyntacticValenceWaveGenerator`,
        дистрибутивную STDP-онтологию `EmergentOntologicalRoleDiscovery` (по Закону Невязки Схемы)
        и граф мира `CorticalRelationalWorldGraph`."""
        batch_trajs: List[Tuple[torch.Tensor, Sequence[int], float]] = []
        need_schema_reg = len(self.emergent_ontology.schema_records) == 0
        for ep_lessons in FOUNDATIONAL_CURRICULUM_LESSONS_BY_EPOCH.values():
            for _, stim_str, resp_str, f_mod in ep_lessons:
                s_ids = self.core_organism.encode_text(stim_str)
                r_ids = self.core_organism.encode_text(resp_str)
                p_strip = " .,!?;:'()[]{}" + chr(34)
                stop_w = self.core_organism.CONTENT_STOP
                c_ids = [
                    tid for tid in s_ids
                    if len(self.core_organism.decode_token(tid).strip(p_strip)) >= 3
                    and self.core_organism.decode_token(tid).strip(p_strip).lower() not in stop_w
                ] or s_ids
                q_pole, _ = self.core_organism.dendritic_plateau_readout.clean_up_stimulus_in_ca3_attractor(
                    self.core_organism.compute_stimulus_vec64(c_ids),
                    q_sdr2048=self.core_organism.dendritic_plateau_readout._compute_cortical_sdr2048(c_ids, normalize=False),
                )
                batch_trajs.append((q_pole, r_ids, float(f_mod)))

                if need_schema_reg:
                    self.emergent_ontology.register_schema_pair(stim_str, resp_str, lr=1.5)

        self._bootstrap_trajectories = list(batch_trajs)
        self.valence_wave_generator.w_valence_dend_out.zero_()
        self.valence_wave_generator.imprint_batch_zero_pos(
            batch_trajectories=self._bootstrap_trajectories,
            get_vec64_fn=self.core_organism.get_vec64,
            epochs=14,
        )

    def export_genesis_state_dict(self) -> Dict[str, object]:
        """Экспортирует полное состояние всех модулей `Ziwago-Genesis v18.1` (100% независимость от `seed`!)."""
        return {
            "valence_wave_generator": self.valence_wave_generator.export_state_dict(),
            "world_graph": self.world_graph.export_state_dict(),
            "emergent_ontology": self.emergent_ontology.export_state_dict(),
            "thalamic_router": self.thalamic_router.export_state_dict(),
            "dynamic_stdp_role_map": dict(self.core_organism.role_filler_binder.dynamic_stdp_role_map),
            "content_form_role_dictionary": {
                role: {label: vec.detach().cpu().tolist() for label, vec in slots.items()}
                for role, slots in self.content_form_role_dictionary.items()
            },
            "content_form_composer": self.content_form_composer.export_state_dict(),
        }

    def load_genesis_state_dict(self, state: Dict[str, object]) -> None:
        """Восстанавливает полное состояние модулей `Ziwago-Genesis v18.1`."""
        if "valence_wave_generator" in state:
            self.valence_wave_generator.load_state_dict(state["valence_wave_generator"])  # type: ignore[arg-type]
        if "world_graph" in state:
            self.world_graph.load_state_dict(state["world_graph"])  # type: ignore[arg-type]
        if "emergent_ontology" in state:
            self.emergent_ontology.load_state_dict(state["emergent_ontology"])  # type: ignore[arg-type]
        if "thalamic_router" in state and isinstance(state["thalamic_router"], dict):
            self.thalamic_router.load_state_dict(state["thalamic_router"])  # type: ignore[arg-type]
        if "dynamic_stdp_role_map" in state and isinstance(state["dynamic_stdp_role_map"], dict):
            self.core_organism.role_filler_binder.dynamic_stdp_role_map = {
                str(k): str(v) for k, v in state["dynamic_stdp_role_map"].items()
            }
        if "content_form_role_dictionary" in state and isinstance(state["content_form_role_dictionary"], dict):
            restored: Dict[str, Dict[str, torch.Tensor]] = {}
            for role, slots in state["content_form_role_dictionary"].items():
                if not isinstance(slots, dict):
                    continue
                restored[str(role)] = {str(label): torch.as_tensor(vec, dtype=torch.float32)
                                      for label, vec in slots.items()}
            self.content_form_role_dictionary = restored
            self.core_organism.role_filler_binder.role_dictionary = restored
        composer_state = state.get("content_form_composer")
        if isinstance(composer_state, dict):
            # load_state_dict preserves the organism-owned shared multiplexer.
            self.content_form_composer.load_state_dict(composer_state)

    def load_genesis_checkpoint(
        self,
        path: Path,
        strict_schema: bool = True,
        *,
        expected_checkpoint_sha256: Optional[str] = None,
        trusted_legacy_pickle: bool = False,
    ) -> Dict[str, object]:
        """Загружает единый самодостаточный чекпоинт ядра `v16.2` и всех 5 столпов `Genesis v18.1` за один вызов `torch.load`!"""
        ckpt_p = resolve_master_checkpoint_path(explicit_path=Path(path))
        if trusted_legacy_pickle and expected_checkpoint_sha256 is None:
            raise CheckpointCompatibilityError(
                "Trusted legacy pickle loading requires an expected SHA-256."
            )

        def restore_payload(payload):
            self.loaded_genesis_state_from_ckpt = False
            val_info = self.core_organism.load_self_contained_checkpoint(
                ckpt_p,
                strict_schema=strict_schema,
                preloaded_payload=payload,
            )
            gen_state = payload.get("genesis_v18_state")
            if isinstance(gen_state, dict):
                self.load_genesis_state_dict(gen_state)
                self.loaded_genesis_state_from_ckpt = True
            self.loaded_checkpoint_info = val_info
            return val_info

        return self._consume_checkpoint_payload(
            ckpt_p,
            expected_checkpoint_sha256,
            restore_payload,
            weights_only=not trusted_legacy_pickle,
            trusted_legacy_pickle=trusted_legacy_pickle,
        )

    # ── v19 methods (not overridden by v20) ───────────────────────────────────
    def _rem_dream(self) -> Dict[str, object]:
        """REM: сравнение выученных графов между собой.

        Сновидение работает по NAMED-графам: без регистрации графов в dreamer
        сон был пустым (в живом пути `register_graph` не вызывался ни разу, то
        есть REM не с чем было сравнивать). Здесь графы мира раскладываются по
        семействам-источникам и сравниваются попарно: структурное сходство
        разных областей знания — это и есть содержание REM.

        ГРАНИЦЫ ЖЁСТКИЕ, и это не косметика: выравнивание в dreamer —
        перебор с возвратом, экспоненциальный по числу узлов. Без ограничений
        фаза сна съедала бы всё время прогона (замерено: зависание на графах
        реального размера). Поэтому: не более 8 графов, не более 6 узлов в
        графе, не более 24 пар, узлы отбираются детерминированно.
        """
        max_graphs, max_nodes, max_pairs = 8, 6, 24
        dreamer = self.isomorphism_dreamer
        preexisting_graph_count = len(dreamer.graphs)
        edges = list(getattr(self.world_graph, "edges", []) or [])
        families: Dict[str, list] = {}
        seen_edges = set()
        repeated_evidence = 0
        for edge in edges:
            if str(getattr(edge, "status", "")) not in ("asserted", "verified"):
                continue
            source = str(getattr(edge, "source", "") or "world")
            family = source.split("|", 1)[0]
            if "|" not in source and source.startswith("parsed_knowledge:"):
                family = source.rsplit(":", 2)[0]
            identity = (family, edge.subject, edge.relation, edge.target,
                        getattr(edge, "polarity", 1), getattr(edge, "causal_kind", "association"),
                        getattr(edge, "subject_type", "entity"), getattr(edge, "target_type", "entity"),
                        tuple(getattr(edge, "conditions", ())))
            if identity in seen_edges:
                repeated_evidence += 1
                continue
            seen_edges.add(identity)
            families.setdefault(family, []).append(edge)
        eligible_edges = sum(len(items) for items in families.values())
        eligible_families = sum(len(items) >= 2 for items in families.values())
        registered_names = []
        selected_families = sorted(families, key=lambda family: (-len(families[family]), family))
        skipped_families = max(0, len(selected_families) - max_graphs)
        edge_cap_rejections = 0
        registration_rejections = 0
        registered_provenance: Dict[str, dict] = {}
        for family in selected_families[:max_graphs]:
            family_edges = families[family]
            if len(family_edges) < 2:
                continue
            node_types: Dict[str, str] = {}
            dream_edges = []
            source_ledger = []
            for edge in family_edges:
                subject = str(edge.subject)
                target = str(edge.target)
                new_nodes = {subject, target} - node_types.keys()
                if len(node_types) + len(new_nodes) > max_nodes:
                    edge_cap_rejections += 1
                    continue
                node_types[subject] = str(getattr(edge, "subject_type", "entity") or "entity")
                node_types[target] = str(getattr(edge, "target_type", "entity") or "entity")
                dream_edges.append({
                    "subject": subject, "object": target, "relation": str(edge.relation),
                    "polarity": str(getattr(edge, "polarity", 1)),
                    "causal_kind": str(getattr(edge, "causal_kind", "association")),
                    "type": ("association" if not getattr(edge, "conditions", ())
                             else "conditional " + " & ".join(edge.conditions)),
                })
                source_ledger.append({
                    "edge_id": str(getattr(edge, "edge_id", "")),
                    "source": str(getattr(edge, "source", "")),
                    "status": str(getattr(edge, "status", "")),
                    "observed_at": str(getattr(edge, "observed_at", "")),
                })
            if len(dream_edges) < 2:
                continue
            try:
                graph_provenance = {
                    "family_id": family,
                    "registered_edge_count": len(source_ledger),
                    "source_count": len({row["source"] for row in source_ledger}),
                    "edge_ledger": source_ledger,
                }
                dreamer.register_graph(family, dream_edges, node_types,
                                      provenance=graph_provenance)
                registered_names.append(family)
                registered_provenance[family] = graph_provenance
            except ValueError:
                registration_rejections += 1
        analogies = []
        names = sorted(registered_names)
        pairs = 0
        for i, source in enumerate(names):
            for target in names[i + 1:]:
                if pairs >= max_pairs:
                    break
                pairs += 1
                match = dreamer.match_graphs(source, target)
                if match and not match.get("ambiguous"):
                    analogies.append({"source": source, "target": target,
                                       "mapping": match["mapping"], "score": match["score"]})
        return {"input_edges": len(edges), "eligible_edges": eligible_edges,
                "repeated_family_edges": repeated_evidence,
                "candidate_families": len(families),
                "families_with_two_edges": eligible_families,
                "preexisting_dreamer_graphs": preexisting_graph_count,
                "graphs_registered": len(names), "registered_families": names,
                "families_skipped_by_graph_cap": skipped_families,
                "edges_skipped_by_node_cap": edge_cap_rejections, "node_cap": max_nodes,
                "graph_registration_rejections": registration_rejections,
                "registered_graph_provenance": registered_provenance,
                "pairs_compared": pairs,
                "analogies_found": len(analogies), "analogies": analogies[:8]}

    def _register_foundation_sources(self) -> None:
        for lessons in FOUNDATIONAL_CURRICULUM_LESSONS_BY_EPOCH.values():
            for lesson in lessons:
                _, prompt, response, _ = lesson
                self.authority.add_record(prompt, response, "bundled_foundation", status="asserted")

    def ingest_parsed_knowledge(self) -> dict:
        if self.evaluation_depth:
            raise RuntimeError("Knowledge ingestion is forbidden during evaluation.")
        records, edges = 0, 0
        for item in self.knowledge_distillery.records:
            source = f"parsed_knowledge:{item['source']}:{item['source_hash']}:{item['line']}"
            provenance = {k: item[k] for k in ("record_id", "source", "source_hash", "line", "kind")}
            self.authority.add_record(f"What does {item['section']} state?", item["content"], source,
                                      status="asserted", provenance=provenance)
            records += 1
            edges += len(self.world_graph.extract_and_consolidate_sentence(item["content"], source=source, status="asserted"))
        return {"source_records": records, "graph_edges": edges, "neural_training_performed": False}

    def ingest_scientific_corpus_into_world_graph(self, sentences: Sequence[str], dopamine_gain: float = 2.0,
                                                source: str = "local_corpus") -> int:
        if self.evaluation_depth:
            raise RuntimeError("Corpus ingestion is forbidden during evaluation.")
        return sum(len(self.world_graph.extract_and_consolidate_sentence(
            sentence, dopamine_gain=dopamine_gain, source=source, status="asserted")) for sentence in sentences)

    def _resolve_cortical_think_concept(self, utterance: str) -> Optional[dict]:
        graph = self.world_graph.synthesize_novel_sentence_from_graph(utterance)
        if graph is None or not self.authority.ground(utterance, graph["synthesized_sentence"]).get("grounded"):
            return None
        chain = graph["triplet_chain"]
        return {"known_in_cortex": True, "query_concept_x": chain[0][0],
                "canonical_concept_y": chain[0][2], "direct_graph_sentence": graph["synthesized_sentence"],
                "think_trace": "Source-supported exact-entity graph traversal.", "sources": graph.get("sources", [])}

    @contextmanager
    def evaluation_context(self):
        self.evaluation_depth += 1
        state = None
        restore_attempted = False
        try:
            state = self.export_v19_state()
            try:
                with self.core_organism.evaluation_context():
                    yield self
            finally:
                # Restore outer state only after the inner core transaction has
                # completed its rollback. In particular, load_v19_state
                # reattaches shared derived owners such as the role dictionary;
                # restoring the core afterward would split that alias again.
                if state is not None and not restore_attempted:
                    restore_attempted = True
                    self.load_v19_state(state)
        finally:
            self.evaluation_depth -= 1

    def refresh_content_form_role_dictionary(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Build and cache the live `role -> {label -> vector}` dictionary from the learned role map.

        This is the live fallback vocabulary for `ContentFormComposer`: the role map is learned
        from corpus pairs and then materialized into the same vector space used by the composer.
        """
        def _encode_word(word: str) -> torch.Tensor:
            if not isinstance(word, str):
                return torch.zeros(64, dtype=torch.float32)
            token_ids = self.core_organism.encode_text(word.strip())
            if not token_ids:
                return torch.zeros(64, dtype=torch.float32)
            return self.core_organism.compute_stimulus_vec64(token_ids)

        vocab = self.core_organism.role_filler_binder.build_role_dictionary(_encode_word, d_vec=64)
        self.content_form_role_dictionary = vocab
        return vocab

    def maybe_fallback_compose(self, prompt: str, response_text: str, grounded: bool) -> Dict[str, object]:
        """Content-form fallback: only when the neural answer is not grounded.

        This keeps exact-match grounded responses untouched and exposes the fallback decision in
        the telemetry instead of silently fabricating form.
        """
        report: Dict[str, object] = {
            "fallback_used": False,
            "grounded": bool(grounded),
            "reason": "grounded_answer",
            "role_dictionary_size": 0,
            "role_slot_mapping": {},
            "unmapped_roles": [],
            "prompt": prompt,
        }
        if grounded:
            return report

        vocab = self.refresh_content_form_role_dictionary()
        report["role_dictionary_size"] = len(vocab)
        if not vocab:
            report["reason"] = "empty_role_dictionary"
            return report

        bindings = self.core_organism.role_filler_binder.extract_slot_bindings(prompt)
        if not bindings:
            report["reason"] = "no_role_bindings"
            return report

        slot_names = self.content_form_composer.ROLE_SLOT_NAMES[:self.content_form_composer.multiplexer.n_gamma_slots]
        canonical_vocab: Dict[str, Dict[str, torch.Tensor]] = {}
        role_slot_mapping = {}
        unmapped_roles = set()
        for idx, role in enumerate(sorted(vocab.keys())):
            if idx >= len(slot_names):
                unmapped_roles.add(role)
                continue
            slot_name = slot_names[idx]
            canonical_vocab[slot_name] = dict(vocab[role])
            role_slot_mapping[role] = slot_name

        fillers: List[RoleFiller] = []
        for role, label in sorted(bindings.items()):
            vec = vocab.get(role, {}).get(label)
            if vec is None:
                continue
            slot_name = role_slot_mapping.get(role)
            if slot_name is None:
                unmapped_roles.add(role)
                continue
            fillers.append(RoleFiller(role=slot_name, label=label, vector=vec, source="learned_role_map"))
        report["role_slot_mapping"] = role_slot_mapping
        report["unmapped_roles"] = sorted(unmapped_roles)
        if not fillers:
            report["reason"] = "role_slot_limit_exceeded" if unmapped_roles else "role_vector_missing"
            return report

        def _render(mapping: Dict[str, str]) -> str:
            if not mapping:
                return response_text
            return " | ".join(f"{role}={mapping.get(role, '')}" for role in sorted(mapping))

        composed = self.content_form_composer.compose(fillers, canonical_vocab, _render)
        if composed is None:
            report["reason"] = "composer_disabled"
            return report
        if composed.get("composed"):
            report.update({
                "fallback_used": True,
                "reason": "content_form_fallback",
                "composition_mode": composed.get("composition_mode"),
                "content": composed.get("content"),
                "text": composed.get("text"),
            })
        else:
            report.update({
                "fallback_used": False,
                "reason": composed.get("reason", "composer_refused"),
                "availability_fraction": composed.get("availability_fraction"),
                "recovery_cosine": composed.get("recovery_cosine"),
            })
        return report

    def generate_response(self, prompt: str, max_tokens: int = 64, *,
                          enable_multi_hop: bool = False,
                          enable_active_inference: bool = False,
                          enable_episode_chain: bool = False,
                          role_filler_bindings: Optional[Dict[str, str]] = None,
                          mesh_recovery_extra_windows: int = 0,
                          query_preparation_mode: str = "native") -> dict:
        discoveries = self.emergent_ontology.discover_emergent_role_bindings(prompt)
        bindings = {canonical: filler for canonical, (filler, _) in discoveries.items()}
        if role_filler_bindings is not None:
            if not isinstance(role_filler_bindings, dict):
                raise TypeError("role_filler_bindings must be a dict[str, str]")
            bindings.update(role_filler_bindings)
        result = self.core_organism.pure_neural_generate_response(
            prompt, max_tokens=max_tokens, use_ngrams=False,
            enable_multi_hop=bool(enable_multi_hop),
            enable_active_inference=bool(enable_active_inference),
            enable_episode_chain=bool(enable_episode_chain),
            role_filler_bindings=bindings,
            mesh_recovery_extra_windows=mesh_recovery_extra_windows,
            query_preparation_mode=query_preparation_mode)
        result["emergent_stdp_role_discoveries"] = discoveries
        # ContentFormComposer is an offline experiment, not a post-decoder
        # fallback. Keep explicit telemetry so callers cannot mistake it for
        # an active generation pathway.
        result["content_form_fallback"] = {
            "enabled": False,
            "fallback_used": False,
            "reason": "removed_from_neural_generation_path",
        }
        result["fallback_used"] = False
        return result

    def generate_genesis_response(self, user_utterance: str, max_tokens: int = 64, *,
                                  enable_multi_hop: bool = False,
                                  enable_active_inference: bool = False,
                                  enable_episode_chain: bool = False,
                                  role_filler_bindings: Optional[Dict[str, str]] = None,
                                  mesh_recovery_extra_windows: int = 0) -> dict:
        return self.generate_response(
            user_utterance, max_tokens=max_tokens,
            enable_multi_hop=enable_multi_hop,
            enable_active_inference=enable_active_inference,
            enable_episode_chain=enable_episode_chain,
            role_filler_bindings=role_filler_bindings,
            mesh_recovery_extra_windows=mesh_recovery_extra_windows)

    def load_document_ranker(self, path: Path) -> dict:
        if self.evaluation_depth:
            raise RuntimeError("Replacing document ranker weights is forbidden during evaluation.")
        snapshot = Path(path).read_bytes()
        payload = torch.load(io.BytesIO(snapshot), map_location="cpu", weights_only=True)
        ranker, metadata = _document_qa_from_state({"ranker": payload["ranker"], "metadata": payload["metadata"]})
        metadata["ranker_checkpoint_sha256"] = hashlib.sha256(snapshot).hexdigest()
        self.document_ranker, self.document_ranker_metadata = ranker, metadata
        return {"sha256": metadata["ranker_checkpoint_sha256"], "parameters": sum(p.numel() for p in ranker.model.parameters()),
                "support_threshold": ranker.support_threshold, "training_performed": False}

    def export_v19_state(self) -> dict:
        document_qa = ({"ranker": self.document_ranker.export_state_dict(),
                        "metadata": copy.deepcopy(self.document_ranker_metadata)} if self.document_ranker is not None else None)
        return {"document_qa": document_qa, "authority": self.authority.export_state_dict(), "bcm_gate": self.bcm_gate.export_state_dict(),
                "larkum": self.larkum_microcircuit.export_state_dict(),
                "analogies": self.isomorphism_dreamer.export_state_dict(),
                "temporal": self.theta_gamma_multiplexer.export_state_dict(),
                "calibration": self.confidence_calibration.export_state_dict(),
                "genesis": self.export_genesis_state_dict(), "baseline_sha256": self.baseline_sha256,
                "version": self.version}

    def load_v19_state(self, state: dict) -> None:
        ranker, metadata = _document_qa_from_state(state.get("document_qa"))
        self.authority.load_state_dict(state["authority"])
        self.bcm_gate.load_state_dict(state["bcm_gate"])
        self.larkum_microcircuit.load_state_dict(state["larkum"])
        self.isomorphism_dreamer.load_state_dict(state["analogies"])
        self.theta_gamma_multiplexer.load_state_dict(state["temporal"])
        self.confidence_calibration.load_state_dict(state["calibration"])
        self.load_genesis_state_dict(state["genesis"])
        self.baseline_sha256 = state.get("baseline_sha256")
        self.document_ranker, self.document_ranker_metadata = ranker, metadata

    def save_genesis_checkpoint(self, path: Path, extra_metadata: Optional[dict] = None, use_fp16: bool = False) -> dict:
        return self.save_candidate(path, extra_metadata, use_fp16)

    def _load_v19_payload(self, path: Path, payload: dict) -> None:
        self.loaded_genesis_state_from_ckpt = False
        validate_v19_envelope(payload)
        self.core_organism.load_self_contained_checkpoint(path, preloaded_payload=payload)
        self.load_v19_state(payload["v19_state"])
        self.loaded_genesis_state_from_ckpt = isinstance(
            payload["v19_state"].get("genesis"), dict)
        self.loaded_checkpoint_info = {"schema": V19_SCHEMA, "certification": payload.get("certification")}

    def _consume_checkpoint_payload(
        self,
        path: Path,
        expected_checkpoint_sha256: Optional[str],
        consumer: Callable[[dict], object],
        *,
        weights_only: bool = True,
        trusted_legacy_pickle: bool = False,
    ):
        path = Path(path)
        if not callable(consumer):
            raise TypeError("consumer must be callable.")
        if not weights_only and (
            not trusted_legacy_pickle or expected_checkpoint_sha256 is None
        ):
            raise CheckpointCompatibilityError(
                "Unrestricted pickle loading requires explicit trust and an expected SHA-256."
            )

        if expected_checkpoint_sha256 is None:
            # READONLY-mmap avoids materializing the full checkpoint in RAM.
            with _readonly_checkpoint_mapping():
                payload = torch.load(
                    path, map_location="cpu", weights_only=weights_only, mmap=True)
            try:
                return consumer(payload)
            finally:
                payload = None
                gc.collect()
                # Страницы mmap-файла, из которых restore читал значения,
                # остаются в рабочем наборе процесса. Они чистые и вытесняемы,
                # но до вытеснения занимают лимит памяти — и генерация сразу
                # после restore падала «not enough memory» (замер 16.11).
                _trim_resident_checkpoint_pages()

        expected = str(expected_checkpoint_sha256).lower()
        if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
            raise CheckpointCompatibilityError("Expected checkpoint SHA-256 must be 64 hex characters.")

        # `Produce` may be a read-only junction to external artifact storage.
        # Hash-verified, read-only loading still needs a byte-for-byte snapshot,
        # so stage it in the writable workspace instead of assuming Produce
        # accepts temporary files.
        # Low-space machines may move this transient, hash-verified copy to a
        # larger local volume without changing the checkpoint source.
        snapshot_dir = Path(os.environ.get(
            "ZIWAGO_CHECKPOINT_SNAPSHOT_DIR",
            str(self.root / "runs" / ".checkpoint_snapshots"),
        )).expanduser()
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = None
        payload = None
        try:
            digest = hashlib.sha256()
            with tempfile.NamedTemporaryFile(
                dir=snapshot_dir, suffix=".pt", delete=False
            ) as snapshot:
                snapshot_path = Path(snapshot.name)
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                        snapshot.write(chunk)
            if digest.hexdigest() != expected:
                raise CheckpointCompatibilityError(
                    "Checkpoint changed before loading the evaluation snapshot.")
            # Load the exact file whose bytes were hashed; never reopen the source path.
            with _readonly_checkpoint_mapping():
                payload = torch.load(
                    snapshot_path, map_location="cpu", weights_only=weights_only, mmap=True)
            return consumer(payload)
        finally:
            payload = None
            gc.collect()
            _trim_resident_checkpoint_pages()
            if snapshot_path is not None and snapshot_path.exists():
                snapshot_path.unlink()

    def load_v19_checkpoint(self, path: Path, expected_checkpoint_sha256: Optional[str] = None) -> dict:
        path = Path(path)
        self._consume_checkpoint_payload(
            path, expected_checkpoint_sha256,
            lambda payload: self._load_v19_payload(path, payload))
        return self.loaded_checkpoint_info

    # ── v20 methods (most-derived) ────────────────────────────────────────────
    def close(self) -> None:
        close = getattr(self.core_organism, "close", None)
        if callable(close):
            close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def step(self, sensory_input=None, dt_ms=1.0):
        return self.core_organism.step(sensory_input, dt_ms)

    def _swr_language_replay_writer(self, swr_language_stats):
        core = self.core_organism

        def write_language_episode(payload, error):
            if not valid_language_replay_payload(payload):
                swr_language_stats["episodes_seen"] += 1
                swr_language_stats["apical_replay_skipped"] += 1
                return
            query = payload["query"].detach().float().flatten()
            ids = [int(t) for t in payload["target_ids"]]
            cues = [query]
            cues.extend(core.get_vec64(tid) for tid in ids[:-1])
            replay_strength = max(0.1, min(2.2, 0.5 + abs(float(error))))
            replay = core.dendritic_plateau_readout.imprint_apical_replay(
                cues, ids, f_mod=replay_strength)
            from .cognition.language.event_address import report_replay
            report_replay(swr_language_stats, payload.get("learning_receipt"), episode_ids=ids,
                          transfer={"apical_replay_updates": int(replay.get("apical_replay_updates", 0))})
            swr_language_stats["episodes_seen"] += 1
            swr_language_stats["episodes_written"] += int(
                replay.get("apical_replay_updates", 0) > 0)
            for key in ("apical_replay_updates", "apical_replay_rows",
                        "apical_replay_skipped"):
                swr_language_stats[key] += int(replay.get(key, 0))
            if replay.get("apical_replay_updates", 0) > 0:
                pole_idx, resonance = core.dendritic_plateau_readout.resolve_episode_pole(query)
                if (pole_idx is not None
                        and resonance >= core.dendritic_plateau_readout.apical_min_resonance):
                    core.dendritic_plateau_readout.register_episode_trace(pole_idx, ids)
                core.apical_feedback_enabled = True
                from .research.cam_sleep_event_bridge import replay_sleep_event_if_scoped
                replay_sleep_event_if_scoped(self, payload)

        return write_language_episode

    @staticmethod
    def _last_nrem_transition(chemistry):
        """Use the physiology owner's actual onset, including direct requests."""
        for event in reversed(getattr(chemistry, "phase_events", ())):
            if (event.get("event") == "transition" and event.get("to") == "nrem"
                    and event.get("from") != "nrem"):
                return float(event["time_ms"]), int(event["tick"]), "physiology_transition"
        return None

    def _start_nrem_report(self, onset=None):
        core, life = self.core_organism, self.core_organism.life
        chemistry = core.chemistry
        onset = onset or self._last_nrem_transition(chemistry)
        if onset is None:
            # Older snapshots and direct hook consumers may lack phase events.
            # Recover a known current dwell age without pretending a tick ID.
            elapsed = (float(getattr(chemistry, "phase_elapsed_ms", 0.0))
                       if getattr(chemistry, "phase", None) == "nrem" else 0.0)
            onset = (float(chemistry.time_ms) - elapsed, None,
                     "phase_elapsed_fallback" if elapsed else "callback_boundary")
        onset_ms, onset_tick, provenance = onset
        life.sleep_report = {
            "started_ms": onset_ms,
            "started_tick": onset_tick,
            "onset_provenance": provenance,
            "hippocampus_swr_gate": {
                "nrem_ticks": 0,
                "tick_counter_semantics": "physical_ticks_excluding_request_boundary",
                "adenosine_threshold": SWR_ADENOSINE_THRESHOLD,
                "adenosine_source": "mean_zone_ado",
                "swr_ach_max": SWR_ACH_MAX,
                "adenosine_gate_ticks": 0,
                "ach_gate_ticks": 0,
                "joint_gate_ticks": 0,
                "swr_attempted": False,
            },
            "hippocampus_swr_cortical_write": {
                "episodes_seen": 0, "episodes_written": 0,
                "apical_replay_updates": 0, "apical_replay_rows": 0,
                "apical_replay_skipped": 0, "locators": [],
                "locator_status_counts": {},
            },
            "cortical_tagged_replay": {
                "events": 0, "matching_synapses": 0,
                "requested_transfer_l1": 0.0,
                "applied_transfer_l1": 0.0,
            },
        }

    def _ensure_nrem_report(self):
        core, life = self.core_organism, self.core_organism.life
        chemistry = core.chemistry
        onset = self._last_nrem_transition(chemistry)
        report = getattr(life, "sleep_report", None)
        if not isinstance(report, dict) or not report:
            self._start_nrem_report(onset)
        elif onset is not None:
            # The physiology owner may have entered a new bout directly, so a
            # previous callback report cannot own its SWR-attempted state.
            if (report.get("started_ms") != onset[0]
                    or (report.get("started_tick") is not None
                        and report["started_tick"] != onset[1])):
                self._start_nrem_report(onset)
            else:
                report["started_tick"] = onset[1]
                report["onset_provenance"] = onset[2]
        elif "started_ms" not in report:
            elapsed = (float(getattr(chemistry, "phase_elapsed_ms", 0.0))
                       if getattr(chemistry, "phase", None) == "nrem" else 0.0)
            report["started_ms"] = float(chemistry.time_ms) - elapsed
            report["onset_provenance"] = "legacy_elapsed_fallback"

    def _on_nrem_tick(self, *, physical_tick=True):
        core, life = self.core_organism, self.core_organism.life
        chemistry = core.chemistry
        self._ensure_nrem_report()
        monitor = life.sleep_report.setdefault("hippocampus_swr_gate", {
            "nrem_ticks": 0,
            "adenosine_threshold": SWR_ADENOSINE_THRESHOLD,
            "adenosine_source": "mean_zone_ado",
            "swr_ach_max": SWR_ACH_MAX,
            "adenosine_gate_ticks": 0,
            "ach_gate_ticks": 0,
            "joint_gate_ticks": 0,
            "swr_attempted": False,
        })
        process_s = float(chemistry.process_s)
        adenosine = float(chemistry.s.ado)
        ach = float(chemistry.s.ach)
        zone_ado = chemistry.zone_ado
        local_adenosine = float(zone_ado.mean())
        sample = {
            "sample_source": "physical_tick" if physical_tick else "request_boundary",
            "time_ms": float(chemistry.time_ms),
            "elapsed_nrem_ms": float(chemistry.time_ms - life.sleep_report.get("started_ms", chemistry.time_ms)),
            "process_s": process_s,
            "global_ado": adenosine,
            "global_ado_is_process_s": adenosine == process_s,
            "zone_ado_mean": local_adenosine,
            "zone_ado_max": float(zone_ado.max()),
            "swr_adenosine": local_adenosine,
            "ach": ach,
            "adenosine_gate_open": local_adenosine >= SWR_ADENOSINE_THRESHOLD,
            "ach_gate_open": ach <= SWR_ACH_MAX,
        }
        sample["swr_gates_overlap"] = bool(
            sample["adenosine_gate_open"] and sample["ach_gate_open"])
        # Request-time gate admission predated the physical clock. Keep it as
        # an explicit boundary observation (and preserve its SWR policy), not
        # an extra NREM tick in the measured counters.
        if physical_tick:
            monitor["nrem_ticks"] += 1
            monitor.setdefault("first_tick_sample", sample)
        else:
            monitor["request_boundary_sample"] = sample
        monitor.setdefault("tick_counter_semantics", "legacy_counts_then_physical_ticks")
        monitor.setdefault("first_sample", sample)
        monitor["last_sample"] = sample
        monitor["global_ado_is_process_s"] = sample["global_ado_is_process_s"]
        for name in ("process_s", "global_ado", "zone_ado_mean", "zone_ado_max",
                     "swr_adenosine"):
            monitor[f"{name}_min"] = min(float(monitor.get(f"{name}_min", sample[name])), sample[name])
            monitor[f"{name}_max"] = max(float(monitor.get(f"{name}_max", sample[name])), sample[name])
        monitor["ach_observed_min"] = min(
            float(monitor.get("ach_observed_min", ach)), ach)
        monitor["ach_observed_max"] = max(
            float(monitor.get("ach_observed_max", ach)), ach)
        if physical_tick:
            monitor["adenosine_gate_ticks"] += int(sample["adenosine_gate_open"])
            monitor["ach_gate_ticks"] += int(sample["ach_gate_open"])
            monitor["joint_gate_ticks"] += int(sample["swr_gates_overlap"])
        if sample["swr_gates_overlap"]:
            monitor.setdefault("first_joint_gate_ms", sample["elapsed_nrem_ms"])
            monitor["last_joint_gate_ms"] = sample["elapsed_nrem_ms"]

        if monitor["swr_attempted"] or not sample["swr_gates_overlap"]:
            return
        monitor["swr_attempt_sample_source"] = sample["sample_source"]
        if not (bool(getattr(core, "learning_enabled", True))
                and bool(getattr(life, "learning_enabled", True))):
            # Keep the NREM observation, but never let a bookkeeping callback
            # turn into an episodic or cortical writer while learning is off.
            monitor["swr_attempted"] = True
            monitor["swr_attempt_time_ms"] = float(chemistry.time_ms)
            monitor["swr_skipped_reason"] = "learning_disabled"
            return
        hippo = getattr(life, "hippo", None)
        if hippo is None or not hasattr(hippo, "sleep_cycle"):
            monitor["swr_attempted"] = True
            monitor["swr_skipped_reason"] = "hippocampus_disabled"
            return

        swr_language_stats = {
            "episodes_seen": 0, "episodes_written": 0,
            "apical_replay_updates": 0, "apical_replay_rows": 0,
            "apical_replay_skipped": 0, "locators": [],
            "locator_status_counts": {},
        }
        from .research.cam_physical_swr import physical_swr_call_if_scoped
        with physical_swr_call_if_scoped(self, sample) as swr_options:
            result = hippo.sleep_cycle(
                cortical_write=None, adenosine=local_adenosine, ach=ach, rem=False,
                swr_adenosine_threshold=SWR_ADENOSINE_THRESHOLD,
                swr_ach_max=SWR_ACH_MAX,
                language_replay_write=self._swr_language_replay_writer(swr_language_stats),
                **swr_options)
        monitor["swr_attempted"] = True
        monitor["swr_attempt_time_ms"] = float(chemistry.time_ms)
        monitor["swr_attempt_elapsed_nrem_ms"] = sample["elapsed_nrem_ms"]
        monitor["swr_skipped_reason"] = result.get("swr_skipped_reason")
        life.sleep_report["hippocampus_sleep"] = result
        life.sleep_report["hippocampus_swr_cortical_write"] = swr_language_stats

    @staticmethod
    def _swr_gate_skip_reason(monitor):
        if int(monitor.get("adenosine_gate_ticks", 0)) == 0:
            return "adenosine_below_threshold_through_nrem"
        if int(monitor.get("ach_gate_ticks", 0)) == 0:
            return "ach_above_threshold_through_nrem"
        return "swr_gates_never_overlapped"

    def _on_sleep_phase(self, old_phase, new_phase):
        core = self.core_organism
        life = core.life
        if new_phase == "nrem" and old_phase != "nrem":
            self._start_nrem_report()
            return
        if old_phase == "nrem" and new_phase == "nrem":
            self._on_nrem_tick()
            return
        if old_phase != "nrem" or new_phase != "rem":
            return
        self._ensure_nrem_report()

        if not (bool(getattr(core, "learning_enabled", True))
                and bool(getattr(life, "learning_enabled", True))):
            # A natural phase transition still closes the report for this
            # sleep bout, but no SWS/REM operation may mutate durable weights
            # or memory while either learning scope is disabled.
            life.sleep_report["sws_skipped_reason"] = "learning_disabled"
            life.sleep_report["rem_skipped_reason"] = "learning_disabled"
            life.sleep_report["cortical_sws_consolidation"] = {
                "phase": "SWS", "skipped_reason": "learning_disabled",
                "weights_changed": False,
            }
            life.sleep_report["cortical_rem_sprouting"] = {
                "phase": "REM", "skipped_reason": "learning_disabled",
                "edges_created": 0,
            }
            sleep = life.sleep_report.setdefault("hippocampus_sleep", {})
            sleep["swr_skipped_reason"] = sleep.get(
                "swr_skipped_reason", "learning_disabled")
            sleep["rem_skipped_reason"] = "learning_disabled"
            return

        chemistry_enabled = bool(getattr(core, "chemistry_actuation_enabled", True))
        volume_config_enabled = bool(
            getattr(getattr(life, "cfg", None), "volume_chemistry_enabled", True))
        chemistry_enabled = chemistry_enabled and volume_config_enabled
        xchem = getattr(life, "xchem", None) if chemistry_enabled else None
        if xchem is not None:
            atp_ext = float(xchem.l.atp_ext)
            microglia_boost = float(xchem.microglial_prune_boost())
            chemistry_source_tick = life.last_tick.get("tick")
        else:
            atp_ext = None
            microglia_boost = 1.0
            chemistry_source_tick = None
        sws_cortical = core.moe_cortex.consolidate_sws(
            microglia_boost=microglia_boost)
        sws_cortical["microglial_pruning_source"] = {
            "enabled": xchem is not None,
            "atp_ext": atp_ext,
            "microglia_boost": microglia_boost,
            "source_tick": chemistry_source_tick,
            "chemistry_actuation_enabled": chemistry_enabled,
        }
        life.sleep_report["cortical_sws_consolidation"] = sws_cortical

        readout = core.dendritic_plateau_readout
        with torch.no_grad():
            before = float(readout.w_dend_out.norm())
            active = len(readout.col_to_tok)
            readout.w_dend_out[:, :active].mul_(0.992)
            after = float(readout.w_dend_out.norm())
        life.sleep_report.update({"sws_homeostasis": {"norm_before": before, "norm_after": after,
                                                     "downscale_factor": 0.992},
            "ca3_apoptosis_repair": core.execute_sws_ca3_apoptotic_pole_sanitization()})

        monitor = life.sleep_report.setdefault("hippocampus_swr_gate", {})
        hippo = getattr(life, "hippo", None)
        if hippo is not None:
            episodic = getattr(hippo, "episodic", hippo)
            n_episodes = len(getattr(episodic, "episodes", []))
            episodes = getattr(episodic, "episodes", [])
            language_targets = sum(
                1 for episode in episodes
                if len(episode) > 5 and valid_language_replay_payload(episode[5])
            )
            sleep_report = life.sleep_report.setdefault("hippocampus_sleep", {})
            if not monitor.get("swr_attempted", False):
                last = monitor.get("last_sample", {})
                skipped_reason = ("no_language_replay_targets" if language_targets == 0
                                  else self._swr_gate_skip_reason(monitor))
                sleep_report.update({
                    "adenosine": last.get("swr_adenosine"),
                    "process_s": last.get("process_s"),
                    "adenosine_source": "mean_zone_ado",
                    "adenosine_threshold": SWR_ADENOSINE_THRESHOLD,
                    "adenosine_gate_open": bool(last.get("adenosine_gate_open", False)),
                    "ach": last.get("ach"), "ach_max": SWR_ACH_MAX,
                    "ach_gate_open": bool(last.get("ach_gate_open", False)),
                    "episodes": n_episodes, "swr_gate_open": False,
                    "swr_skipped_reason": skipped_reason,
                    "swr_cortical_write_connected": False,
                    "swr_language_replay_connected": False,
                    "swr_language_target_episodes": language_targets,
                    "replayed": [],
                })
            if n_episodes > 0:
                sleep_report["rem"] = hippo.rem_recombine()
                sleep_report["rem_skipped_reason"] = None
            else:
                sleep_report["rem"] = {}
                sleep_report["rem_skipped_reason"] = "no_episodes"
            rem_pairs = sleep_report.get("rem", {}).get(
                "interleaved_episode_pairs", [])
            pair_traces = []
            for pair in rem_pairs:
                fresh_idx = int(pair["fresh_episode_index"])
                old_idx = int(pair["old_episode_index"])
                fresh_payload = (episodes[fresh_idx][5]
                                 if fresh_idx < len(episodes)
                                 and len(episodes[fresh_idx]) > 5
                                 and isinstance(episodes[fresh_idx][5], dict)
                                 else None)
                old_payload = (episodes[old_idx][5]
                               if old_idx < len(episodes)
                               and len(episodes[old_idx]) > 5
                               and isinstance(episodes[old_idx][5], dict)
                               else None)
                pair_traces.append((
                    old_payload.get("cortical_traces") if old_payload else None,
                    fresh_payload.get("cortical_traces") if fresh_payload else None,
                ))
            life.sleep_report["cortical_rem_sprouting"] = (
                core.moe_cortex.sprout_rem_links(pair_traces))
            # Current production REM recombination updates hippocampal semantic
            # and CA3 matrices. The legacy chimera callback remains disconnected;
            # cortical sprouting consumes paired episode traces separately.
            sleep_report["rem_cortical_bridge_connected"] = False
            sleep_report["rem_cortical_write_updates"] = 0
            sleep_report["episodes"] = n_episodes
        else:
            life.sleep_report["cortical_rem_sprouting"] = {
                "phase": "REM", "pairs_considered": 0,
                "pairs_with_traces": 0, "pairs_skipped_missing_trace": 0,
                "columns_considered": 0, "columns_skipped_invalid": 0,
                "edges_created": 0,
                "max_new_edges_per_column_per_pair": 64,
                "per_column_edges_created": {},
                "sprouting_enabled": True, "pruning_enabled": False,
                "skipped_reason": "hippocampus_disabled",
            }
        if active:
            life.sleep_report["slow_reservoir_pct"] = float(
                readout.shield.consolidate_into_slow_reservoir(readout.w_dend_out, active))
        life.sleep_report["rem"] = self._rem_dream()
        life.sleep_report["rem_facts_promoted"] = False

    def sleep_cycle(self, wave_idx=0, downscale_factor=0.992, *, requested=True, max_ticks=None):
        # Единый контур: сон всегда интегрированный (SWS → REM через
        # `life`), легаси-сон без биологии больше не используется.
        core = self.core_organism
        life = core.life
        if (self.evaluation_depth
                or not bool(getattr(core, "learning_enabled", True))
                or not bool(getattr(life, "learning_enabled", True))):
            raise RuntimeError(
                "Sleep consolidation is forbidden during evaluation or while "
                "either organism learning scope is disabled")
        if downscale_factor != 0.992:
            raise ValueError("v20 SWS downscale is fixed at the reported 0.992")
        budget = life.cfg.max_sleep_ticks if max_ticks is None else max_ticks
        if not isinstance(budget, int) or isinstance(budget, bool) or not 0 < budget <= life.cfg.max_sleep_ticks:
            raise ValueError("Sleep tick budget must be a positive integer within max_sleep_ticks")
        start = core.chemistry.time_ms
        if core.chemistry.is_awake:
            if not requested:
                return {"wave_idx": wave_idx, "elapsed_ms": 0.0, "completed": True,
                        "requested": False, "phase": "awake", "budget_ticks": budget}
            core.chemistry.request_sleep()
            self._on_sleep_phase("awake", "nrem")
            self._on_nrem_tick(physical_tick=False)
        for _ in range(budget):
            life.tick(core, torch.zeros(core.moe_cortex.n_in))
            if core.chemistry.is_awake:
                break
        return {**life.sleep_report, "wave_idx": wave_idx, "requested": requested,
                "elapsed_ms": core.chemistry.time_ms - start,
                "completed": core.chemistry.is_awake, "phase": core.chemistry.phase,
                "budget_ticks": budget, "budget_exhausted": not core.chemistry.is_awake,
                "sleep_pressure_after": core.chemistry.s.ado,
                "replay_events": life.replay_events, "replay_synapses": life.replay_synapses}

    def _sleep_cycle_legacy(self, wave_idx: int = 0, downscale_factor: float = 0.992) -> Dict[str, object]:
        """v19 sleep phase (integrated=False): SWS → consolidation → REM, no physiology.

        Verbatim v19 wrapper body; SWS comes from the extracted clean module
        `ziwago.organism.sleep` instead of the old v15 engine import.
        """
        core = self.core_organism
        telemetry: Dict[str, object] = {"wave_idx": int(wave_idx)}

        # ── SWS: гомеостаз и прунинг слабых синапсов ───────────────────────────
        telemetry["sws_homeostasis"] = execute_sws_synaptic_homeostasis_and_pruning(
            core, downscale_factor=downscale_factor)
        # ── SWS: ремонт апоптотических полюсов CA3 (A2/A4) ───────────────────
        telemetry["ca3_apoptosis_repair"] = core.execute_sws_ca3_apoptotic_pole_sanitization()
        # ── Консолидация защищённого ядра в базовую матрицу ───────────────────
        readout = core.dendritic_plateau_readout
        n_act = len(readout.col_to_tok)
        if n_act > 0:
            with torch.no_grad():
                base = readout.w_dend_out[:, :n_act]
                protected = readout.w_core_dend_out[:, :n_act]
                base.add_(0.08 * protected)
            telemetry["core_to_basal_transfer"] = True
            telemetry["slow_reservoir_pct"] = round(
                float(readout.shield.consolidate_into_slow_reservoir(readout.w_dend_out, n_act)), 4)
        # ── Сон снимает давление сна и возвращает бодрствование ──────────────
        chemistry = core.chemistry
        chemistry.s.ado = max(0.0, float(chemistry.s.ado) * 0.35)
        chemistry.is_awake = True
        telemetry["sleep_pressure_after"] = round(float(chemistry.s.ado), 4)
        # ── REM: сновидение по изоморфизмам выученных графов ───────────────────
        telemetry["rem"] = self._rem_dream()
        return telemetry

    def select_action(self, context, evidence):
        core, life = self.core_organism, self.core_organism.life
        # A facade request must not publish evidence before the physical
        # owner admits its mutable configuration or releases a torn latch.
        life._assert_tick_consistent("select_action")
        life.cfg.validate_controls()
        budget = life.cfg.decision_budget_ms
        context = torch.as_tensor(context)
        evidence = torch.as_tensor(evidence)
        if (context.layout != torch.strided or evidence.layout != torch.strided
                or context.is_complex() or evidence.is_complex()):
            raise ValueError("Action context and evidence must be dense real values")
        context = context.detach().float().flatten()
        evidence = evidence.detach().float().flatten()
        if (context.numel() != life.n_input or evidence.numel() != 7
                or not bool(torch.isfinite(context).all()) or not bool(torch.isfinite(evidence).all())
                or bool((evidence < 0).any())):
            raise ValueError("Invalid action context or evidence")
        pending = life.actions.pending
        if pending is not None:
            # A second request cannot borrow the first request's commitment or
            # overwrite its context. The caller must settle/cancel/expire it.
            return {
                **life.action_result,
                "action": int(pending["action"]),
                "committed": True,
                "new_commit": False,
                "decision_id": int(pending["decision_id"]),
                "pending_existing": True,
                "selection_status": "pending_existing",
                "elapsed_ms": 0.0,
                "budget_ms": budget,
                "budget_exhausted": False,
                "sleep_interrupted": False,
            }
        previous_context, previous_evidence = life.action_context, life.action_evidence
        life.action_context = context.clone()
        life.action_evidence = evidence.clone()
        start = core.chemistry.time_ms
        ticks_used = 0
        try:
            for _ in range(budget):
                life.tick(core, context)
                ticks_used += 1
                if life.action_result["committed"] or not core.chemistry.is_awake:
                    break
        except BaseException:
            if ticks_used == 0 and life.torn_tick_report is None:
                # A rejected first tick was state-neutral at its physical
                # boundary; undo only the facade's provisional request.
                life.action_context = previous_context
                life.action_evidence = previous_evidence
            elif life.actions.pending is None:
                life.action_evidence.zero_()
                life.actions.clear_uncommitted_accumulator()
            raise
        committed = bool(life.action_result["committed"])
        sleep_interrupted = bool(not committed and not core.chemistry.is_awake)
        budget_exhausted = bool(not committed and ticks_used >= budget)
        if not committed:
            # No ticket owns this proposal; do not let its evidence or partial
            # accumulator cross into later presentation ticks or requests.
            life.action_evidence.zero_()
            life.actions.clear_uncommitted_accumulator()
        status = ("committed" if committed else
                  "sleep_interrupted" if sleep_interrupted else "budget_exhausted")
        return {**life.action_result,
                "elapsed_ms": core.chemistry.time_ms - start,
                "budget_ms": budget,
                "budget_exhausted": budget_exhausted,
                "sleep_interrupted": sleep_interrupted,
                "selection_status": status}

    def reward(self, decision_id: int, outcome: float, *, learn=True):
        if not math.isfinite(outcome):
            raise ValueError("Outcome must be finite")
        return self.core_organism.life.settle(self.core_organism, decision_id, outcome, learn=learn)

    def save_candidate(self, path: Path, extra_metadata=None, use_fp16=False):
        # Единый контур: кандидат всегда сохраняется в схеме v20 (она несёт
        # и биологическое состояние `life`). Старая схема v19 читается, но
        # больше не порождается — иначе формат снова разойдётся с архитектурой.
        if (int(getattr(self, "evaluation_depth", 0)) > 0
                or int(getattr(self.core_organism, "_evaluation_depth", 0)) > 0):
            raise RuntimeError("Candidate saving is forbidden during evaluation.")
        path = Path(path).resolve()
        if path == (self.root / MASTER_CKPT_REL_PATH).resolve() or "master" in path.name.lower():
            raise PermissionError("Candidate saving cannot overwrite any master")
        if path.exists():
            raise FileExistsError(path)
        if not path.parent.is_dir():
            raise FileNotFoundError(path.parent)
        # `reuse_tensors=True`: снимок ссылается на живые тензоры организма,
        # поэтому подготовка чекпоинта не стоит ещё 2.5 ГБ копий. Запись на
        # диск синхронна — файл соответствует состоянию организма на момент
        # сохранения (замер 16.11: клон снимка упирал обучение в лимит RAM).
        payload, _ = self.core_organism.export_checkpoint_payload(use_fp16=use_fp16,
                                                                   reuse_tensors=True)
        payload["core_runtime_state"]["core"]["loaded_checkpoint_path"] = str(path)
        payload.update({"v20_schema_version": V20_SCHEMA, "v20_state": self.export_v19_state(),
                        "v20_metadata": extra_metadata or {}, "certification": "experimental_unaccepted"})
        validate_verified_envelope(payload, version=20)
        fd, temporary = tempfile.mkstemp(prefix=".v20-", suffix=".pt", dir=path.parent)
        os.close(fd)
        temp = Path(temporary)
        preserve_temp = False
        try:
            torch.save(payload, temp)
            with temp.open("r+b") as stream:
                os.fsync(stream.fileno())
            try:
                _link_candidate_temp(temp, path)
            except CandidatePublishError:
                preserve_temp = True
                raise
        finally:
            if not preserve_temp:
                temp.unlink(missing_ok=True)
        return {"path": str(path), "sha256": file_sha256(path), "schema": V20_SCHEMA, "accepted": False}

    def _save_candidate_legacy(self, path: Path, extra_metadata: Optional[dict] = None, use_fp16: bool = False) -> dict:
        """v19 candidate save (integrated=False): v19 envelope, restores loaded_checkpoint_path.

        Verbatim v19 wrapper body; helpers (V19_SCHEMA, validate_v19_envelope,
        file_sha256) come from ziwago.organism.verified.
        """
        path = Path(path).resolve()
        if path == (self.root / MASTER_CKPT_REL_PATH).resolve() or "master" in path.name.lower():
            raise PermissionError("Candidate saving cannot overwrite any master.")
        if path.exists():
            raise FileExistsError(path)
        if not path.parent.is_dir():
            raise FileNotFoundError(path.parent)
        fd, temporary = tempfile.mkstemp(prefix=".v19-", suffix=".pt", dir=path.parent)
        os.close(fd)
        temp = Path(temporary)
        had_loaded_path = hasattr(self.core_organism, "loaded_checkpoint_path")
        previous_path = getattr(self.core_organism, "loaded_checkpoint_path", None)
        preserve_temp = False
        try:
            payload, _ = self.core_organism.export_checkpoint_payload(use_fp16=use_fp16)
            payload["core_runtime_state"]["core"]["loaded_checkpoint_path"] = str(path)
            payload.update({"v19_schema_version": V19_SCHEMA, "v19_state": self.export_v19_state(),
                            "v19_metadata": extra_metadata or {}, "certification": "experimental_unaccepted"})
            validate_v19_envelope(payload)
            torch.save(payload, temp)
            with temp.open("r+b") as stream:
                os.fsync(stream.fileno())
            try:
                _link_candidate_temp(temp, path)
            except CandidatePublishError:
                preserve_temp = True
                raise
        finally:
            if had_loaded_path:
                self.core_organism.loaded_checkpoint_path = previous_path
            elif hasattr(self.core_organism, "loaded_checkpoint_path"):
                delattr(self.core_organism, "loaded_checkpoint_path")
            if not preserve_temp:
                temp.unlink(missing_ok=True)
        return {"path": str(path), "sha256": file_sha256(path), "schema": V19_SCHEMA, "accepted": False}

    def _load_v20_payload(self, path, payload):
        self.loaded_genesis_state_from_ckpt = False
        validate_verified_envelope(payload, version=20)
        core_state = payload["core_runtime_state"]["core"]
        if "life" not in core_state or "chemistry" not in core_state:
            raise CheckpointCompatibilityError("Missing v20 integrated state")
        self.core_organism.load_self_contained_checkpoint(path, preloaded_payload=payload)
        self.load_v19_state(payload["v20_state"])
        self.loaded_genesis_state_from_ckpt = isinstance(
            payload["v20_state"].get("genesis"), dict)
        self.version = "20.0"
        self.loaded_checkpoint_info = {"schema": V20_SCHEMA, "certification": payload.get("certification")}

    def load_v20_checkpoint(self, path, expected_checkpoint_sha256=None):
        path = Path(path)
        self._consume_checkpoint_payload(
            path, expected_checkpoint_sha256,
            lambda payload: self._load_v20_payload(path, payload))
        return self.loaded_checkpoint_info
