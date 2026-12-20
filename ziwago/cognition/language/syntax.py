"""Синтаксический мост зоны Брока BA44 между аттракторами CA3 (слой L3 language).

Извлечено из монолита train_ziwago_v14_pure_synaptic_dialogue.py (4c split, ARCHITECTURE_MAPPING §7).
Класс самодостаточен: зависимости (encode/decode/get_vec64/vocab) внедряются через
initialize_synaptic_connectors, глобальных связей с v14 нет.
"""

import logging
import json
import math
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


_SNN_UD_LEXICON_PATH = Path(__file__).resolve().parent / "assets" / "ud_ewt_verb_lexicon.json"
_SNN_UD_LEXICON = json.loads(_SNN_UD_LEXICON_PATH.read_text(encoding="utf-8"))
if _SNN_UD_LEXICON.get("schema") != "ziwago.ba44_ud_verb_lexicon.v1":
    raise RuntimeError(f"Unsupported BA44 UD lexicon schema: {_SNN_UD_LEXICON.get('schema')!r}")
_SNN_UD_FRAME_POLICY_PATH = Path(__file__).resolve().parent / "assets" / "ud_ewt_frame_policy.json"
_SNN_UD_FRAME_POLICY = json.loads(_SNN_UD_FRAME_POLICY_PATH.read_text(encoding="utf-8"))
if _SNN_UD_FRAME_POLICY.get("schema") != "ziwago.ba44_ud_frame_policy.v1":
    raise RuntimeError(f"Unsupported BA44 UD frame policy schema: {_SNN_UD_FRAME_POLICY.get('schema')!r}")


class BA44AttractorSyntaxBridge:
    r"""Реализует биофизический **Синтаксический Мост Зоны Брока (`Col0_SYNTAX_BA44` Syntax Bridge)**
    между двумя последовательными смысловыми аттракторами `CA3` ($\vec{Q}_1 \to \vec{Q}_2$):

      Научение получает целевую метку только из наблюдаемого обучающего текста:
      connector ID задаётся найденной поверхностью союза, а не ответом модели.
      Сгенерированный или самостоятельно выбранный мост не является целевой меткой.

      1. ПОЧЕМУ БЕЗ МОСТА ПОЛУЧАЛАСЬ СКЛЕЙКА ДВУХ ОТДЕЛЬНЫХ ПРЕДЛОЖЕНИЙ (АТТРАКТОРНАЯ КОНКАТЕНАЦИЯ):
         Когда первый аттрактор $\vec{Q}_1$ доходил до конца своей клаузы, он генерировал терминальную точку `.`
         (или `!`), а второй аттрактор $\vec{Q}_2$ стартовал с заглавной буквы и вводного междометия (`"Yes,"`, `"Ah,"`, `"That sounds great!"`).

      2. КАК РАБОТАЕТ СИНТАКСИЧЕСКИЙ МОСТ `Col0_SYNTAX_BA44` + `SON`:
         - **Обучаемая синаптическая матрица дискурсивных связок $W_{\text{BA44\_bridge}} \in \mathbb{R}^{192 \times K_{\text{conj}}}$**:
           Принимает 192-мерный вектор перехода $[\vec{Q}_1(64),\; \vec{Q}_2(64),\; \vec{v}_{\text{rel\_stimulus}}(64)]$
           и возбуждает синаптические ансамбли подчинительных и сочинительных союзов зоны Брока:
           * `", while"` (одновременность двух процессов),
           * `", and"` (соединение двух фактов),
           * `", before"` / `", after"` (временная последовательность),
           * `", whereas"` / `", as"` (причинно-сопоставительная связь).
         - **Торможение ранней точки (`Period Inhibition Gate` от `SON`)**:
           Когда `Pole_1` доходит до финального токена, но в префронтальной очереди ещё ждёт невысказанный `Pole_2`
           (ненулевой `Epistemic Drive` в `SON`), тормозные интернейроны `BA44` **блокируют точку `.`/`!`** в конце `Pole_1`
           и вместо неё генерируют через $W_{\text{BA44\_bridge}}$ синтаксический мост (например, `", while"` или `", and"`)!
         - **Латеральное подавление повторных приветствий, заглавных букв и инфинитивных швов (`Interjection, Capital & Infinitive Seam Suppression`)**:
           При входе во второй аттрактор `Pole_2` после союза (`", while"` / `", before"` / `", and"`) зона Брока `BA44`
           подавляет стартовые междометия диалога (`"Yes,"`, `"Ah,"`, `"That sounds great!"`), переводит регистр
           первого слова второй клаузы в строчный, а после подчинительных союзов (`", before"`, `", after"`, `", while"`, `", because"`)
           заменяет начальный инфинитивный маркер `"To <verb>"` на личное подлежащее `"you <verb>"` (или `"he <verb>"`),
           устраняя грамматический шов `"before to fix"` -> `"before you fix"`!"""

    BRIDGE_CONNECTORS = (
        ("while", ", while"),
        ("before", ", before"),
        ("after", ", after"),
        ("because", ", because"),
        ("and", ", and"),
    )

    # Параметры научения моста (все — числа, которые попадают в отчёт score_bridges):
    #  - шаг столбца: локальное хеббовское притяжение к направлению реального перехода;
    #  - бонус за лексический триггер союза в стимуле — ПОПРАВКА к матричному вкладу,
    #    а не доминанта (было 0.85 против косинуса в [-1, 1]);
    #  - остаточный приор сочинительного моста ", and" (CONNECTOR_AND_IDX), когда ни
    #    матрица, ни триггер ничего не говорят.
    BRIDGE_LR = 0.35
    TRIGGER_BONUS = 0.10
    TONIC_BIAS = 0.03
    CONNECTOR_AND_IDX = 4
    SNN_SYNTAX_DECAY = 0.82
    SNN_SYNTAX_GAIN = 0.20
    # Keep explicit PUSH/POP cues available when the spiking readout is silent.
    # Semantic and connector votes remain gated by measured spike activity.
    SNN_SYNTAX_STRUCTURAL_FALLBACK_GATE = 0.25
    SNN_SYNTAX_CANDIDATE_BUDGET = 512
    SNN_UD_VERB_FORM_LEMMAS = _SNN_UD_LEXICON["entries"]
    SNN_UD_TRANSITIVE_LEMMAS = frozenset(_SNN_UD_LEXICON["transitive_lemmas"])
    SNN_UD_LEXICON_SOURCE_SHA256 = str(_SNN_UD_LEXICON["source_sha256"])
    SNN_UD_LEXICON_CONFIDENCE = float(_SNN_UD_LEXICON["confidence_threshold"])
    SNN_UD_TRANSITIVITY_THRESHOLD = float(_SNN_UD_LEXICON["transitivity_object_evidence_threshold"])
    SNN_UD_MIN_VERB_OCCURRENCES = int(_SNN_UD_LEXICON["minimum_verb_occurrences_for_transitivity"])
    SNN_UD_FRAME_MARKERS = frozenset(
        set(_SNN_UD_FRAME_POLICY["training"]["frame_marker_forms"])
        | set(_SNN_UD_FRAME_POLICY["training"]["subject_relative_forms"]))
    SNN_UD_SUBJECT_RELATIVES = frozenset(
        _SNN_UD_FRAME_POLICY["training"]["subject_relative_forms"])
    SNN_RELATIVE_MARKERS = frozenset({
        "that", "which", "who", "whom", "whose", "when", "where",
        "while", "because", "if", "although", "before", "after",
    }) | SNN_UD_FRAME_MARKERS
    SNN_SUBJECT_RELATIVES = frozenset({"who", "which", "that", "whose"}) | SNN_UD_SUBJECT_RELATIVES
    SNN_SYMBOLIC_PUSH_MARKERS = frozenset({
        "who", "whom", "whose", "which", "because", "if", "although",
        "while", "before", "after", "whether", "until", "though", "unless",
        "once", "since", "whereas", "whilst",
    })
    SNN_UD_FRAME_POLICY = _SNN_UD_FRAME_POLICY
    SNN_UD_FRAME_POLICY_FEATURES = tuple(_SNN_UD_FRAME_POLICY["features"])
    SNN_UD_FRAME_POLICY_ACTIONS = tuple(_SNN_UD_FRAME_POLICY["actions"])
    SNN_PRONOUNS = frozenset({
        "i", "you", "he", "she", "it", "we", "they", "who", "whom",
        "me", "him", "her", "us", "them", "someone", "anyone",
    })
    SNN_DETERMINERS = frozenset({
        "a", "an", "the", "this", "that", "these", "those", "my", "your",
        "his", "her", "its", "our", "their", "some", "each", "every",
    })
    SNN_AUXILIARIES = frozenset({
        "am", "is", "are", "was", "were", "be", "been", "being", "has",
        "have", "had", "do", "does", "did", "can", "could", "will", "would",
        "shall", "should", "may", "might", "must",
    })
    SNN_VERB_LEMMAS = frozenset({
        "be", "have", "do", "say", "get", "make", "go", "know", "take", "see",
        "come", "think", "look", "want", "give", "use", "find", "tell", "ask",
        "work", "call", "try", "need", "feel", "become", "leave", "put", "keep",
        "let", "begin", "seem", "help", "talk", "turn", "start", "show", "hear",
        "play", "run", "move", "live", "believe", "bring", "happen", "write",
        "provide", "sit", "stand", "lose", "pay", "meet", "include", "state",
        "sleep", "bark", "eat", "drink", "read", "build", "hold", "follow",
        "open", "close", "reach", "remain", "continue", "change", "require",
        "agree", "stop", "plan", "drop",
    })
    SNN_TRANSITIVE_VERBS = frozenset({
        "have", "make", "know", "take", "see", "want", "give", "use", "find",
        "tell", "ask", "call", "need", "put", "keep", "let", "show", "hear",
        "bring", "write", "pay", "meet", "include", "state", "eat", "drink",
        "read", "build", "hold", "follow", "open", "close", "reach", "require",
    })
    SNN_IRREGULAR_VERBS = {
        "am": "be", "is": "be", "are": "be", "was": "be", "were": "be",
        "been": "be", "being": "be", "has": "have", "had": "have", "does": "do",
        "did": "do", "said": "say", "got": "get", "made": "make", "went": "go",
        "knew": "know", "took": "take", "saw": "see", "came": "come", "thought": "think",
        "gave": "give", "found": "find", "told": "tell", "felt": "feel", "left": "leave",
        "kept": "keep", "began": "begin", "heard": "hear", "ran": "run", "brought": "bring",
        "wrote": "write", "sat": "sit", "stood": "stand", "lost": "lose", "paid": "pay",
        "met": "meet", "slept": "sleep", "ate": "eat", "drank": "drink", "read": "read",
        "built": "build", "held": "hold", "wore": "wear", "included": "include",
        "stated": "state", "worked": "work", "called": "call",
        "provided": "provide", "continued": "continue", "reached": "reach",
        "agreed": "agree",
    }

    def __init__(self, d_vec: int = 64, seed: int = 1444):
        g = torch.Generator().manual_seed(seed)
        self.d_vec = int(d_vec)
        self.n_connectors = len(self.BRIDGE_CONNECTORS)
        # Синаптическая матрица зоны Брока BA44: [3 * 64 = 192, n_connectors]
        self.w_ba44_bridge = F.normalize(torch.randn(d_vec * 3, self.n_connectors, generator=g), p=2, dim=0)
        self.connector_token_seqs: Dict[int, List[int]] = {}
        self.connector_trigger_vecs: Dict[int, torch.Tensor] = {}
        self.connector_trigger_ids: Dict[int, int] = {}
        self.connector_trigger_id_sets: Dict[int, set[int]] = {}
        self.clause_marker_id_sets: Dict[str, set[int]] = {}
        self.clause_marker_primary_ids: Dict[str, int] = {}
        self.lowercase_token_map: Dict[int, int] = {}
        self.tpj_2nd_to_3rd_map: Dict[int, int] = {}
        self.tpj_2nd_to_3rd_fem_map: Dict[int, int] = {}
        self.tpj_3rd_trigger_ids: set[int] = set()
        self.tpj_3rd_fem_trigger_ids: set[int] = set()
        self.tpj_1st_trigger_ids: set[int] = set()
        self.you_subject_token_id: int = 345
        self.he_subject_token_id: int = 339
        self.she_subject_token_id: int = 673
        self.interjection_prefix_tokens: set[str] = {"yes", "ah", "oh", "well", "hey", "hi", "hello", "sure", "certainly"}
        # Телеметрия онлайн-научения моста: сколько раз столбец обновлялся на реальном
        # переходе и какой косинус был у входа с этим столбцом сразу после обновления.
        self.bridge_learn_events: Dict[int, int] = {}
        self.bridge_last_cos: Dict[int, float] = {}

    def initialize_synaptic_connectors(self, encode_fn, decode_fn, get_vec64_fn, vocab_map: Dict[str, int]) -> None:
        r"""Задаёт начальные столбцы из лексических векторов союзов (`while`, `before`, `after`, `because`, `and`),
        строит отображение заглавных токенов в строчные и инициализирует **TPJ Deictic Shift**.
        Лексическая инициализация не является меткой перехода и не вызывает `learn_bridge_transition`."""
        with torch.no_grad():
            comma_id = int(vocab_map.get(",", 11))
            for idx, (trig_word, bridge_phrase) in enumerate(self.BRIDGE_CONNECTORS):
                t_ids = encode_fn(" " + trig_word)
                cap_word = trig_word[0].upper() + trig_word[1:]
                cap_ids_space = encode_fn(" " + cap_word)
                cap_ids_start = encode_fn(cap_word)
                # Токен ',' (без пробела перед запятой!) + токен ' while' / ' and' / ' before'
                self.connector_token_seqs[idx] = [comma_id] + t_ids
                self.connector_trigger_ids[idx] = int(t_ids[0])
                trig_set = {int(t_ids[0])}
                if cap_ids_space:
                    trig_set.add(int(cap_ids_space[0]))
                if cap_ids_start:
                    trig_set.add(int(cap_ids_start[0]))
                self.connector_trigger_id_sets[idx] = trig_set
                t_vec = get_vec64_fn(t_ids[0])
                self.connector_trigger_vecs[idx] = t_vec
                probe_192 = F.normalize(torch.cat([t_vec, t_vec, t_vec], dim=0), p=2, dim=0)
                self.w_ba44_bridge[:, idx] = F.normalize(0.15 * self.w_ba44_bridge[:, idx] + 0.85 * probe_192, p=2, dim=0)

            for tok_str, tid in vocab_map.items():
                if len(tok_str) >= 2 and tok_str.startswith("Ġ") and tok_str[1].isupper():
                    low_key = "Ġ" + tok_str[1].lower() + tok_str[2:]
                    if low_key in vocab_map:
                        self.lowercase_token_map[int(tid)] = int(vocab_map[low_key])
                elif len(tok_str) >= 2 and tok_str[0].isupper():
                    low_space_key = "Ġ" + tok_str[0].lower() + tok_str[1:]
                    if low_space_key in vocab_map:
                        self.lowercase_token_map[int(tid)] = int(vocab_map[low_space_key])

            missing_markers = []
            for marker in sorted(self.SNN_RELATIVE_MARKERS):
                marker_ids = set()
                primary_ids = []
                for surface in (" " + marker, marker, " " + marker.capitalize(), marker.capitalize()):
                    ids = encode_fn(surface)
                    if ids:
                        marker_ids.add(int(ids[0]))
                        primary_ids.append(int(ids[0]))
                if marker_ids:
                    self.clause_marker_id_sets[marker] = marker_ids
                    self.clause_marker_primary_ids[marker] = primary_ids[0]
                else:
                    missing_markers.append(marker)
            if missing_markers:
                warnings.warn(
                    "Tokenizer did not encode BA44 clause markers; their frame "
                    f"vectors will be zero: {', '.join(missing_markers)}",
                    RuntimeWarning,
                    stacklevel=2,
                )

            you_ids = encode_fn(" you")
            if you_ids:
                self.you_subject_token_id = int(you_ids[0])
            he_ids = encode_fn(" he")
            if he_ids:
                self.he_subject_token_id = int(he_ids[0])
            she_ids = encode_fn(" she")
            if she_ids:
                self.she_subject_token_id = int(she_ids[0])

            # Инициализируем синаптическую проекцию TPJ (Temporoparietal Junction) для сдвига 2-го лица -> 3-е лицо (мужской и женский род)
            deictic_pairs = [
                ("Your", "His"),
                (" your", " his"),
                ("You", "He"),
                (" you", " he"),
                (" are", " is"),
            ]
            for src_w, tgt_w in deictic_pairs:
                s_ids = encode_fn(src_w)
                t_ids = encode_fn(tgt_w)
                if len(s_ids) == 1 and len(t_ids) == 1:
                    self.tpj_2nd_to_3rd_map[int(s_ids[0])] = int(t_ids[0])

            deictic_fem_pairs = [
                ("Your", "Her"),
                (" your", " her"),
                ("You", "She"),
                (" you", " she"),
                (" are", " is"),
            ]
            for src_w, tgt_w in deictic_fem_pairs:
                s_ids = encode_fn(src_w)
                t_ids = encode_fn(tgt_w)
                if len(s_ids) == 1 and len(t_ids) == 1:
                    self.tpj_2nd_to_3rd_fem_map[int(s_ids[0])] = int(t_ids[0])

            for w3 in (" he", "He", " him", " his", "His"):
                ids3 = encode_fn(w3)
                if ids3:
                    self.tpj_3rd_trigger_ids.add(int(ids3[0]))
            for w3f in (" she", "She", " her", "Her"):
                ids3f = encode_fn(w3f)
                if ids3f:
                    self.tpj_3rd_fem_trigger_ids.add(int(ids3f[0]))
            for w1 in (" I", "I", " my", "My", " me", " am"):
                ids1 = encode_fn(w1)
                if ids1:
                    self.tpj_1st_trigger_ids.add(int(ids1[0]))

    def apply_tpj_deictic_perspective_shift(
        self,
        clause_ids: List[int],
        stimulus_ids: List[int],
        decode_fn,
    ) -> List[int]:
        """Височно-теменной узел (`TPJ Deictic Perspective Shift`):
          - Если во входном стимуле активированы рецепторы 3-го лица (`he / his / him` или `she / her`) и НЕТ рецепторов 1-го лица (`I / my / me`),
            то при генерации клаузы самоидентификации или совета (`"Your name is..."`, `"in your..."`)
            синапсы `TPJ` переключают местоимения во 3-е лицо мужского или женского рода."""
        stim_set = set(int(t) for t in stimulus_ids)
        has_1st = bool(stim_set & self.tpj_1st_trigger_ids)
        is_third_masc = bool(stim_set & self.tpj_3rd_trigger_ids) and not has_1st
        is_third_fem = bool(stim_set & self.tpj_3rd_fem_trigger_ids) and not has_1st

        out: List[int] = []
        for pos, tid in enumerate(clause_ids):
            t_cur = int(tid)
            if pos > 0 and decode_fn(t_cur).strip() == "You" and t_cur in self.lowercase_token_map:
                t_cur = self.lowercase_token_map[t_cur]
            if is_third_fem and t_cur in self.tpj_2nd_to_3rd_fem_map:
                t_cur = self.tpj_2nd_to_3rd_fem_map[t_cur]
            elif is_third_masc and t_cur in self.tpj_2nd_to_3rd_map:
                t_cur = self.tpj_2nd_to_3rd_map[t_cur]
            out.append(t_cur)
        return out

    def _bridge_input(self, pole1_vec, pole2_vec, stim_vec64) -> torch.Tensor:
        r"""Единственная формула входа моста, общая для научения и для оценки:
        $\vec{x} = \mathrm{normalize}\big([\hat{Q}_1(64),\; \hat{Q}_2(64),\; \hat{v}_{\text{stim}}(64)]\big)$,
        где каждая треть сначала приводится к единичной норме.
        Нормировка ПО-третям обязательна: иначе сырой вектор стимула ($\|v\|\approx 8$ против
        единичных полюсов) забирает 87 % нормы входа, и косинус при научении и при выборе
        считается по разным геометриям (измерено: 0.99 после научения → 0.72 при выборе).
        Общий конструктор обязателен: иначе столбец учится на одном входе, а выбирается по другому."""
        w = self.w_ba44_bridge
        parts: List[torch.Tensor] = []
        for name, vec in (("pole1_vec", pole1_vec), ("pole2_vec", pole2_vec), ("stim_vec64", stim_vec64)):
            t = torch.as_tensor(vec).detach().to(dtype=w.dtype, device=w.device).reshape(-1)
            if int(t.numel()) != self.d_vec:
                raise ValueError(f"{name}: ожидалось {self.d_vec} компонент, получено {int(t.numel())}")
            parts.append(F.normalize(t, p=2, dim=0))
        return F.normalize(torch.cat(parts, dim=0), p=2, dim=0)

    @classmethod
    def _snn_normalize_word(cls, word: str) -> str:
        return re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "",
                      str(word).casefold().replace("’", "'"))

    @classmethod
    def _snn_word_info(cls, word: str) -> Tuple[str, str]:
        value = cls._snn_normalize_word(word)
        if not value:
            return "punct", ""
        if value == "who's":
            # GPT-style BPE may join the relative opener and possessive marker.
            # Keep the opener visible to the frame stack instead of treating
            # "who's" as an unanalysed content word.
            return "marker", "who"
        if value in cls.SNN_RELATIVE_MARKERS:
            return "marker", value
        if value in cls.SNN_AUXILIARIES:
            return "verb", cls.SNN_IRREGULAR_VERBS.get(value, value)
        ud_lemma = cls.SNN_UD_VERB_FORM_LEMMAS.get(value)
        if ud_lemma is not None:
            return "verb", str(ud_lemma)
        lemma = cls.SNN_IRREGULAR_VERBS.get(value)
        if lemma is None:
            if value.endswith("ies") and len(value) > 4:
                lemma = value[:-3] + "y"
            elif value.endswith("ied") and len(value) > 4:
                lemma = value[:-3] + "y"
            elif value.endswith("ing") and len(value) > 4:
                lemma = value[:-3]
                if (len(lemma) >= 2 and lemma[-1] == lemma[-2]
                        and lemma[-1] not in "aeiou"):
                    lemma = lemma[:-1]
            elif value.endswith("ed") and len(value) > 4:
                lemma = value[:-2]
                if (len(lemma) >= 2 and lemma[-1] == lemma[-2]
                        and lemma[-1] not in "aeiou"):
                    lemma = lemma[:-1]
            elif value.endswith("s") and len(value) > 3:
                lemma = value[:-1]
            else:
                lemma = value
        if lemma in cls.SNN_VERB_LEMMAS or value in cls.SNN_VERB_LEMMAS:
            return "verb", lemma
        if value in cls.SNN_PRONOUNS:
            return "pronoun", value
        if value in cls.SNN_DETERMINERS:
            return "determiner", value
        if value in {"and", "or", "but", "nor"}:
            return "conjunction", value
        if value in {"to", "of", "in", "on", "at", "by", "for", "with", "from", "as"}:
            return "preposition", value
        if value.isalpha() and len(value) > 1:
            return "noun", value
        return "other", value

    @classmethod
    def _snn_frame_action_probabilities(cls, features) -> List[float]:
        """Four-way UD-trained local CE policy over STAY/PUSH/POP/POP_PUSH."""
        weights = cls.SNN_UD_FRAME_POLICY["weights"]
        if len(features) != len(cls.SNN_UD_FRAME_POLICY_FEATURES):
            raise ValueError("BA44 frame-policy feature dimension mismatch")
        logits = [sum(float(features[i]) * float(weights[i][action])
                      for i in range(len(features)))
                  for action in range(len(cls.SNN_UD_FRAME_POLICY_ACTIONS))]
        peak = max(logits)
        exp = [math.exp(max(-60.0, min(0.0, value - peak))) for value in logits]
        denominator = max(1e-12, sum(exp))
        return [value / denominator for value in exp]

    @staticmethod
    def _snn_frame_policy_features(kind: str, previous_kind: str, state: Dict[str, object],
                                   candidate_eos: bool = False,
                                   previous_content: Optional[bool] = None) -> List[float]:
        """Shared train/runtime feature ordering for the UD frame policy."""
        return [
            1.0, float(kind == "marker"), float(kind == "verb"),
            float(kind in {"noun", "pronoun"}),
            float(previous_kind in {"noun", "pronoun", "verb"}
                  if previous_content is None else previous_content),
            float(int(state.get("stack_depth", 0)) > 0),
            float(bool(state.get("closure_ready", False))),
            float(bool(state.get("parent_frame_open", False))),
            float(bool(state.get("predicate_seen", False))),
            float(bool(state.get("subject_seen", False))),
            float(bool(state.get("object_seen", False))),
            float(candidate_eos),
        ]

    @staticmethod
    def _decode_prefix_words(token_ids, decode_fn):
        words, current = [], ""
        for token_id in token_ids:
            piece = str(decode_fn(int(token_id)))
            if not piece:
                continue
            stripped = piece.strip()
            if not stripped:
                continue
            begins_word = piece[:1].isspace()
            punctuation_only = all(not char.isalnum() and char not in "'" for char in stripped)
            if punctuation_only:
                if current:
                    words.append(current)
                    current = ""
                continue
            if begins_word and current:
                words.append(current)
                current = ""
            current += stripped
        if current:
            words.append(current)
        return words

    @staticmethod
    def _decode_prefix_words_with_vectors(token_ids, decode_fn, get_vec64_fn, base):
        words, current, current_vec = [], "", None

        def flush():
            nonlocal current, current_vec
            if current:
                words.append((current, current_vec if current_vec is not None else base))
            current, current_vec = "", None

        for token_id in token_ids:
            piece = str(decode_fn(int(token_id)))
            stripped = piece.strip()
            if not stripped:
                continue
            punctuation_only = all(not char.isalnum() and char not in "'" for char in stripped)
            if punctuation_only:
                flush()
                continue
            if piece[:1].isspace() and current:
                flush()
            current += stripped
            try:
                vector = torch.as_tensor(get_vec64_fn(int(token_id))).detach().to(
                    dtype=base.dtype, device=base.device).reshape(-1)
                if vector.numel() == base.numel():
                    current_vec = vector if current_vec is None else current_vec + vector
            except (IndexError, KeyError, RuntimeError, TypeError, ValueError):
                pass
        flush()
        return words

    @staticmethod
    def _snn_frame_open(frame):
        """Whether a frame has enough observed material to resume after POP."""
        return bool(frame.get("predicate_seen") or frame.get("subject"))

    def snn_frame_context(self, stimulus_vec, prefix_ids, decode_fn, get_vec64_fn):
        """Build a soft, decaying clause-frame context for live SNN readout.

        Clause markers snapshot the active attractor as a parent frame. The UD
        action head resolves ambiguous marker PUSHes and resumed subject/EOS
        POPs; a resumed predicate remains a symbolic cue. Punctuation is not a
        POP gate. Returned vectors feed TDR and the spiking token input.
        """
        base = torch.as_tensor(stimulus_vec).detach().float().reshape(-1)
        if base.numel() != self.d_vec:
            raise ValueError(f"stimulus_vec must have {self.d_vec} values")
        base = F.normalize(base, p=2, dim=0)
        frames = [{"context": base.clone(), "predicate": "", "predicate_seen": False,
                   "subject": False, "object": False, "age": 0, "marker": "ROOT"}]
        marker_words = []
        ud_verb_lexicon_hits = 0
        previous_kind = ""
        previous_content = False
        learned_push_transitions = 0
        symbolic_push_transitions = 0
        learned_push_probabilities = []
        learned_pop_transitions = 0
        symbolic_pop_transitions = 0
        learned_pop_probabilities = []
        prefix_words = self._decode_prefix_words_with_vectors(
            prefix_ids, decode_fn, get_vec64_fn, base)
        for word, token_vec in prefix_words:
            kind, lemma = self._snn_word_info(word)
            ud_verb_lexicon_hits += int(
                self._snn_normalize_word(word) in self.SNN_UD_VERB_FORM_LEMMAS)
            candidate_eos = str(word).strip().casefold() in {
                "<|endoftext|>", "<eos>", "eos"}
            frame = frames[-1]
            closure_ready = bool(
                len(frames) > 1 and self._snn_frame_complete(frame)
                and self._snn_frame_open(frames[-2]))
            if closure_ready:
                policy_state = {
                    "stack_depth": len(frames) - 1,
                    "closure_ready": True,
                    "parent_frame_open": self._snn_frame_open(frames[-2]),
                    "predicate_seen": bool(frame["predicate_seen"]),
                    "subject_seen": bool(frame["subject"]),
                    "object_seen": bool(frame["object"]),
                }
                policy_features = self._snn_frame_policy_features(
                    kind, previous_kind, policy_state, candidate_eos=candidate_eos,
                    previous_content=previous_content)
                action_probabilities = self._snn_frame_action_probabilities(policy_features)
                pop_threshold = float(self.SNN_UD_FRAME_POLICY["training"]["optimizer"].get(
                    "runtime_event_thresholds", {}).get("POP", 0.5))
                learned_pop_raw = float(action_probabilities[2])
                learned_pop_probabilities.append(learned_pop_raw)
                # A resumed predicate is an exact symbolic cue. For a resumed
                # subject, object, or EOS, require the high-precision UD head.
                symbolic_pop = kind == "verb" and previous_kind != "conjunction"
                learned_pop_trigger = learned_pop_raw >= pop_threshold and (
                    kind in {"noun", "pronoun"} or candidate_eos)
                if symbolic_pop or learned_pop_trigger:
                    frames.pop()
                    symbolic_pop_transitions += int(symbolic_pop)
                    learned_pop_transitions += int(not symbolic_pop and learned_pop_trigger)
            frame = frames[-1]
            parent_open = self._snn_frame_open(frame)
            policy_state = {
                "stack_depth": len(frames) - 1,
                "closure_ready": bool(
                    len(frames) > 1 and self._snn_frame_complete(frame)
                    and self._snn_frame_open(frames[-2])),
                "parent_frame_open": parent_open,
                "predicate_seen": bool(frame["predicate_seen"]),
                "subject_seen": bool(frame["subject"]),
                "object_seen": bool(frame["object"]),
            }
            push_features = self._snn_frame_policy_features(
                kind, previous_kind, policy_state, candidate_eos=candidate_eos,
                previous_content=previous_content)
            push_probabilities = self._snn_frame_action_probabilities(push_features)
            push_threshold = float(self.SNN_UD_FRAME_POLICY["training"]["optimizer"].get(
                "runtime_event_thresholds", {}).get("PUSH", 0.5))
            learned_push_probability = float(push_probabilities[1])
            learned_push_probabilities.append(learned_push_probability)
            symbolic_push = bool(
                kind == "marker" and previous_content
                and lemma in (self.SNN_SYMBOLIC_PUSH_MARKERS | self.SNN_SUBJECT_RELATIVES))
            learned_push = bool(
                kind == "marker" and previous_content and parent_open
                and learned_push_probability >= push_threshold)
            if (kind == "marker" and parent_open
                    and (symbolic_push or learned_push)):
                relative_subject = bool(
                    lemma in {"who", "which"}
                    or (lemma == "that" and previous_kind in {"noun", "pronoun"}))
                marker_words.append(lemma)
                child = {"context": F.normalize(
                             frames[-1]["context"] + self.get_marker_vector(lemma, get_vec64_fn),
                             p=2, dim=0),
                         "predicate": "", "predicate_seen": False,
                         "subject": relative_subject,
                         "object": False, "age": 0, "marker": lemma}
                frames.append(child)
                symbolic_push_transitions += int(symbolic_push)
                learned_push_transitions += int(not symbolic_push and learned_push)
                previous_kind = kind
                previous_content = relative_subject
                continue
            frame = frames[-1]
            frame["age"] += 1
            if kind == "verb":
                frame["predicate"] = lemma
                frame["predicate_seen"] = True
            elif kind == "pronoun":
                if frame["predicate_seen"] and frame["subject"] and not frame["object"]:
                    frame["object"] = True
                else:
                    frame["subject"] = True
            elif kind == "noun":
                if frame["predicate_seen"]:
                    if not frame["subject"]:
                        frame["subject"] = True
                    elif lemma not in {"time", "way", "people"}:
                        frame["object"] = True
                elif not frame["subject"]:
                    # A relative clause can open inside the matrix subject NP,
                    # before the matrix predicate has appeared.
                    frame["subject"] = True
            # A light leaky attractor keeps local lexical content while the
            # parent frame remains available as an explicit competing trace.
            token_vec = torch.as_tensor(token_vec).detach().to(dtype=base.dtype, device=base.device).reshape(-1)
            if token_vec.numel() == self.d_vec:
                frame["context"] = F.normalize(
                    self.SNN_SYNTAX_DECAY * frame["context"]
                    + (1.0 - self.SNN_SYNTAX_DECAY) * F.normalize(token_vec, p=2, dim=0),
                    p=2, dim=0)
            previous_kind = kind
            previous_content = kind in {"noun", "pronoun", "verb"} or (
                kind == "marker" and lemma in self.SNN_SUBJECT_RELATIVES)
        active = frames[-1]["context"]
        for depth, frame in enumerate(reversed(frames[:-1]), 1):
            parent_weight = 0.45 / float(depth + len(frames) - 1)
            active = F.normalize(active + parent_weight * frame["context"], p=2, dim=0)
        return active.to(stimulus_vec), {
            "stack_depth": len(frames) - 1,
            "active_marker": frames[-1]["marker"],
            "marker_sequence": marker_words,
            "predicate_seen": bool(frames[-1]["predicate_seen"]),
            "subject_seen": bool(frames[-1]["subject"]),
            "object_seen": bool(frames[-1]["object"]),
            "valency_open": bool(frames[-1]["predicate_seen"] and not self._snn_frame_complete(frames[-1])),
            "parent_predicate_open": bool(len(frames) > 1 and frames[-2]["predicate_seen"]),
            "parent_frame_open": bool(len(frames) > 1 and self._snn_frame_open(frames[-2])),
            "closure_ready": bool(len(frames) > 1 and self._snn_frame_complete(frames[-1])
                                   and self._snn_frame_open(frames[-2])),
            "frame_policy_learned_pop_transitions": learned_pop_transitions,
            "frame_policy_symbolic_pop_transitions": symbolic_pop_transitions,
            "frame_policy_max_POP_probability": max(learned_pop_probabilities, default=0.0),
            "frame_policy_learned_push_transitions": learned_push_transitions,
            "frame_policy_symbolic_push_transitions": symbolic_push_transitions,
            "frame_policy_max_PUSH_probability": max(learned_push_probabilities, default=0.0),
            "ud_verb_lexicon_hits": ud_verb_lexicon_hits,
            "ud_verb_lexicon_entries": len(self.SNN_UD_VERB_FORM_LEMMAS),
            "ud_transitive_lemma_entries": len(self.SNN_UD_TRANSITIVE_LEMMAS),
            "ud_verb_lexicon_source_sha256": self.SNN_UD_LEXICON_SOURCE_SHA256,
            "ud_verb_lexicon_confidence": self.SNN_UD_LEXICON_CONFIDENCE,
            "ud_transitivity_threshold": self.SNN_UD_TRANSITIVITY_THRESHOLD,
            "ud_min_verb_occurrences": self.SNN_UD_MIN_VERB_OCCURRENCES,
            "ud_frame_policy_source_sha256": self.SNN_UD_FRAME_POLICY["train_sha256"],
            "ud_frame_policy_train_examples": sum(
                self.SNN_UD_FRAME_POLICY["training"]["action_counts"].values()),
            "ud_frame_policy_validation_macro_f1": float(
                self.SNN_UD_FRAME_POLICY["validation"]["metrics"]["macro_f1"]),
            "ud_frame_policy_validation_accuracy": float(
                self.SNN_UD_FRAME_POLICY["validation"]["metrics"]["accuracy"]),
        }

    @classmethod
    def _snn_frame_complete(cls, frame):
        predicate = str(frame.get("predicate", ""))
        if not frame.get("predicate_seen") or not frame.get("subject"):
            return False
        return (predicate not in cls.SNN_TRANSITIVE_VERBS
                and predicate not in cls.SNN_UD_TRANSITIVE_LEMMAS) or bool(frame.get("object"))

    def get_marker_vector(self, marker, get_vec64_fn):
        ids = self.clause_marker_id_sets.get(str(marker), set())
        if not ids:
            return torch.zeros(self.d_vec, dtype=self.w_ba44_bridge.dtype,
                               device=self.w_ba44_bridge.device)
        try:
            token_id = self.clause_marker_primary_ids.get(str(marker), min(ids))
            return F.normalize(torch.as_tensor(get_vec64_fn(token_id)).detach().to(
                dtype=self.w_ba44_bridge.dtype, device=self.w_ba44_bridge.device).reshape(-1), p=2, dim=0)
        except (IndexError, KeyError, RuntimeError, TypeError, ValueError):
            return torch.zeros(self.d_vec, dtype=self.w_ba44_bridge.dtype,
                               device=self.w_ba44_bridge.device)

    def modulate_snn_candidates(self, stimulus_vec, prefix_ids, candidate_ids, logits,
                                decode_fn, get_vec64_fn, spiking_logits=None, frame_state=None,
                                active_context=None):
        """Add a small structure proposal to the live spiking/TDR competition.

        The proposal never removes candidates and never forces a transition.
        POP is cued by a predicate-complete child frame under an active parent,
        independent of comma/punctuation. All changes are returned as telemetry.
        """
        if not candidate_ids or logits.numel() != len(candidate_ids):
            return logits, {"enabled": False, "reason": "empty_or_misaligned_candidates"}
        computed_context = None
        if frame_state is None or active_context is None:
            computed_context, computed_state = self.snn_frame_context(
                stimulus_vec, prefix_ids, decode_fn, get_vec64_fn)
            if frame_state is None:
                frame_state = computed_state
        state = frame_state
        base = torch.as_tensor(logits).detach()
        if spiking_logits is not None:
            spike_values = torch.as_tensor(spiking_logits).detach()
            if spike_values.shape != base.shape:
                raise ValueError(
                    "spiking_logits must be aligned one-to-one with syntax logits: "
                    f"got {tuple(spike_values.shape)} and {tuple(base.shape)}"
                )
        else:
            spike_values = None
        result = base.clone()
        spread = max(float(base.float().std()), 0.05) if base.numel() > 1 else 0.05
        if spiking_logits is None:
            spike_gate = 1.0
        else:
            spike_norm = float(spike_values.float().norm().item())
            base_norm = float(base.float().norm().item())
            spike_gate = spike_norm / max(spike_norm + base_norm, 1e-8)
        if len(candidate_ids) > int(self.SNN_SYNTAX_CANDIDATE_BUDGET):
            return result, {
                "enabled": True, "candidate_bias_applied": False,
                "candidate_bias_skip_reason": "candidate_budget",
                "candidate_count": len(candidate_ids),
                "candidate_budget": int(self.SNN_SYNTAX_CANDIDATE_BUDGET),
                "stack_depth": int(state["stack_depth"]),
                "active_marker": state["active_marker"],
                "predicate_seen": state["predicate_seen"],
                "subject_seen": state["subject_seen"],
                "object_seen": state["object_seen"],
                "valency_open": state["valency_open"],
                "parent_predicate_open": state["parent_predicate_open"],
                "parent_frame_open": state["parent_frame_open"],
                "closure_ready": state["closure_ready"],
                "frame_policy_learned_pop_transitions": int(
                    state.get("frame_policy_learned_pop_transitions", 0)),
                "frame_policy_symbolic_pop_transitions": int(
                    state.get("frame_policy_symbolic_pop_transitions", 0)),
                "frame_policy_max_POP_probability": float(
                    state.get("frame_policy_max_POP_probability", 0.0)),
                "frame_policy_learned_push_transitions": int(
                    state.get("frame_policy_learned_push_transitions", 0)),
                "frame_policy_symbolic_push_transitions": int(
                    state.get("frame_policy_symbolic_push_transitions", 0)),
                "frame_policy_max_PUSH_probability": float(
                    state.get("frame_policy_max_PUSH_probability", 0.0)),
                "spike_gate": float(spike_gate),
                "syntax_gain": float(self.SNN_SYNTAX_GAIN),
                "structural_fallback_gate": float(self.SNN_SYNTAX_STRUCTURAL_FALLBACK_GATE),
                "ud_verb_lexicon_hits": int(state.get("ud_verb_lexicon_hits", 0)),
                "ud_verb_lexicon_entries": int(state.get("ud_verb_lexicon_entries", 0)),
                "ud_transitive_lemma_entries": int(state.get("ud_transitive_lemma_entries", 0)),
                "ud_verb_lexicon_source_sha256": state.get("ud_verb_lexicon_source_sha256", ""),
                "ud_verb_lexicon_confidence": float(state.get("ud_verb_lexicon_confidence", 0.0)),
                "ud_transitivity_threshold": float(state.get("ud_transitivity_threshold", 0.0)),
                "ud_min_verb_occurrences": int(state.get("ud_min_verb_occurrences", 0)),
                "ud_frame_policy_source_sha256": state.get("ud_frame_policy_source_sha256", ""),
                "ud_frame_policy_train_examples": int(state.get("ud_frame_policy_train_examples", 0)),
                "ud_frame_policy_validation_macro_f1": float(
                    state.get("ud_frame_policy_validation_macro_f1", 0.0)),
                "ud_frame_policy_validation_accuracy": float(
                    state.get("ud_frame_policy_validation_accuracy", 0.0)),
                "max_candidate_logit_delta": 0.0,
                "punctuation_pop_gate": False,
            }
        prefix_words = self._decode_prefix_words(prefix_ids, decode_fn)
        previous_info = self._snn_word_info(prefix_words[-1]) if prefix_words else ("", "")
        prefix_last = previous_info[0]
        previous_kind = previous_info[0]
        # Relative-clause role is a local heuristic: who/which are treated as
        # subject openers, while "that" only gets that cue after an adjacent
        # noun/pronoun. This does not distinguish subject from object relatives;
        # that needs dependency-aware context and is not inferred here.
        previous_marker_is_subject = previous_kind == "marker" and previous_info[1] in {"who", "which"}
        if (previous_kind == "marker" and previous_info[1] == "that"
                and len(prefix_words) > 1):
            previous_marker_is_subject = self._snn_word_info(prefix_words[-2])[0] in {
                "noun", "pronoun"}
        previous_content = bool(previous_kind in {"noun", "pronoun", "verb"}
                                or previous_marker_is_subject)
        push_scores, pop_scores, semantic_scores = [], [], []
        learned_push_probabilities, learned_pop_probabilities = [], []
        policy_thresholds = self.SNN_UD_FRAME_POLICY["training"]["optimizer"].get(
            "runtime_event_thresholds", {})
        push_threshold = float(policy_thresholds.get("PUSH", 0.5))
        pop_threshold = float(policy_thresholds.get("POP", 0.5))
        learned_transition_biases = 0
        structural_fallback_candidate_count = 0
        effective_structural_gate = float(spike_gate)
        if active_context is None:
            active_context = computed_context
        active_context = torch.as_tensor(active_context).detach().to(
            dtype=base.dtype, device=base.device).reshape(-1)
        bridge_in = (self._bridge_input(stimulus_vec, active_context, stimulus_vec)
                     if prefix_last == "punct" or state["stack_depth"] > 0 else None)
        uncertainty = 0.0
        if base.numel() > 1:
            probs = torch.softmax(base.float(), dim=0).clamp_min(1e-12)
            entropy = float((-(probs * probs.log()).sum()).item())
            uncertainty = min(1.0, entropy / math.log(base.numel()))
        for index, token_id in enumerate(candidate_ids):
            piece = str(decode_fn(int(token_id))).strip()
            kind, lemma = self._snn_word_info(piece)
            push = bool(kind == "marker" and previous_content
                        and lemma in (self.SNN_SYMBOLIC_PUSH_MARKERS
                                      | self.SNN_SUBJECT_RELATIVES))
            pop = bool(kind == "verb" and state["closure_ready"])
            candidate_eos = piece.casefold() in {"<|endoftext|>", "<eos>", "eos"}
            action_features = self._snn_frame_policy_features(
                kind, previous_kind, state, candidate_eos=candidate_eos,
                previous_content=previous_content)
            action_probabilities = self._snn_frame_action_probabilities(action_features)
            # POP_PUSH had very low dev precision; keep its joint prediction out
            # of both marginals until it is independently validated.
            learned_push_probability = float(action_probabilities[1])
            learned_pop_probability = float(action_probabilities[2])
            # The trained head may add evidence beyond the symbolic transition
            # rule, but the deterministic frame legality cue remains a floor.
            push_context_legal = bool(kind == "marker" and previous_content)
            pop_context_legal = bool(
                state["closure_ready"] and (kind in {"verb", "noun", "pronoun"} or candidate_eos))
            learned_push_strength = (max(0.0, min(1.0, (learned_push_probability - push_threshold)
                                                   / max(1e-6, 1.0 - push_threshold)))
                                     if push_context_legal else 0.0)
            learned_pop_strength = (max(0.0, min(1.0, (learned_pop_probability - pop_threshold)
                                                  / max(1e-6, 1.0 - pop_threshold)))
                                    if pop_context_legal else 0.0)
            push_strength = max(float(push), learned_push_strength)
            pop_strength = max(float(pop), learned_pop_strength)
            learned_transition_biases += int(
                (push_strength > float(push)) or (pop_strength > float(pop)))
            try:
                token_vec = F.normalize(torch.as_tensor(get_vec64_fn(int(token_id))).detach().to(
                    dtype=active_context.dtype, device=active_context.device).reshape(-1), p=2, dim=0)
                semantic = float(torch.dot(active_context, token_vec).item())
            except (IndexError, KeyError, RuntimeError, TypeError, ValueError):
                semantic = 0.0
            # BA44's existing bridge matrix provides a learned connector drive
            # when the candidate is itself a trained connector trigger.
            connector_drive = 0.0
            if bridge_in is not None:
                for connector_idx, trigger_ids in self.connector_trigger_id_sets.items():
                    if int(token_id) in trigger_ids:
                        connector_drive = max(connector_drive, float(torch.dot(
                            bridge_in, self.w_ba44_bridge[:, connector_idx]).item()))
            is_structural_candidate = bool(push_strength > 0.0 or pop_strength > 0.0)
            structural_gate = (max(spike_gate, float(self.SNN_SYNTAX_STRUCTURAL_FALLBACK_GATE))
                               if is_structural_candidate else spike_gate)
            if is_structural_candidate:
                effective_structural_gate = max(effective_structural_gate, structural_gate)
                structural_fallback_candidate_count += int(
                    spike_gate < self.SNN_SYNTAX_STRUCTURAL_FALLBACK_GATE)
            confidence_gate = 0.35 + 0.65 * uncertainty
            learned_vote = spike_gate * (0.08 * semantic + 0.08 * connector_drive)
            structural_vote = structural_gate * (0.18 * push_strength + 0.28 * pop_strength)
            bias = spread * confidence_gate * (learned_vote + structural_vote)
            result[index] += bias
            push_scores.append(float(push))
            pop_scores.append(float(pop))
            learned_push_probabilities.append(learned_push_probability)
            learned_pop_probabilities.append(learned_pop_probability)
            semantic_scores.append(float(semantic))
        max_delta = float((result - base).abs().max().item())
        return result, {
            "enabled": True, "candidate_bias_applied": bool(max_delta > 0.0),
            "stack_depth": int(state["stack_depth"]),
            "active_marker": state["active_marker"], "predicate_seen": state["predicate_seen"],
            "subject_seen": state["subject_seen"], "object_seen": state["object_seen"],
            "valency_open": state["valency_open"],
            "parent_predicate_open": state["parent_predicate_open"],
            "parent_frame_open": state["parent_frame_open"],
            "closure_ready": state["closure_ready"], "candidate_count": len(candidate_ids),
            "frame_policy_learned_pop_transitions": int(
                state.get("frame_policy_learned_pop_transitions", 0)),
            "frame_policy_symbolic_pop_transitions": int(
                state.get("frame_policy_symbolic_pop_transitions", 0)),
            "frame_policy_max_POP_probability": float(
                state.get("frame_policy_max_POP_probability", 0.0)),
            "frame_policy_learned_push_transitions": int(
                state.get("frame_policy_learned_push_transitions", 0)),
            "frame_policy_symbolic_push_transitions": int(
                state.get("frame_policy_symbolic_push_transitions", 0)),
            "frame_policy_max_PUSH_probability": float(
                state.get("frame_policy_max_PUSH_probability", 0.0)),
            "push_candidate_count": int(sum(push_scores)), "pop_candidate_count": int(sum(pop_scores)),
            "spike_gate": float(spike_gate), "syntax_gain": float(self.SNN_SYNTAX_GAIN),
            "structural_fallback_gate": float(self.SNN_SYNTAX_STRUCTURAL_FALLBACK_GATE),
            "structural_fallback_active": structural_fallback_candidate_count > 0,
            "structural_fallback_candidate_count": structural_fallback_candidate_count,
            "effective_structural_gate": float(effective_structural_gate),
            "ud_verb_lexicon_hits": int(state.get("ud_verb_lexicon_hits", 0)),
            "ud_verb_lexicon_entries": int(state.get("ud_verb_lexicon_entries", 0)),
            "ud_transitive_lemma_entries": int(state.get("ud_transitive_lemma_entries", 0)),
            "ud_verb_lexicon_source_sha256": state.get("ud_verb_lexicon_source_sha256", ""),
            "ud_verb_lexicon_confidence": float(state.get("ud_verb_lexicon_confidence", 0.0)),
            "ud_transitivity_threshold": float(state.get("ud_transitivity_threshold", 0.0)),
            "ud_min_verb_occurrences": int(state.get("ud_min_verb_occurrences", 0)),
            "ud_frame_policy_source_sha256": state.get("ud_frame_policy_source_sha256", ""),
            "ud_frame_policy_train_examples": int(state.get("ud_frame_policy_train_examples", 0)),
            "ud_frame_policy_validation_macro_f1": float(
                state.get("ud_frame_policy_validation_macro_f1", 0.0)),
            "ud_frame_policy_validation_accuracy": float(
                state.get("ud_frame_policy_validation_accuracy", 0.0)),
            "ud_frame_policy_push_threshold": push_threshold,
            "ud_frame_policy_pop_threshold": pop_threshold,
            "learned_transition_bias_candidate_count": learned_transition_biases,
            "mean_learned_PUSH_probability": (
                sum(learned_push_probabilities) / len(learned_push_probabilities)
                if learned_push_probabilities else 0.0),
            "max_learned_PUSH_probability": max(learned_push_probabilities, default=0.0),
            "mean_learned_POP_probability": (
                sum(learned_pop_probabilities) / len(learned_pop_probabilities)
                if learned_pop_probabilities else 0.0),
            "max_learned_POP_probability": max(learned_pop_probabilities, default=0.0),
            "mean_candidate_frame_similarity": (sum(semantic_scores) / len(semantic_scores)
                                                 if semantic_scores else 0.0),
            "max_candidate_logit_delta": max_delta,
            "punctuation_pop_gate": False,
        }

    def _stimulus_context_vec(self, stimulus_ids, get_vec64_fn) -> torch.Tensor:
        """Третья треть входа моста на фазе выбора: средний вектор стимула (та же
        конструкция, что и в learn_bridge_transition). Токен без вектора не голосует;
        пустой стимул даёт нулевой вектор, и мост тогда решают только полюса."""
        w = self.w_ba44_bridge
        acc = torch.zeros(self.d_vec, dtype=w.dtype, device=w.device)
        n_used = 0
        if get_vec64_fn is not None and stimulus_ids:
            for tid in stimulus_ids:
                try:
                    v = torch.as_tensor(get_vec64_fn(int(tid))).detach().to(dtype=w.dtype, device=w.device).reshape(-1)
                except (IndexError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                    logging.getLogger(__name__).warning(
                        "Skipped BA44 stimulus token %s because its vector lookup failed (%s: %s).",
                        tid, type(exc).__name__, exc,
                    )
                    continue
                if int(v.numel()) != self.d_vec:
                    logging.getLogger(__name__).warning(
                        "Skipped BA44 stimulus token %s with vector size %d; expected %d.",
                        tid, int(v.numel()), self.d_vec,
                    )
                    continue
                acc = acc + v
                n_used += 1
        if n_used == 0:
            return acc
        return F.normalize(acc / float(n_used), p=2, dim=0)

    def learn_bridge_transition(
        self,
        pole1_vec,
        pole2_vec,
        stim_vec64,
        connector_idx: int,
        lr: Optional[float] = None,
    ) -> dict:
        r"""Низкоуровневое обновление столбца BA44 на внешне размеченной паре перехода
        $\vec{Q}_1 \to \vec{Q}_2$. `connector_idx` должен поступать из независимой
        разметки. В production метку даёт learn_observed_transitions по коннектору в обучающем тексте.

        Обновление выполняется локальным хеббовским правилом без backprop: столбец
        подтягивается к направлению перехода и нормируется заново, поэтому
        $\cos(\vec{x}, W[:, k]) \to 1$ за несколько предъявлений:

        $$W[:,k] \leftarrow \mathrm{normalize}\big((1-\lambda)\,W[:,k] + \lambda\,\vec{x}\big)$$

        Возвращает телеметрию шага (числа измерения, а не константы)."""
        idx = int(connector_idx)
        if idx < 0:
            idx += self.n_connectors
        if not (0 <= idx < self.n_connectors):
            raise IndexError(f"connector_idx {connector_idx} вне диапазона [0, {self.n_connectors})")
        rate = float(self.BRIDGE_LR if lr is None else lr)
        if not (0.0 < rate <= 1.0):
            raise ValueError(f"lr должен быть в (0, 1], получено {rate}")

        bridge_in = self._bridge_input(pole1_vec, pole2_vec, stim_vec64)
        with torch.no_grad():
            updated = (1.0 - rate) * self.w_ba44_bridge[:, idx] + rate * bridge_in
            norm = float(updated.norm().item())
            if norm > 0.0:
                updated = updated / norm
            self.w_ba44_bridge[:, idx] = updated
            cos_after = float(torch.dot(bridge_in, self.w_ba44_bridge[:, idx]).item())
            self.bridge_last_cos[idx] = cos_after
            self.bridge_learn_events[idx] = int(self.bridge_learn_events.get(idx, 0)) + 1

        return {
            "connector_idx": idx,
            "lr": rate,
            "cos_after": cos_after,
            "learn_events": int(self.bridge_learn_events[idx]),
            "production_connection": "observed_training_text",
            "supervision_source": "externally_supplied_connector_label",
        }

    def learn_observed_transitions(
        self,
        stimulus_vec64,
        token_ids,
        get_vec64_fn,
        *,
        lr: Optional[float] = None,
        context_tokens: int = 8,
        max_updates: Optional[int] = None,
    ) -> dict:
        """Learn connector columns from connector occurrences in gold train text.

        Connector identity comes from the observed token sequence. Each update
        pools a bounded left/right context around that occurrence and uses the
        paired stimulus vector as the third transition input. No generated text,
        held-out labels, or guessed connector is used as supervision.
        """
        ids = [int(token_id) for token_id in token_ids]
        width = max(1, int(context_tokens))
        limit = len(ids) if max_updates is None else max(0, int(max_updates))
        rate = float(self.BRIDGE_LR if lr is None else lr)
        if not ids or limit == 0 or rate <= 0.0:
            return {"updates": 0, "examples": [], "production_connection": "observed_training_text"}

        def pooled(ids_slice):
            vectors = []
            for token_id in ids_slice:
                try:
                    value = torch.as_tensor(get_vec64_fn(token_id)).detach().float().reshape(-1)
                except (IndexError, KeyError, RuntimeError, TypeError, ValueError):
                    continue
                if value.numel() == self.d_vec and bool(torch.isfinite(value).all()):
                    vectors.append(value)
            if not vectors:
                return None
            return F.normalize(torch.stack(vectors).mean(dim=0), p=2, dim=0)

        examples = []
        for connector_idx, (_, _) in enumerate(self.BRIDGE_CONNECTORS):
            trigger_ids = self.connector_trigger_id_sets.get(connector_idx, set())
            if not trigger_ids:
                continue
            for position, token_id in enumerate(ids):
                if token_id not in trigger_ids:
                    continue
                left = pooled(ids[max(0, position - width):position])
                right = pooled(ids[position + 1:position + 1 + width])
                if left is None or right is None:
                    continue
                result = self.learn_bridge_transition(
                    left, right, stimulus_vec64, connector_idx, lr=rate)
                result.update({"token_position": position,
                               "supervision_source": "gold_train_connector_surface",
                               "left_context_tokens": min(width, position),
                               "right_context_tokens": min(width, len(ids) - position - 1)})
                examples.append(result)
                if len(examples) >= limit:
                    return {"updates": len(examples), "examples": examples,
                            "production_connection": "observed_training_text"}
        return {"updates": len(examples), "examples": examples,
                "production_connection": "observed_training_text"}

    def bridge_learning_telemetry(self) -> dict:
        """Report corpus-supervised updates; unobserved connectors stay explicit."""
        update_count = sum(int(value) for value in self.bridge_learn_events.values())
        return {
            "production_connection": ("train_wave_with_neuromodulator_reward"
                                       if update_count else "connected_no_updates_yet"),
            "training_events": update_count,
            "supervision_source": "gold_train_connector_surface",
            "connectors": [
                {
                    "connector_idx": idx,
                    "connector_name": name,
                    "learn_events": int(self.bridge_learn_events.get(idx, 0)),
                    "last_cos": self.bridge_last_cos.get(idx),
                }
                for idx, (name, _) in enumerate(self.BRIDGE_CONNECTORS)
            ],
        }

    def score_bridges(
        self,
        pole1_vec,
        pole2_vec,
        stimulus_ids,
        get_vec64_fn,
    ) -> List[dict]:
        r"""Честная таблица драйвов моста BA44: по строке на союз, все величины измеримы.

        * `matrix_drive` — вклад ОБУЧЕННОЙ матрицы, приведённый к $[0,1]$ монотонным
          отображением $0.5(\cos+1)$; `matrix_cos` — сырой косинус (знак не теряется);
        * `trigger_active` — лексический триггер союза в стимуле (поправка +`TRIGGER_BONUS`);
        * `tonic_bias` — остаточный приор `", and"`;
        * `total_drive` — то, что решает выбор: `matrix_drive + TRIGGER_BONUS*trigger_active + tonic_bias`,
          где матрица — главный член, а не тонет под константами."""
        bridge_in = self._bridge_input(
            pole1_vec,
            pole2_vec,
            self._stimulus_context_vec(stimulus_ids, get_vec64_fn),
        )
        stim_id_set = set(int(t) for t in (stimulus_ids or []))
        rows: List[dict] = []
        with torch.no_grad():
            for idx in range(self.n_connectors):
                cos = float(torch.dot(bridge_in, self.w_ba44_bridge[:, idx]).item())
                matrix_drive = float(min(1.0, max(0.0, 0.5 * (cos + 1.0))))
                trig_set = self.connector_trigger_id_sets.get(idx, set())
                # Триггер-словом задаются только подчинительные союзы (индексы 0..3);
                # сочинительный ", and" (индекс 4) триггера не имеет — у него tonic_bias.
                trigger_active = 1.0 if (idx < self.CONNECTOR_AND_IDX and bool(trig_set & stim_id_set)) else 0.0
                tonic_bias = float(self.TONIC_BIAS) if idx == self.CONNECTOR_AND_IDX else 0.0
                rows.append({
                    "connector_idx": idx,
                    "connector_name": self.BRIDGE_CONNECTORS[idx][0],
                    "matrix_cos": cos,
                    "matrix_drive": matrix_drive,
                    "trigger_active": trigger_active,
                    "tonic_bias": tonic_bias,
                    "total_drive": float(matrix_drive + self.TRIGGER_BONUS * trigger_active + tonic_bias),
                })
        return rows

    def select_bridge_tokens_between_attractors(
        self,
        pole1_vec: torch.Tensor,
        pole2_vec: torch.Tensor,
        stimulus_ids: List[int],
        get_vec64_fn,
    ) -> Tuple[str, List[int], float]:
        r"""Вычисляет через синаптическую матрицу $W_{\text{BA44\_bridge}}$ оптимальный союзный мост
        между первым аттрактором $\vec{Q}_1$ и вторым аттрактором $\vec{Q}_2$.

        Выбор идёт по `score_bridges`: решает матричный вклад (`matrix_drive`), а триггер
        и `tonic_bias` — только поправки. Сигнатура и возврат (phrase, token_ids, score) прежние;
        `score` теперь равен `total_drive` выбранного моста (шкала $[0, 1.13]$, не «сырая проводка»)."""
        rows = self.score_bridges(pole1_vec, pole2_vec, stimulus_ids, get_vec64_fn)
        best = rows[0]
        for row in rows[1:]:
            if float(row["total_drive"]) > float(best["total_drive"]):
                best = row
        best_idx = int(best["connector_idx"])
        conn_name, conn_phrase = self.BRIDGE_CONNECTORS[best_idx]
        return conn_phrase, list(self.connector_token_seqs[best_idx]), round(float(best["total_drive"]), 4)

    def bridge_two_attractor_clauses_in_ba44(
        self,
        clause1_ids: List[int],
        clause2_ids: List[int],
        bridge_token_ids: List[int],
        decode_fn,
        bridge_phrase: str = "",
        stimulus_ids: Optional[List[int]] = None,
    ) -> List[int]:
        """Сшивает два аттракторных следа `clause1_ids` и `clause2_ids` через синтаксический мост `Col0_SYNTAX_BA44`:
          1) Тормозит терминальную точку `.` / `!` в конце `clause1_ids` (Period Inhibition Gate);
          2) Вставляет синаптический мост союза `bridge_token_ids` (`", while"`, `", and"`, `", before"`);
          3) Подавляет стартовые междометия (`"Yes, "`, `"Ah, "`, `"That sounds great! "`) в начале `clause2_ids`,
             устраняет грамматический шов подчинительного союза с инфинитивом (`"before To fix"` -> `"before you fix"`)
             и переводит первое слово второй клаузы в строчный регистр!"""
        if not clause1_ids:
            return clause2_ids
        if not clause2_ids:
            return clause1_ids

        # 1. В первой клаузе подавляем вводное междометие с восклицательным знаком ("That sounds great! "), если за ней идёт вторая клауза,
        #    и тормозим финальную точку "." на конце первой клаузы!
        c1 = list(clause1_ids)
        for i in range(min(6, len(c1))):
            if decode_fn(c1[i]).strip().endswith("!"):
                c1 = c1[i + 1 :]
                break
        while c1 and decode_fn(c1[-1]).strip() in (".", "!", ";", ","):
            c1.pop()

        # 2. Во второй клаузе подавляем стартовые диалоговые междометия ("Yes, ", "Ah, ", "That sounds great! ")
        c2 = list(clause2_ids)
        for i in range(min(6, len(c2))):
            if decode_fn(c2[i]).strip().endswith("!"):
                c2 = c2[i + 1 :]
                break
        if len(c2) >= 2:
            w0 = decode_fn(c2[0]).strip(" .,!?;:").lower()
            w1 = decode_fn(c2[1]).strip()
            if w0 in self.interjection_prefix_tokens and w1 == ",":
                c2 = c2[2:]

        # 3. Устранение грамматического шва подчинительного союза с инфинитивом цели ("before To fix..." -> "before you fix..."):
        if c2:
            first_w = decode_fn(c2[0]).strip()
            is_subordinating = any(sub in bridge_phrase for sub in ("before", "after", "while", "because"))
            if first_w.lower() == "to" and is_subordinating:
                c2[0] = self.you_subject_token_id
            elif first_w.lower() != "i" and c2[0] in self.lowercase_token_map:
                c2[0] = self.lowercase_token_map[c2[0]]

        return c1 + bridge_token_ids + c2
