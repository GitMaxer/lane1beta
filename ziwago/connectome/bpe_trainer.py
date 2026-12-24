"""Быстрый двуязычный (EN+RU) byte-level BPE-тренер без внешних LLM-зависимостей.

Сохраняет словарь в стандартном обратимом GPT-2 формате (`vocab.json` + `merges.txt`),
чтобы существующий `ziwago.app.tokenizer` и `GPT2Codec` работали без изменений формата.
Все 256 байт UTF-8 всегда входят в базовый словарь → ноль `<unk>` и ноль потерь при
обратимом декодировании кириллицы и латиницы.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import time
from typing import Dict, Iterator, List, Tuple

import pyarrow.parquet as pq

from ziwago.app import tokenizer as bpe_mod

EOS_TOKEN = "<|endoftext|>"


def _is_boilerplate(text: str) -> bool:
    low = text.casefold()
    markers = (
        "я являюсь языковой моделью",
        "как языковая модель",
        "как искусственный интеллект",
        "as an ai language model",
        "as a large language model",
    )
    return any(m in low for m in markers)


def iter_oasst2_threads(parquet_path: str | Path, *, langs: Tuple[str, ...] = ("ru", "en"),
                        filter_boilerplate: bool = True) -> Iterator[Tuple[str, str]]:
    """Собирает пары `(lang, text)` из дерева сообщений OASST2 (сохраняя порядок реплик).

    Разделение train/val гарантируется использованием отдельных parquet-файлов.
    """
    tbl = pq.read_table(parquet_path, columns=["message_id", "parent_id", "message_tree_id", "role", "text", "lang"])
    rows = tbl.to_pydict()
    n = len(rows["message_id"])
    by_id: Dict[str, int] = {}
    children: Dict[str, List[int]] = defaultdict(list)
    roots: List[int] = []
    lang_set = set(langs)

    for i in range(n):
        mid = rows["message_id"][i]
        by_id[mid] = i
        if rows["lang"][i] not in lang_set:
            continue
        pid = rows["parent_id"][i]
        if pid is None:
            roots.append(i)
        else:
            children[pid].append(i)

    for r in roots:
        lang = rows["lang"][r]
        text = str(rows["text"][r] or "").strip()
        if not text:
            continue
        kids = children.get(rows["message_id"][r], [])
        if not kids:
            continue
        # Берём первый содержательный ответ ассистента (и при наличии второй ход)
        for k in kids:
            ans = str(rows["text"][k] or "").strip()
            if not ans:
                continue
            if filter_boilerplate and _is_boilerplate(ans):
                continue
            role_u = "Пользователь" if lang == "ru" else "User"
            role_a = "Ассистент" if lang == "ru" else "Assistant"
            turn = f"{role_u}: {text}\n{role_a}: {ans}"
            sub_kids = children.get(rows["message_id"][k], [])
            for sk in sub_kids[:1]:
                q2 = str(rows["text"][sk] or "").strip()
                a2_list = children.get(rows["message_id"][sk], [])
                if q2 and a2_list:
                    a2 = str(rows["text"][a2_list[0]] or "").strip()
                    if a2 and not (filter_boilerplate and _is_boilerplate(a2)):
                        turn += f"\n{role_u}: {q2}\n{role_a}: {a2}"
            yield lang, turn
            break


def iter_tinystories_docs(path: str | Path, max_chars: int = 8_000_000) -> Iterator[str]:
    sep = "<|endoftext|>"
    buf: List[str] = []
    used = 0
    with Path(path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if sep in line:
                parts = line.split(sep)
                buf.append(parts[0])
                doc = "".join(buf).strip()
                if doc:
                    yield doc
                    used += len(doc)
                    if used >= max_chars:
                        return
                for mid in parts[1:-1]:
                    doc = mid.strip()
                    if doc:
                        yield doc
                        used += len(doc)
                        if used >= max_chars:
                            return
                buf = [parts[-1]]
            else:
                buf.append(line)


def train_bpe_tokenizer(
    out_dir: str | Path,
    *,
    vocab_size: int = 16384,
    root: str | Path = ".",
    en_story_chars: int = 8_000_000,
    en_oasst_chars: int = 4_000_000,
    ru_repeat: int = 2,
    min_piece_freq: int = 2,
) -> Dict[str, object]:
    """Обучает двуязычный EN+RU byte-level BPE (с приоритетом кириллицы + латиницы)."""
    t0 = time.perf_counter()
    if vocab_size < 512:
        raise ValueError("vocab_size must be >= 512")
    root_p = Path(root)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    piece_counts: Counter[str] = Counter()

    def feed_text(text: str, weight: int = 1) -> None:
        for piece in bpe_mod._GPT2_PAT.findall(text):
            piece_counts[piece] += weight

    # 1. TinyStories EN (основа связной грамматики)
    ts_path = root_p / "data/hf/tinystories/TinyStoriesV2-GPT4-train.txt"
    ts_chars = 0
    for doc in iter_tinystories_docs(ts_path, max_chars=en_story_chars):
        feed_text(doc, weight=1)
        ts_chars += len(doc)

    # 2. OASST2 EN + RU (все русские диалоги усилены весом ru_repeat для равной доли субслов!)
    oa_path = root_p / "data/hf/oasst2/data/train-00000-of-00001-88ba0162028a73fc.parquet"
    oa_en_chars = 0
    oa_ru_chars = 0
    for lang, turn in iter_oasst2_threads(oa_path, langs=("ru", "en"), filter_boilerplate=True):
        if lang == "ru":
            feed_text(turn, weight=ru_repeat)
            oa_ru_chars += len(turn)
        elif oa_en_chars < en_oasst_chars:
            feed_text(turn, weight=1)
            oa_en_chars += len(turn)

    # Преобразуем слова в последовательности GPT-2 byte-unicode символов
    be = bpe_mod._GPT2_BYTE_ENCODER
    words: List[List[int]] = []
    freqs: List[int] = []
    id_to_str: List[str] = [be[b] for b in range(256)]
    str_to_id: Dict[str, int] = {s: i for i, s in enumerate(id_to_str)}

    for piece, freq in piece_counts.items():
        if freq < min_piece_freq and len(piece) > 1:
            continue
        raw_bytes = piece.encode("utf-8")
        if len(raw_bytes) < 2:
            continue
        words.append(list(raw_bytes))
        freqs.append(freq)

    # Инициализируем статистику пар + обратный индекс + кучу (max-heap через отрицательные частоты)
    pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    pair_words: Dict[Tuple[int, int], set[int]] = defaultdict(set)
    for wi, (w, f) in enumerate(zip(words, freqs)):
        for i in range(len(w) - 1):
            p = (w[i], w[i + 1])
            pair_counts[p] += f
            pair_words[p].add(wi)

    heap: List[Tuple[int, Tuple[int, int]]] = [(-c, p) for p, c in pair_counts.items() if c >= min_piece_freq]
    heapq.heapify(heap)

    target_merges = vocab_size - 256 - 1  # reserve 1 slot for <|endoftext|>
    merges_out: List[Tuple[str, str]] = []

    for _ in range(target_merges):
        best_pair = None
        best_count = 0
        while heap:
            neg_c, p = heapq.heappop(heap)
            cur = pair_counts.get(p, 0)
            if cur == -neg_c and cur >= min_piece_freq:
                best_pair = p
                best_count = cur
                break
        if best_pair is None or best_count < min_piece_freq:
            break

        a, b = best_pair
        new_id = len(id_to_str)
        sa, sb = id_to_str[a], id_to_str[b]
        id_to_str.append(sa + sb)
        str_to_id[sa + sb] = new_id
        merges_out.append((sa, sb))

        affected = pair_words.pop(best_pair, set())
        pair_counts.pop(best_pair, None)
        changed_pairs: set[Tuple[int, int]] = set()

        for wi in affected:
            w = words[wi]
            f = freqs[wi]
            if len(w) < 2:
                continue
            # Убираем старый вклад этого слова только для пар вокруг слияния
            new_w: List[int] = []
            i = 0
            merged_any = False
            while i < len(w):
                if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                    merged_any = True
                    new_w.append(new_id)
                    i += 2
                else:
                    new_w.append(w[i])
                    i += 1
            if not merged_any:
                continue
            # Вычитаем все старые пары слова
            for j in range(len(w) - 1):
                op = (w[j], w[j + 1])
                if op == best_pair:
                    continue
                nv = pair_counts.get(op, 0) - f
                if nv <= 0:
                    pair_counts.pop(op, None)
                else:
                    pair_counts[op] = nv
                changed_pairs.add(op)
            # Прибавляем все новые пары слова
            for j in range(len(new_w) - 1):
                npair = (new_w[j], new_w[j + 1])
                pair_counts[npair] = pair_counts.get(npair, 0) + f
                pair_words[npair].add(wi)
                changed_pairs.add(npair)
            words[wi] = new_w

        for cp in changed_pairs:
            cnt = pair_counts.get(cp, 0)
            if cnt >= min_piece_freq:
                heapq.heappush(heap, (-cnt, cp))

    # Добавляем специальный EOS последним токеном
    eos_id = len(id_to_str)
    id_to_str.append(EOS_TOKEN)
    str_to_id[EOS_TOKEN] = eos_id

    vocab_path = out_p / "vocab.json"
    merges_path = out_p / "merges.txt"
    vocab_path.write_text(json.dumps(str_to_id, ensure_ascii=False), encoding="utf-8")
    merges_text = "#version: 0.2\n" + "\n".join(f"{a} {b}" for a, b in merges_out) + "\n"
    merges_path.write_text(merges_text, encoding="utf-8")

    # Проверяем реальную компрессию EN и RU
    bpe_mod._init_bpe_worker(str(vocab_path), str(merges_path))
    vocab, merges, cache = bpe_mod._worker_bpe_state()
    def enc_len(s: str) -> int:
        return sum(len(bpe_mod._bpe_encode_piece(p, vocab, merges, cache)) for p in bpe_mod._GPT2_PAT.findall(s))

    en_sample = "Hello, my friend! How are you doing today?"
    ru_sample = "Привет, мой друг! Как у тебя сегодня дела?"

    h = hashlib.sha256()
    h.update(vocab_path.read_bytes())
    h.update(merges_path.read_bytes())

    meta = {
        "format": "ziwago-bpe-enru-1",
        "vocab_size": len(id_to_str),
        "eos_token_id": eos_id,
        "merges": len(merges_out),
        "tokenizer_sha256": h.hexdigest(),
        "source_chars": {"tinystories_en": ts_chars, "oasst2_en": oa_en_chars, "oasst2_ru": oa_ru_chars, "ru_repeat": ru_repeat},
        "compression_check": {"en_sample_tokens": enc_len(en_sample), "ru_sample_tokens": enc_len(ru_sample)},
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_p / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
