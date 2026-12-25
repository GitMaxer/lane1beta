"""Бинарный конвейер корпусов EN+RU (GPT-2 BPE -> memmap uint16 + manifest.json).

Использует существующий токенизатор `ziwago.app.tokenizer` без сторонних зависимостей.
Поддерживает:
  - `tinystories` (EN): `TinyStoriesV2-GPT4-{train,valid}.txt` (разделитель `<|endoftext|>`)
  - `dolly` (EN): `databricks-dolly-15k.jsonl` (групповое разбиение)
  - `oasst2_en_ru` (EN+RU): `paired_v19/{train,validation}_en_ru.jsonl`
  - `en_ru_mix`: перемешанные документы TinyStories (EN) + OASST2 (EN+RU)
  - `enru_large`: крупный сбалансированный EN+RU корпус (Saiga scored RU/EN +
    TinyStories EN + TinyStories-Multilingual RU + современная проза russian_literature + OASST2)
  - `enru_chat`: диалогово-разговорный срез EN+RU без прозы XIX века
  - `enru_clean_v2`: чистый крупный корпус EN+RU (дедуплицированные Saiga/ZeroAgency
    без кода + Wikipedia RU + lksy ru_instruct_gpt4 + TinyStories EN/RU + OASST2)
  - `enru_chat_v2`: диалогово-справочный срез без кода, Markdown-спама и прозы XIX века
  - `enru_clean_v3`: чистый EN+RU корпус без консулов/биографий/геозаглушек в `ru_wiki`,
    плюс `Expotion/russian-facts-qa` (73k Q&A), `eridai/russian_dpo_qa`, `SberQuAD`,
    `lksy/ru_instruct_gpt4`, дедуплицированные `Saiga/ZeroAgency`, `TinyStories EN/RU` и `OASST2`
  - `enru_chat_v3`: концентрированный диалогово-фактовый срез v3 (без Markdown-спама)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ziwago.app import tokenizer as bpe_mod

EOS_TOKEN_ID = 50256
VOCAB_SIZE = 50257


class GPT2Codec:
    """Лёгкая обёртка над `ziwago.app.tokenizer` с обратимым декодированием UTF-8.

    Работает как с классическим `data/gpt2/` (`50 257`), так и с собственным
    двуязычным EN+RU BPE-словарём (`runs/tokenizers/enru_16k/`).
    """

    def __init__(
        self,
        vocab_path: str | Path = "data/gpt2/vocab.json",
        merges_path: str | Path = "data/gpt2/merges.txt",
        *,
        tokenizer_dir: Optional[str | Path] = None,
    ):
        if tokenizer_dir is not None:
            tdir = Path(tokenizer_dir)
            vocab_path = tdir / "vocab.json"
            merges_path = tdir / "merges.txt"
        self.vocab_path = Path(vocab_path)
        self.merges_path = Path(merges_path)
        if not self.vocab_path.exists() or not self.merges_path.exists():
            raise FileNotFoundError(f"Missing BPE files at {self.vocab_path} / {self.merges_path}")
        bpe_mod._init_bpe_worker(str(self.vocab_path), str(self.merges_path))
        self.vocab, self.merges, self.cache = bpe_mod._worker_bpe_state()
        self.vocab_size = len(self.vocab)
        self.eos_token_id = int(self.vocab.get("<|endoftext|>", self.vocab_size - 1))
        self.id_to_token: List[str] = [""] * self.vocab_size
        for tok, idx in self.vocab.items():
            if 0 <= idx < len(self.id_to_token):
                self.id_to_token[idx] = tok
        h = hashlib.sha256()
        h.update(self.vocab_path.read_bytes())
        h.update(self.merges_path.read_bytes())
        self.sha256 = h.hexdigest()

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for piece in bpe_mod._GPT2_PAT.findall(text):
            ids.extend(bpe_mod._bpe_encode_piece(piece, self.vocab, self.merges, self.cache))
        return ids

    def decode(self, ids: List[int]) -> str:
        byte_buf = bytearray()
        for tid in ids:
            if tid == self.eos_token_id or not (0 <= tid < len(self.id_to_token)):
                continue
            tok_str = self.id_to_token[tid]
            for ch in tok_str:
                b = bpe_mod._GPT2_BYTE_DECODER.get(ch)
                if b is not None:
                    byte_buf.append(b)
        return byte_buf.decode("utf-8", errors="replace")


def _iter_tinystories(path: Path, max_docs: Optional[int] = None) -> Iterator[str]:
    buf: List[str] = []
    count = 0
    sep = "<|endoftext|>"
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if sep in line:
                parts = line.split(sep)
                buf.append(parts[0])
                doc = "".join(buf).strip()
                if doc:
                    yield doc
                    count += 1
                    if max_docs is not None and count >= max_docs:
                        return
                for mid in parts[1:-1]:
                    doc = mid.strip()
                    if doc:
                        yield doc
                        count += 1
                        if max_docs is not None and count >= max_docs:
                            return
                buf = [parts[-1]]
            else:
                buf.append(line)
    tail = "".join(buf).strip()
    if tail and (max_docs is None or count < max_docs):
        yield tail


def _is_llm_boilerplate(text: str) -> bool:
    low = text.casefold()
    markers = (
        "я являюсь языковой моделью",
        "как языковая модель",
        "как искусственный интеллект",
        "я — claude",
        "я - claude",
        "я — chatgpt",
        "я - chatgpt",
        "разработанная anthropic",
        "разработанная openai",
        "as an ai language model",
        "as a large language model",
        "developed by anthropic",
        "developed by openai",
    )
    return any(m in low for m in markers)


def _hash_is_val(key: str, mod: int = 20) -> bool:
    digest = int(hashlib.sha256(key.casefold().encode("utf-8", errors="replace")).hexdigest()[:8], 16)
    return (digest % mod) == 0


def _has_code_or_markup(text: str, *, filter_md: bool = False) -> bool:
    if "```" in text or "def " in text or "import " in text or "SELECT " in text or "<html>" in text.casefold():
        return True
    if "class " in text and "{" in text:
        return True
    if filter_md and ("**" in text or "###" in text):
        return True
    return False


def _iter_saiga_scored(
    parquet_path: Path,
    split: str,
    *,
    langs: Tuple[str, ...] = ("Russian",),
    min_opus_score: int = 8,
    max_chars: int = 4000,
    filter_boilerplate: bool = True,
    filter_code: bool = False,
    filter_md: bool = False,
    seen_hashes: Optional[set] = None,
) -> Iterator[str]:
    """Читает `IlyaGusev/saiga_scored`, отбрасывая system-промпты, LLM-штампы и (опционально) код."""
    import pyarrow.parquet as pq

    if not parquet_path.exists():
        return
    pf = pq.ParquetFile(parquet_path)
    lang_set = set(langs)
    cols = ["messages", "language", "opus_score", "is_bad_by_regex"]
    for batch in pf.iter_batches(batch_size=512, columns=cols):
        lang_col = batch.column(1)
        score_col = batch.column(2)
        bad_col = batch.column(3)
        msg_col = batch.column(0)
        for idx in range(batch.num_rows):
            bad = bad_col[idx].as_py()
            score = score_col[idx].as_py()
            lang = lang_col[idx].as_py()
            if bad or score is None or int(score) < min_opus_score or lang not in lang_set:
                continue
            msgs = msg_col[idx].as_py()
            if not msgs:
                continue
            is_ru = (lang == "Russian")
            role_u = "Пользователь" if is_ru else "User"
            role_a = "Ассистент" if is_ru else "Assistant"
            turns: List[str] = []
            first_user = ""
            tot_chars = 0
            rejected = False
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "")).strip().lower()
                content = str(m.get("content", "")).strip()
                if not content or role == "system":
                    continue
                if filter_code and _has_code_or_markup(content, filter_md=filter_md):
                    rejected = True
                    break
                if role in ("assistant", "bot"):
                    if filter_boilerplate and _is_llm_boilerplate(content):
                        rejected = True
                        break
                    turns.append(f"{role_a}: {content}")
                else:
                    if not first_user:
                        first_user = content
                    turns.append(f"{role_u}: {content}")
                tot_chars += len(content)
                if tot_chars > max_chars:
                    rejected = True
                    break
            if rejected or len(turns) < 2 or not first_user:
                continue
            hkey = hashlib.sha256(first_user.casefold().encode("utf-8", errors="replace")).hexdigest()[:16]
            if seen_hashes is not None:
                if hkey in seen_hashes:
                    continue
                seen_hashes.add(hkey)
            is_val = (int(hkey[:8], 16) % 20) == 0
            if (split == "val") != is_val:
                continue
            yield "\n".join(turns)


def _iter_zeroagency_ru(
    parquet_path: Path,
    split: str,
    *,
    max_chars: int = 3000,
    filter_code: bool = True,
    filter_md: bool = False,
    seen_hashes: Optional[set] = None,
) -> Iterator[str]:
    """Читает `ZeroAgency/ru-instruct-conversation-v1` с дедупликацией против `saiga_scored`."""
    import pyarrow.parquet as pq

    if not parquet_path.exists():
        return
    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=512, columns=["conversation"]):
        conv_col = batch.column(0)
        for idx in range(batch.num_rows):
            msgs = conv_col[idx].as_py()
            if not msgs:
                continue
            turns: List[str] = []
            first_user = ""
            tot_chars = 0
            rejected = False
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role", "")).strip().lower()
                content = str(m.get("content", "")).strip()
                if not content or role == "system":
                    continue
                if filter_code and _has_code_or_markup(content, filter_md=filter_md):
                    rejected = True
                    break
                if role in ("assistant", "bot"):
                    if _is_llm_boilerplate(content):
                        rejected = True
                        break
                    turns.append(f"Ассистент: {content}")
                else:
                    if not first_user:
                        first_user = content
                    turns.append(f"Пользователь: {content}")
                tot_chars += len(content)
                if tot_chars > max_chars:
                    rejected = True
                    break
            if rejected or len(turns) < 2 or not first_user:
                continue
            hkey = hashlib.sha256(first_user.casefold().encode("utf-8", errors="replace")).hexdigest()[:16]
            if seen_hashes is not None:
                if hkey in seen_hashes:
                    continue
                seen_hashes.add(hkey)
            # Только чистые русские диалоги (кириллица преобладает)
            joined = "\n".join(turns)
            cyr = sum(1 for c in first_user if "Ѐ" <= c <= "ӿ")
            if cyr < max(4, int(0.35 * len(first_user))):
                continue
            is_val = (int(hkey[:8], 16) % 20) == 0
            if (split == "val") != is_val:
                continue
            yield joined


def _iter_lksy_ru_gpt4(
    jsonl_path: Path,
    split: str,
    *,
    max_chars: int = 2600,
    filter_code: bool = True,
) -> Iterator[str]:
    if not jsonl_path.exists():
        return
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            inst = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            out = str(row.get("output", "")).strip()
            if not inst or not out:
                continue
            prompt = f"{inst}\n{inp}" if inp else inst
            if len(prompt) + len(out) > max_chars:
                continue
            if _is_llm_boilerplate(out) or (filter_code and _has_code_or_markup(prompt + "\n" + out)):
                continue
            is_val = _hash_is_val(inst, mod=20)
            if (split == "val") != is_val:
                continue
            yield f"Пользователь: {prompt}\nАссистент: {out}"


_WIKI_BAD_BODY = (
    "консул", "римск", "сенатор", "род.", "ум.", "— советский", "— российский", "— немецкий",
    "— американский", "— французский", "— английский", "— британский", "— итальянский",
    "— испанский", "— польский", "— японский", "— украинский", "— белорусский", "— шведский",
    "футболист", "актёр", "актер", "писатель", "композитор", "художник", "генерал", "князь",
    "епископ", "святой", "царь", "император", "город в ", "село в ", "деревня ", "посёлок ",
    "поселок ", "река в ", "озеро в ", "станция ", "коммуна ", "муниципалитет", "община ",
    "провинция ", "район ", "остров в ", "граф ", "барон ", "король ", "политический деятель",
    "государственный деятель", "военный деятель", "— км", "составляет км", "  ", "— .", "()",
    "астероид", "галактика", "кратер ", "моллюск", "вид пауков", "вид жуков", "вид бабочек",
    "вид растений", "род растений", "вид птиц", "вид рыб", "улица в ", "переулок", "альбом ",
    "сингл ", "песня ", "фильм ", "сериал ", "чемпионат ", "кубок ", "олимпийск",
)


def _iter_expotion_facts_qa(jsonl_path: Path, split: str) -> Iterator[str]:
    if not jsonl_path.exists():
        return
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            q = str(row.get("q", "")).strip()
            a = str(row.get("a", "")).strip()
            if len(q) < 6 or len(a) < 8 or len(q) + len(a) > 1200:
                continue
            if _is_llm_boilerplate(a):
                continue
            is_val = _hash_is_val(q, mod=25)
            if (split == "val") != is_val:
                continue
            yield f"Пользователь: {q}\nАссистент: {a}"


def _iter_eridai_qa(jsonl_path: Path, split: str, *, filter_md: bool = False) -> Iterator[str]:
    if not jsonl_path.exists():
        return
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            q = str(row.get("prompt", "")).strip()
            a = str(row.get("chosen", "")).strip()
            if len(q) < 6 or len(a) < 12 or len(q) + len(a) > 2200:
                continue
            if _is_llm_boilerplate(a) or _has_code_or_markup(q + "\n" + a, filter_md=filter_md):
                continue
            is_val = _hash_is_val(q, mod=20)
            if (split == "val") != is_val:
                continue
            yield f"Пользователь: {q}\nАссистент: {a}"


def _iter_sberquad(parquet_path: Path, *, max_per_context: int = 2) -> Iterator[str]:
    """Читает `kuznetsoffandrey/sberquad` (официальный split), не дублируя один контекст 5×."""
    import pyarrow.parquet as pq

    if not parquet_path.exists():
        return
    pf = pq.ParquetFile(parquet_path)
    seen_ctx: Dict[str, int] = {}
    for batch in pf.iter_batches(batch_size=512, columns=["context", "question", "answers"]):
        c_col, q_col, a_col = batch.column(0), batch.column(1), batch.column(2)
        for idx in range(batch.num_rows):
            ctx = str(c_col[idx].as_py() or "").strip()
            q = str(q_col[idx].as_py() or "").strip()
            ans_obj = a_col[idx].as_py() or {}
            texts = ans_obj.get("text") if isinstance(ans_obj, dict) else None
            ans = str(texts[0]).strip() if texts else ""
            if len(ctx) < 80 or len(ctx) > 1500 or not q or not ans:
                continue
            ch = hashlib.sha256(ctx[:200].casefold().encode("utf-8", errors="replace")).hexdigest()[:12]
            cnt = seen_ctx.get(ch, 0)
            if cnt >= max_per_context:
                continue
            seen_ctx[ch] = cnt + 1
            if cnt == 0:
                yield f"{ctx}\nПользователь: {q.capitalize()}\nАссистент: {ans}."
            else:
                yield f"Пользователь: {q.capitalize()}\nАссистент: {ans}."


def _iter_ru_wiki(
    parquet_path: Path,
    split: str,
    *,
    min_chars: int = 100,
    max_chars: int = 1100,
    qa_mode: str = "mixed",
    strict_concepts: bool = False,
) -> Iterator[str]:
    """Читает `aiplatforms/wikipedia-RuDataset`, отсекая пропуски чисел (`— км`) и (при strict_concepts) биографии/консулов/геозаглушки."""
    import pyarrow.parquet as pq

    if not parquet_path.exists():
        return
    pf = pq.ParquetFile(parquet_path)
    emitted = 0
    for batch in pf.iter_batches(batch_size=1024, columns=["user", "assistant", "u_lang", "a_lang"]):
        u_col, a_col, ul_col, al_col = batch.column(0), batch.column(1), batch.column(2), batch.column(3)
        for idx in range(batch.num_rows):
            if ul_col[idx].as_py() != "ru" or al_col[idx].as_py() != "ru":
                continue
            title = str(u_col[idx].as_py() or "").strip()
            body = str(a_col[idx].as_py() or "").strip()
            if not title or len(body) < min_chars or len(body) > max_chars:
                continue
            if "— км" in body or "составляет км" in body or "  " in body or "— ." in body or "()" in body:
                continue
            if strict_concepts:
                if len(body) < 180 or "," in title or "(" in title or any(ch.isdigit() for ch in title):
                    continue
                if body.count(". ") < 2:
                    continue
                bl = body.lower()
                if any(bad in bl for bad in _WIKI_BAD_BODY):
                    continue
            is_val = _hash_is_val(title, mod=40)  # ~2.5% на val при ~1.9M строк даёт десятки тысяч валидационных
            if (split == "val") != is_val:
                continue
            emitted += 1
            if qa_mode == "qa" or (qa_mode == "mixed" and (emitted % 2 == 0)):
                q_prefix = ("Что такое ", "Расскажи кратко: ", "Объясни, что означает ")[emitted % 3]
                yield f"Пользователь: {q_prefix}{title}?\nАссистент: {body}"
            else:
                yield f"{title}. {body}"


def _iter_tinystories_multilingual(jsonl_path: Path, split: str, *, lang_code: str = "ru") -> Iterator[str]:
    if not jsonl_path.exists():
        return
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if str(row.get("language_code", "")) != lang_code:
                continue
            text = str(row.get("output", "")).strip()
            if len(text) < 40:
                continue
            is_val = _hash_is_val(text[:200], mod=20)
            if (split == "val") != is_val:
                continue
            yield text


def _iter_russian_literature(
    jsonl_path: Path,
    split: str,
    *,
    allowed_types: Tuple[str, ...] = ("prose",),
    max_chunk_chars: int = 1600,
    max_chunks_per_work: int = 50,
    skip_old_orth: bool = True,
) -> Iterator[str]:
    """Разбивает прозу `RafaelUI/russian_literature` на связные фрагменты с разбиением train/val по произведению."""
    if not jsonl_path.exists():
        return
    type_set = set(allowed_types)
    old_chars = ("ѣ", "Ѣ", "Ѳ", "ѳ", "ѵ", "Ѵ")
    work_buckets: List[List[str]] = []
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
        for work_idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            if str(row.get("type", "")) not in type_set:
                continue
            author = str(row.get("author", "unknown"))
            is_val = _hash_is_val(f"{author}:{work_idx}", mod=20)
            if (split == "val") != is_val:
                continue
            text = str(row.get("text", ""))
            if len(text) < 200:
                continue
            if skip_old_orth and any(ch in text for ch in old_chars):
                continue
            chunks: List[str] = []
            buf: List[str] = []
            buf_len = 0
            for raw_para in text.splitlines():
                p = raw_para.strip()
                if not p:
                    continue
                if buf_len + len(p) > max_chunk_chars and buf:
                    chunk = "\n".join(buf).strip()
                    if len(chunk) >= 120:
                        chunks.append(chunk)
                        if len(chunks) >= max_chunks_per_work:
                            break
                    buf = []
                    buf_len = 0
                buf.append(p[:max_chunk_chars])
                buf_len += len(buf[-1]) + 1
            if buf and len(chunks) < max_chunks_per_work:
                chunk = "\n".join(buf).strip()
                if len(chunk) >= 120:
                    chunks.append(chunk)
            if chunks:
                work_buckets.append(chunks)

    # Перемежаем по кругу между авторами/произведениями, чтобы корпус не сдвигался к одному стилю
    max_len = max((len(b) for b in work_buckets), default=0)
    for ci in range(max_len):
        for bucket in work_buckets:
            if ci < len(bucket):
                yield bucket[ci]


def _iter_oasst_paired(path: Path, filter_boilerplate: bool = True) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            prompt = str(row.get("prompt", "")).strip()
            response = str(row.get("response", "")).strip()
            if not prompt or not response:
                continue
            if filter_boilerplate and _is_llm_boilerplate(response):
                continue
            yield f"User: {prompt}\nAssistant: {response}"


def _iter_dolly(path: Path, split: str) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            inst = str(row.get("instruction", "")).strip()
            ctx = str(row.get("context", "")).strip()
            resp = str(row.get("response", "")).strip()
            if not inst or not resp:
                continue
            digest = int(hashlib.sha256(inst.casefold().encode("utf-8")).hexdigest()[:8], 16)
            is_val = (digest % 10) == 0
            if (split == "val") != is_val:
                continue
            if ctx:
                yield f"User: {inst}\nContext: {ctx}\nAssistant: {resp}"
            else:
                yield f"User: {inst}\nAssistant: {resp}"


def _write_bin_stream(
    codec: GPT2Codec,
    docs: Iterator[str],
    out_path: Path,
    max_tokens: Optional[int] = None,
    chunk_flush: int = 250_000,
) -> Tuple[int, int, str, float]:
    """Пишет поток документов в uint16 .bin файл с EOS между документами."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    h = hashlib.sha256()
    buf: List[int] = []
    total_tokens = 0
    total_docs = 0
    total_chars = 0
    cyr_chars = 0
    eos_id = codec.eos_token_id
    with tmp_path.open("wb") as f:
        for doc in docs:
            ids = codec.encode(doc)
            if not ids:
                continue
            ids.append(eos_id)
            if max_tokens is not None and total_tokens + len(ids) > max_tokens:
                rem = max_tokens - total_tokens
                if rem > 1:
                    ids = ids[:rem]
                    ids[-1] = eos_id
                else:
                    break
            buf.extend(ids)
            total_tokens += len(ids)
            total_docs += 1
            for ch in doc:
                if ch.isalpha():
                    total_chars += 1
                    if "Ѐ" <= ch <= "ӿ":
                        cyr_chars += 1
            if len(buf) >= chunk_flush:
                arr = np.asarray(buf, dtype=np.uint16)
                raw = arr.tobytes()
                f.write(raw)
                h.update(raw)
                buf.clear()
            if max_tokens is not None and total_tokens >= max_tokens:
                break
        if buf:
            arr = np.asarray(buf, dtype=np.uint16)
            raw = arr.tobytes()
            f.write(raw)
            h.update(raw)
    os.replace(tmp_path, out_path)
    cyr_share = round(cyr_chars / max(1, total_chars), 4)
    return total_tokens, total_docs, h.hexdigest(), cyr_share


def prepare_corpus(
    corpus: str,
    out_dir: str | Path,
    *,
    max_train_tokens: Optional[int] = 10_000_000,
    max_val_tokens: Optional[int] = 500_000,
    root: str | Path = ".",
    tokenizer_dir: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Собирает `train.bin`, `val.bin` и `manifest.json` для выбранного корпуса."""
    t0 = time.perf_counter()
    root_p = Path(root)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tok_p = Path(tokenizer_dir) if tokenizer_dir is not None else (root_p / "data/gpt2")
    codec = GPT2Codec(tokenizer_dir=tok_p)

    ts_train = root_p / "data/hf/tinystories/TinyStoriesV2-GPT4-train.txt"
    ts_val = root_p / "data/hf/tinystories/TinyStoriesV2-GPT4-valid.txt"
    oa_train = root_p / "data/hf/oasst2/paired_v19/train_en_ru.jsonl"
    oa_val = root_p / "data/hf/oasst2/paired_v19/validation_en_ru.jsonl"
    oa_pq_train = root_p / "data/hf/oasst2/data/train-00000-of-00001-88ba0162028a73fc.parquet"
    oa_pq_val = root_p / "data/hf/oasst2/data/validation-00000-of-00001-1deeef95c3248fe0.parquet"
    dolly = root_p / "data/hf/dolly15k/databricks-dolly-15k.jsonl"
    saiga_pq = root_p / "data/hf/ru_corpus/IlyaGusev__saiga_scored/train.parquet"
    ruslit_jl = root_p / "data/hf/ru_corpus/RafaelUI__russian_literature/ruslit_corpus.jsonl"
    ts_multi_jl = root_p / "data/hf/ru_corpus/Dxniz__TinyStories-Multilingual/tinystories.jsonl"
    zero_pq = root_p / "data/hf/ru_corpus/ZeroAgency__ru-instruct-conversation-v1/train-00000-of-00001.parquet"
    lksy_jl = root_p / "data/hf/ru_corpus/lksy__ru_instruct_gpt4/ru_instruct_gpt4.jsonl"
    wiki_pq = root_p / "data/hf/ru_corpus/aiplatforms__wikipedia-RuDataset/wikipedia_rudataset.parquet"
    expotion_jl = root_p / "data/hf/ru_corpus/Expotion__russian-facts-qa/qa_dataset.jsonl"
    eridai_jl = root_p / "data/hf/ru_corpus/eridai__russian_dpo_qa/casca.jsonl"
    sber_tr_pq = root_p / "data/hf/ru_corpus/kuznetsoffandrey__sberquad/train-00000-of-00001.parquet"
    sber_va_pq = root_p / "data/hf/ru_corpus/kuznetsoffandrey__sberquad/validation-00000-of-00001.parquet"
    source_stats: Dict[str, int] = {}

    if corpus == "tinystories":
        tr_iter = _iter_tinystories(ts_train)
        va_iter = _iter_tinystories(ts_val)
        lang = "en"
    elif corpus == "oasst2_en_ru":
        tr_iter = _iter_oasst_paired(oa_train, filter_boilerplate=True)
        va_iter = _iter_oasst_paired(oa_val, filter_boilerplate=True)
        lang = "en+ru"
    elif corpus == "oasst2_full_ru":
        from .bpe_trainer import iter_oasst2_threads
        tr_iter = (t for _, t in iter_oasst2_threads(oa_pq_train, langs=("ru",), filter_boilerplate=True))
        va_iter = (t for _, t in iter_oasst2_threads(oa_pq_val, langs=("ru",), filter_boilerplate=True))
        lang = "ru"
    elif corpus == "enru_balanced":
        from .bpe_trainer import iter_oasst2_threads
        def _balanced(ts_p: Path, oa_pq: Path, *, repeat_ru: bool) -> Iterator[str]:
            ru_docs = [t for _, t in iter_oasst2_threads(oa_pq, langs=("ru",), filter_boilerplate=True)]
            en_oa_docs = [t for _, t in iter_oasst2_threads(oa_pq, langs=("en",), filter_boilerplate=True)]
            it_ts = _iter_tinystories(ts_p)
            ru_i = en_i = 0
            if not ru_docs:
                yield from it_ts
                return
            while True:
                # 1 EN story + 1 RU dialogue + 1 EN dialogue (повторяя RU при обучении до бюджета токенов)
                try:
                    yield next(it_ts)
                except StopIteration:
                    return
                if ru_i < len(ru_docs) or repeat_ru:
                    yield ru_docs[ru_i % len(ru_docs)]
                    ru_i += 1
                if en_i < len(en_oa_docs):
                    yield en_oa_docs[en_i]
                    en_i += 1
                elif not repeat_ru:
                    return
        tr_iter = _balanced(ts_train, oa_pq_train, repeat_ru=True)
        va_iter = _balanced(ts_val, oa_pq_val, repeat_ru=False)
        lang = "en+ru"
    elif corpus == "dolly":
        tr_iter = _iter_dolly(dolly, "train")
        va_iter = _iter_dolly(dolly, "val")
        lang = "en"
    elif corpus == "en_ru_mix":
        def _mix(ts_p: Path, oa_p: Path) -> Iterator[str]:
            it_ts = _iter_tinystories(ts_p)
            it_oa = _iter_oasst_paired(oa_p, filter_boilerplate=True)
            oa_alive = True
            while True:
                got = False
                for _ in range(2):
                    try:
                        yield next(it_ts)
                        got = True
                    except StopIteration:
                        return
                if oa_alive:
                    try:
                        yield next(it_oa)
                        got = True
                    except StopIteration:
                        oa_alive = False
                if not got:
                    return
        tr_iter = _mix(ts_train, oa_train)
        va_iter = _mix(ts_val, oa_val)
        lang = "en+ru"
    elif corpus in ("enru_large", "enru_chat"):
        from .bpe_trainer import iter_oasst2_threads
        use_lit = (corpus == "enru_large")

        def _round_robin_enru(split: str) -> Iterator[str]:
            ts_p = ts_train if split == "train" else ts_val
            oa_pq = oa_pq_train if split == "train" else oa_pq_val
            ru_ts_docs = list(_iter_tinystories_multilingual(ts_multi_jl, split, lang_code="ru"))
            ru_oa_docs = [t for _, t in iter_oasst2_threads(oa_pq, langs=("ru",), filter_boilerplate=True)]
            en_oa_docs = [t for _, t in iter_oasst2_threads(oa_pq, langs=("en",), filter_boilerplate=True)]
            it_saiga_ru = _iter_saiga_scored(saiga_pq, split, langs=("Russian",), min_opus_score=8, max_chars=4000)
            it_saiga_en = _iter_saiga_scored(saiga_pq, split, langs=("English",), min_opus_score=8, max_chars=4000)
            it_en_ts = _iter_tinystories(ts_p)
            it_lit = (
                _iter_russian_literature(ruslit_jl, split, allowed_types=("prose",), max_chunk_chars=1600, max_chunks_per_work=50)
                if use_lit else iter(())
            )

            saiga_ru_alive = True
            saiga_en_alive = True
            en_ts_alive = True
            lit_alive = use_lit
            ru_ts_i = ru_oa_i = en_oa_i = 0

            def _emit(src_name: str, doc: str) -> str:
                if split == "train":
                    source_stats[src_name] = source_stats.get(src_name, 0) + 1
                return doc

            while saiga_ru_alive or en_ts_alive or lit_alive or saiga_en_alive:
                emitted = False
                # 2 диалога Saiga RU (основа современной русской речи)
                for _ in range(2):
                    if saiga_ru_alive:
                        try:
                            yield _emit("saiga_ru", next(it_saiga_ru))
                            emitted = True
                        except StopIteration:
                            saiga_ru_alive = False
                # 1 короткая история EN TinyStories (чистый английский синтаксис)
                if en_ts_alive:
                    try:
                        yield _emit("tinystories_en", next(it_en_ts))
                        emitted = True
                    except StopIteration:
                        en_ts_alive = False
                # 1 простая русская история (не более 3×/4× повтора в train, 1 проход в val — без переобучения на 500 сказках)
                max_ru_ts_n = len(ru_ts_docs) * (1 if split == "val" else (3 if use_lit else 4))
                if ru_ts_docs and ru_ts_i < max_ru_ts_n:
                    yield _emit("tinystories_ru", ru_ts_docs[ru_ts_i % len(ru_ts_docs)])
                    ru_ts_i += 1
                    emitted = True
                # 1 фрагмент современной русской прозы (только в enru_large)
                if lit_alive:
                    try:
                        yield _emit("ruslit_prose_ru", next(it_lit))
                        emitted = True
                    except StopIteration:
                        lit_alive = False
                # 1 диалог Saiga EN (или fallback на EN OASST2)
                if saiga_en_alive:
                    try:
                        yield _emit("saiga_en", next(it_saiga_en))
                        emitted = True
                    except StopIteration:
                        saiga_en_alive = False
                elif en_oa_i < len(en_oa_docs):
                    yield _emit("oasst2_en", en_oa_docs[en_oa_i])
                    en_oa_i += 1
                    emitted = True
                # 1 диалог OASST2 RU (1 проход)
                if ru_oa_i < len(ru_oa_docs):
                    yield _emit("oasst2_ru", ru_oa_docs[ru_oa_i])
                    ru_oa_i += 1
                    emitted = True
                if not emitted:
                    break

        tr_iter = _round_robin_enru("train")
        va_iter = _round_robin_enru("val")
        lang = "en+ru"
    elif corpus in ("enru_clean_v2", "enru_chat_v2"):
        from .bpe_trainer import iter_oasst2_threads
        is_chat = (corpus == "enru_chat_v2")

        def _clean_stream(split: str) -> Iterator[str]:
            ts_p = ts_train if split == "train" else ts_val
            oa_pq = oa_pq_train if split == "train" else oa_pq_val
            seen_ru: set = set()
            ru_ts_docs = list(_iter_tinystories_multilingual(ts_multi_jl, split, lang_code="ru"))
            ru_oa_docs = [t for _, t in iter_oasst2_threads(oa_pq, langs=("ru",), filter_boilerplate=True)]
            en_oa_docs = [t for _, t in iter_oasst2_threads(oa_pq, langs=("en",), filter_boilerplate=True)]

            def _ru_dialog_chain() -> Iterator[str]:
                yield from _iter_saiga_scored(
                    saiga_pq, split, langs=("Russian",), min_opus_score=8,
                    max_chars=1800 if is_chat else 3000,
                    filter_code=True, filter_md=is_chat, seen_hashes=seen_ru,
                )
                yield from _iter_zeroagency_ru(
                    zero_pq, split,
                    max_chars=1800 if is_chat else 3000,
                    filter_code=True, filter_md=is_chat, seen_hashes=seen_ru,
                )

            it_ru_dlg = _ru_dialog_chain()
            it_lksy = _iter_lksy_ru_gpt4(lksy_jl, split, max_chars=2000 if is_chat else 2600, filter_code=True)
            it_wiki = _iter_ru_wiki(
                wiki_pq, split, min_chars=80, max_chars=750 if is_chat else 1100,
                qa_mode="qa" if is_chat else "mixed",
            )
            it_en_ts = _iter_tinystories(ts_p)
            it_saiga_en = _iter_saiga_scored(
                saiga_pq, split, langs=("English",), min_opus_score=8,
                max_chars=2000 if is_chat else 3000, filter_code=True, filter_md=is_chat,
            )

            alive = {"ru_dlg": True, "lksy": True, "wiki": True, "en_ts": True, "en_saiga": True}
            ru_ts_i = ru_oa_i = en_oa_i = 0

            def _emit(src_name: str, doc: str) -> str:
                if split == "train":
                    source_stats[src_name] = source_stats.get(src_name, 0) + 1
                return doc

            def _pull(key: str, it: Iterator[str]) -> Optional[str]:
                if not alive[key]:
                    return None
                try:
                    return next(it)
                except StopIteration:
                    alive[key] = False
                    return None

            max_ru_ts_n = len(ru_ts_docs) * (1 if split == "val" else 3)
            while any(alive.values()):
                emitted = False
                # Диалоги RU (Saiga + уникальные ZeroAgency без кода)
                for _ in range(2):
                    d = _pull("ru_dlg", it_ru_dlg)
                    if d is not None:
                        yield _emit("ru_saiga_zero", d); emitted = True
                # Короткие качественные русские Q&A и сказки (lksy)
                for _ in range(2 if is_chat else 1):
                    d = _pull("lksy", it_lksy)
                    if d is not None:
                        yield _emit("lksy_ru_gpt4", d); emitted = True
                # Современная русская энциклопедия (Wikipedia RU)
                for _ in range(1 if is_chat else 2):
                    d = _pull("wiki", it_wiki)
                    if d is not None:
                        yield _emit("ru_wiki", d); emitted = True
                # Английские истории (основа EN-синтаксиса)
                for _ in range(1 if is_chat else 2):
                    d = _pull("en_ts", it_en_ts)
                    if d is not None:
                        yield _emit("tinystories_en", d); emitted = True
                # Простые русские истории (<= 3× в train, 1× в val)
                if ru_ts_docs and ru_ts_i < max_ru_ts_n:
                    yield _emit("tinystories_ru", ru_ts_docs[ru_ts_i % len(ru_ts_docs)])
                    ru_ts_i += 1; emitted = True
                # Английский диалог (Saiga EN -> OASST2 EN)
                d = _pull("en_saiga", it_saiga_en)
                if d is not None:
                    yield _emit("saiga_en", d); emitted = True
                elif en_oa_i < len(en_oa_docs):
                    yield _emit("oasst2_en", en_oa_docs[en_oa_i])
                    en_oa_i += 1; emitted = True
                # Русский диалог OASST2
                if ru_oa_i < len(ru_oa_docs):
                    yield _emit("oasst2_ru", ru_oa_docs[ru_oa_i])
                    ru_oa_i += 1; emitted = True
                if not emitted:
                    break

        tr_iter = _clean_stream("train")
        va_iter = _clean_stream("val")
        lang = "en+ru"
    elif corpus in ("enru_clean_v3", "enru_chat_v3"):
        from .bpe_trainer import iter_oasst2_threads
        is_chat = (corpus == "enru_chat_v3")

        def _clean_v3_stream(split: str) -> Iterator[str]:
            ts_p = ts_train if split == "train" else ts_val
            oa_pq = oa_pq_train if split == "train" else oa_pq_val
            sber_pq = sber_tr_pq if split == "train" else sber_va_pq
            seen_ru: set = set()
            ru_ts_docs = list(_iter_tinystories_multilingual(ts_multi_jl, split, lang_code="ru"))
            ru_oa_docs = [t for _, t in iter_oasst2_threads(oa_pq, langs=("ru",), filter_boilerplate=True)]
            en_oa_docs = [t for _, t in iter_oasst2_threads(oa_pq, langs=("en",), filter_boilerplate=True)]

            def _ru_dialog_chain() -> Iterator[str]:
                yield from _iter_saiga_scored(
                    saiga_pq, split, langs=("Russian",), min_opus_score=8,
                    max_chars=1800 if is_chat else 2600,
                    filter_code=True, filter_md=is_chat, seen_hashes=seen_ru,
                )
                yield from _iter_zeroagency_ru(
                    zero_pq, split,
                    max_chars=1800 if is_chat else 2600,
                    filter_code=True, filter_md=is_chat, seen_hashes=seen_ru,
                )

            it_exp = _iter_expotion_facts_qa(expotion_jl, split)
            it_eridai = _iter_eridai_qa(eridai_jl, split, filter_md=is_chat)
            it_sber = _iter_sberquad(sber_pq, max_per_context=1 if is_chat else 2)
            it_ru_dlg = _ru_dialog_chain()
            it_lksy = _iter_lksy_ru_gpt4(lksy_jl, split, max_chars=2000 if is_chat else 2600, filter_code=True)
            it_wiki = _iter_ru_wiki(
                wiki_pq, split, min_chars=180, max_chars=900 if is_chat else 1200,
                qa_mode="qa" if is_chat else "mixed", strict_concepts=True,
            )
            it_en_ts = _iter_tinystories(ts_p)
            it_saiga_en = _iter_saiga_scored(
                saiga_pq, split, langs=("English",), min_opus_score=8,
                max_chars=2000 if is_chat else 2600, filter_code=True, filter_md=is_chat,
            )

            alive = {
                "exp": True, "eridai": True, "sber": True,
                "ru_dlg": True, "lksy": True, "wiki": True,
                "en_ts": True, "en_saiga": True,
            }
            ru_ts_i = ru_oa_i = en_oa_i = 0

            def _emit(src_name: str, doc: str) -> str:
                if split == "train":
                    source_stats[src_name] = source_stats.get(src_name, 0) + 1
                return doc

            def _pull(key: str, it: Iterator[str]) -> Optional[str]:
                if not alive[key]:
                    return None
                try:
                    return next(it)
                except StopIteration:
                    alive[key] = False
                    return None

            max_ru_ts_n = len(ru_ts_docs) * (1 if split == "val" else 3)
            while any(alive.values()):
                emitted = False
                # Чистые короткие русские факты Q&A (Expotion 73k — ядро грамотных ответов RU!)
                for _ in range(3 if is_chat else 2):
                    d = _pull("exp", it_exp)
                    if d is not None:
                        yield _emit("expotion_ru_qa", d); emitted = True
                # Современные диалоги RU (eridai + Saiga/ZeroAgency без кода)
                d = _pull("eridai", it_eridai)
                if d is not None:
                    yield _emit("eridai_ru_qa", d); emitted = True
                for _ in range(2):
                    d = _pull("ru_dlg", it_ru_dlg)
                    if d is not None:
                        yield _emit("ru_saiga_zero", d); emitted = True
                # Сказки и короткие Q&A lksy (высокая чистота, 0.280 tok/char)
                for _ in range(2 if is_chat else 1):
                    d = _pull("lksy", it_lksy)
                    if d is not None:
                        yield _emit("lksy_ru_gpt4", d); emitted = True
                # Понимание прочитанного SberQuAD (русские энциклопедические абзацы + Q&A)
                d = _pull("sber", it_sber)
                if d is not None:
                    yield _emit("sberquad_ru", d); emitted = True
                # Строго отфильтрованные понятия Wikipedia RU (0 консулов, 0 биографий, 0 геозаглушек!)
                if not is_chat:
                    d = _pull("wiki", it_wiki)
                    if d is not None:
                        yield _emit("ru_wiki_concepts", d); emitted = True
                elif (source_stats.get("ru_wiki_concepts", 0) < source_stats.get("expotion_ru_qa", 0) // 4):
                    d = _pull("wiki", it_wiki)
                    if d is not None:
                        yield _emit("ru_wiki_concepts", d); emitted = True
                # Простые английские истории (сохраняем сильный EN)
                for _ in range(1 if is_chat else 2):
                    d = _pull("en_ts", it_en_ts)
                    if d is not None:
                        yield _emit("tinystories_en", d); emitted = True
                if ru_ts_docs and ru_ts_i < max_ru_ts_n:
                    yield _emit("tinystories_ru", ru_ts_docs[ru_ts_i % len(ru_ts_docs)])
                    ru_ts_i += 1; emitted = True
                d = _pull("en_saiga", it_saiga_en)
                if d is not None:
                    yield _emit("saiga_en", d); emitted = True
                elif en_oa_i < len(en_oa_docs):
                    yield _emit("oasst2_en", en_oa_docs[en_oa_i])
                    en_oa_i += 1; emitted = True
                if ru_oa_i < len(ru_oa_docs):
                    yield _emit("oasst2_ru", ru_oa_docs[ru_oa_i])
                    ru_oa_i += 1; emitted = True
                if not emitted:
                    break

        tr_iter = _clean_v3_stream("train")
        va_iter = _clean_v3_stream("val")
        lang = "en+ru"
    else:
        raise ValueError(
            f"Unknown corpus {corpus!r}; expected tinystories, oasst2_en_ru, oasst2_full_ru, "
            "enru_balanced, dolly, en_ru_mix, enru_large, enru_chat, enru_clean_v2, enru_chat_v2, enru_clean_v3, enru_chat_v3"
        )

    tr_tok, tr_docs, tr_sha, tr_cyr = _write_bin_stream(codec, tr_iter, out_p / "train.bin", max_tokens=max_train_tokens)
    va_tok, va_docs, va_sha, va_cyr = _write_bin_stream(codec, va_iter, out_p / "val.bin", max_tokens=max_val_tokens)

    manifest = {
        "format": "ziwago-uint16-1",
        "corpus": corpus,
        "language": lang,
        "vocab_size": codec.vocab_size,
        "eos_token_id": codec.eos_token_id,
        "tokenizer_dir": str(tok_p),
        "tokenizer_sha256": codec.sha256,
        "train": {"file": "train.bin", "tokens": tr_tok, "docs": tr_docs, "sha256": tr_sha, "cyrillic_alpha_share": tr_cyr},
        "val": {"file": "val.bin", "tokens": va_tok, "docs": va_docs, "sha256": va_sha, "cyrillic_alpha_share": va_cyr},
        "train_source_docs": source_stats,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_p / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


class MemmapTokenDataset(Dataset):
    """Быстрая выборка последовательных окон `[seq_len]` с O(1) расходом RAM."""

    def __init__(self, bin_path: str | Path, seq_len: int, *, stride: Optional[int] = None):
        self.bin_path = Path(bin_path)
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else self.seq_len
        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        if len(self.data) <= self.seq_len + 1:
            raise ValueError(f"Token shard {bin_path} is too short ({len(self.data)}) for seq_len={seq_len}")
        self.n_windows = (len(self.data) - self.seq_len - 1) // self.stride + 1

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        chunk = np.asarray(self.data[start:start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y
