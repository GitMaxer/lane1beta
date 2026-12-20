#!/usr/bin/env python3
"""Сборка учебного корпуса из полного SQuAD в формате ziwago.language_curriculum.v1.

Зачем: корпуса v6_union (162 записи) и v8 (1323) слишком малы — модель не
выучивает свободную формулировку ответа. В том же parquet лежит 87 599
вопросов SQuAD; этот инструмент превращает их в пары (вопрос → предложение
с ответом) с семейством на статью, provenance и held-out приёмкой.

Контракты, которые проверяются ДО записи (иначе тренер сам их не найдёт):
  * семейства обучения и семейства приёмки не пересекаются;
  * промпт приёмки не встречается в обучении;
  * в приёмке нет документа (closed_book) — иначе это open_book;
  * каждый ответ — предложение исходного контекста (никаких выдуманных ответов).

Запуск: python tools/build_squad_curriculum.py --out <dir> [--max-records N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PARQUET = Path(r"D:\Ziwago18-storage\data\hf\squad\plain_text\train-00000-of-00001.parquet")
REPO = "rajpurkar/squad"
REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sentence_with_span(context: str, start: int, end: int) -> tuple[str, int, int]:
    """Предложение исходного контекста, содержащее ответ, и его границы.

    Ответ берётся из САМОГО документа (никаких выдуманных ответов): границы
    предложения ищутся по исходному тексту, поэтому смещения в provenance
    соответствуют байтам контекста.
    """
    left = 0
    for match in _SENTENCE_END.finditer(context):
        if match.start() > start:
            break
        left = match.end()
    right = len(context)
    for match in _SENTENCE_END.finditer(context):
        if match.end() >= end:
            right = match.end()
            break
    sentence = context[left:right].strip()
    span_start = context.find(sentence, left) if sentence else start
    span_end = span_start + len(sentence) if sentence else end
    return sentence, span_start, span_end


def bpe_length(text: str) -> int:
    """Длина ответа в токенах GPT-2 (тот же токенизатор, что у организма)."""
    try:
        from ziwago.organism import flat as _flat
        tokenizer = _flat._gpt2_mod
        if tokenizer is not None and getattr(tokenizer, "_WORKER_VOCAB", None) is not None:
            return int(len(tokenizer.encode(text)))
    except Exception:                                    # noqa: BLE001
        pass
    return len(text.split())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-records", type=int, default=0,
                        help="0 = весь parquet")
    parser.add_argument("--max-answers", type=int, default=3,
                        help="сколько вопросов брать из одной статьи")
    parser.add_argument("--acceptance-articles", type=int, default=40,
                        help="сколько статей оставить под held-out приёмку")
    parser.add_argument("--min-answer-chars", type=int, default=12)
    parser.add_argument("--parquet", type=Path, default=PARQUET)
    parser.add_argument("--merge-train", type=Path, action="append", default=[],
                        help="дополнительные train.jsonl для слияния (повторяемый аргумент)")
    parser.add_argument("--acceptance-file", type=Path, default=None,
                        help="использовать готовый acceptance.json вместо сгенерированного; "
                             "его семейства автоматически исключаются из обучения")
    args = parser.parse_args()

    import pyarrow.parquet as pq

    parquet_sha = sha256_file(args.parquet)
    table = pq.read_table(args.parquet)
    rows = table.to_pylist()
    print(json.dumps({"parquet": str(args.parquet), "rows": len(rows),
                      "sha256": parquet_sha}, ensure_ascii=False), flush=True)

    # Статьи идти блоками: контекст одной статьи встречается в нескольких
    # строках parquet (в SQuAD строка = ОДИН вопрос, а не статья). Поэтому
    # сначала ГРУППИРУЕМ строки по (title, context) и собираем все вопросы
    # статьи, и только потом выбираем held-out — иначе терялось бы 4/5
    # вопросов (замер: 11 171 запись вместо ~50 000).
    grouped: dict[str, dict] = {}
    for row in rows:
        context = row.get("context") or ""
        title = row.get("title") or ""
        question = row.get("question") or ""
        if not context.strip() or not title.strip() or not question.strip():
            continue
        answers = row.get("answers") or {}
        texts = answers.get("text") or []
        starts = answers.get("answer_start") or []
        if not texts or not starts:
            continue
        key = f"{title}\x00{context}"
        article = grouped.get(key)
        if article is None:
            article = {"title": title, "context": context, "questions": [],
                       "answer_starts": [], "ids": []}
            grouped[key] = article
        article["questions"].append(question)
        article["answer_starts"].append(int(starts[0]))
        article["ids"].append(str(row.get("id") or ""))
    articles = list(grouped.values())

    print(json.dumps({"articles": len(articles),
                      "questions": sum(len(item["questions"]) for item in articles)},
                     ensure_ascii=False), flush=True)

    print(json.dumps({"articles": len(articles)}, ensure_ascii=False), flush=True)

    # Held-out: последние УНИКАЛЬНЫЕ названия статей, детерминированно
    # (сортировка по названию — выбор не зависит от порядка parquet).
    # В SQuAD 18 891 контекста на ~440 уникальных названий: одно название =
    # несколько разделов одной статьи. Поэтому held-out выбирается ПО
    # НАЗВАНИЯМ, и в приёмку уходят ВСЕ разделы этих статей — иначе
    # приёмка и обучение делили бы одну статью.
    ordered = sorted(articles, key=lambda item: item["title"])
    all_titles = sorted({item["title"] for item in ordered})
    acceptance_titles = set(all_titles[-args.acceptance_articles:])
    train_articles = [item for item in ordered if item["title"] not in acceptance_titles]

    train_records: list[dict] = []
    acceptance_cases: list[dict] = []
    seen_prompts: set[str] = set()
    skipped = Counter()

    def build_pairs(article: dict) -> list[dict]:
        pairs = []
        title, context = article["title"], article["context"]
        context_sha = hashlib.sha256(context.encode("utf-8")).hexdigest()
        for index, question in enumerate(article["questions"][: args.max_answers]):
            starts = article["answer_starts"]
            if index >= len(starts):
                break
            start = int(starts[index])
            answer_text = context[start: start + len(question)]
            if len(answer_text) < args.min_answer_chars:
                skipped["short_answer"] += 1
                continue
            sentence, span_start, span_end = sentence_with_span(context, start, start + len(answer_text))
            if not sentence:
                skipped["no_sentence"] += 1
                continue
            question_id = (article["ids"][index] if index < len(article["ids"]) else "")
            pairs.append({
                "prompt": question.strip(),
                "response": sentence.strip(),
                "source": f"{REPO}:train",
                "family_id": f"squad:article:{title}",
                "split": "train",
                "evidence_kind": "document_span",
                "truth_verified_externally": False,
                "provenance": {
                    "repository": REPO,
                    "revision": REVISION,
                    "path": str(args.parquet),
                    "sha256": parquet_sha,
                    "question_id": question_id,
                    "title": title,
                    "context_sha256": context_sha,
                    "span_start": span_start,
                    "span_end": span_end,
                },
            })
        return pairs

    for article in train_articles:
        for pair in build_pairs(article):
            key = " ".join(pair["prompt"].lower().split())
            if not key or key in seen_prompts:
                skipped["duplicate_prompt"] += 1
                continue
            seen_prompts.add(key)
            pair["response_bpe_tokens"] = bpe_length(pair["response"])
            train_records.append(pair)
            if args.max_records and len(train_records) >= args.max_records:
                break
        if args.max_records and len(train_records) >= args.max_records:
            break

    for article in ordered:
        if article["title"] not in acceptance_titles:
            continue
        for pair in build_pairs(article):
            key = " ".join(pair["prompt"].lower().split())
            if key in seen_prompts:
                skipped["acceptance_prompt_leak"] += 1
                continue
            seen_prompts.add(key)
            acceptance_cases.append({
                "prompt": pair["prompt"],
                "expected_concepts": [pair["response"]],
                "family_id": pair["family_id"],
                "reference": pair["response"],
                "split": "acceptance",
                "reference_context_not_provided_to_model": True,
                "provenance": pair["provenance"],
            })

    # Слияние с готовыми корпусами: их записи сохраняются как есть, но
    # промпты, уже встречающиеся в обучении, не дублируются.
    merged_records = 0
    for extra in args.merge_train:
        for line in Path(extra).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            key = " ".join(str(record.get("prompt", "")).lower().split())
            if not key or key in seen_prompts:
                skipped["merge_duplicate_prompt"] += 1
                continue
            seen_prompts.add(key)
            record.setdefault("split", "train")
            train_records.append(record)
            merged_records += 1

    # Внешняя приёмка: её семейства обязаны быть вычеркнуты из обучения.
    external_acceptance: list[dict] = []
    if args.acceptance_file is not None:
        external_acceptance = json.loads(Path(args.acceptance_file).read_text(encoding="utf-8"))
        blocked_families = {str(case.get("family_id")) for case in external_acceptance}
        blocked_prompts = {" ".join(str(case.get("prompt", "")).lower().split())
                           for case in external_acceptance}
        before = len(train_records)
        train_records = [record for record in train_records
                         if str(record.get("family_id")) not in blocked_families
                         and " ".join(str(record.get("prompt", "")).lower().split()) not in blocked_prompts]
        skipped["external_acceptance_removed"] = before - len(train_records)
        acceptance_cases = external_acceptance

    train_families = {record["family_id"] for record in train_records}
    acceptance_families = {case["family_id"] for case in acceptance_cases}
    overlap = train_families & acceptance_families
    if overlap:
        raise SystemExit(f"Family leakage between train and acceptance: {sorted(overlap)[:5]}")
    train_prompts = {" ".join(record["prompt"].lower().split()) for record in train_records}
    leaked = [case["prompt"] for case in acceptance_cases
              if " ".join(case["prompt"].lower().split()) in train_prompts]
    if leaked:
        raise SystemExit(f"Prompt leakage into acceptance: {leaked[:3]}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    acceptance_path = out / "acceptance.json"
    train_path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in train_records) + "\n",
                          encoding="utf-8")
    acceptance_path.write_text(json.dumps(acceptance_cases, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "schema": "ziwago.language_curriculum.v1",
        "license": "cc-by-sa-4.0",
        "train_records": len(train_records),
        "train_documents": len(train_families),
        "acceptance_records": len(acceptance_cases),
        "acceptance_documents": len(acceptance_families),
        "cross_split_family_overlap": 0,
        "selection_policy": (f"Полный SQuAD из {args.parquet.name}; до {args.max_answers} вопросов "
                             f"на статью; последние {args.acceptance_articles} статей (по названию) "
                             f"оставлены под held-out приёмку."),
        "training_performed": False,
        "eligible_for_future_training": True,
        "skipped": dict(skipped),
        "merged_records": merged_records,
        "acceptance_source": str(args.acceptance_file) if args.acceptance_file else "built_from_parquet",
        "prepared_files": {
            str(train_path): sha256_file(train_path),
            str(acceptance_path): sha256_file(acceptance_path),
        },
        "source_sha256": {str(args.parquet): parquet_sha},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
