#!/usr/bin/env python3
"""Корпус с приоритетным порядком: сначала контрольные вопросы, потом Beyoncé.

Зачем: при 74 с на запись полный сфокусированный корпус (603 записи) — это
12 часов. Порядок обучения решает, ЧТО модель выучит за ограниченное время,
поэтому контрольные вопросы и семейство Beyoncé ставятся в начало, а
смешанный корпус (домены приёмки) — в конец.

Запись в начало идут:
  1. контрольные вопросы (6) — их спрашивает проверка генерации;
  2. семейство `squad:article:Beyoncé` — факты о Beyoncé из полного SQuAD;
  3. остальные записи сфокусированного корпуса в прежнем порядке.

Запуск:
  python tools/build_priority_curriculum.py --corpus <dir> --out <dir> [--limit N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

CONTROL_PROMPTS = (
    "To whom did the Virgin Mary allegedly appear in 1858 in Lourdes France?",
    "The Basilica of the Sacred heart at Notre Dame is beside to which structure?",
    "Who managed the Destiny's Child group?",
    "On what date was Beyonce born?",
    "Where does the state's name come from?",
    "What is the states rank in size?",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 = весь корпус")
    parser.add_argument("--beyonce-family", default="squad:article:Beyoncé")
    parser.add_argument("--repeat-controls", type=int, default=1,
                        help="сколько раз повторить контрольные вопросы: одна эпоха "
                             "по 6 вопросам почти ничего не запоминает, а именно "
                             "они проверяются генерацией")
    parser.add_argument("--beyonce-limit", type=int, default=0,
                        help="сколько записей семейства Beyoncé взять (0 = все)")
    args = parser.parse_args()

    source_train = Path(args.corpus) / "train.jsonl"
    source_acceptance = Path(args.corpus) / "acceptance.json"
    records = [json.loads(line) for line in source_train.read_text(encoding="utf-8").splitlines() if line.strip()]
    acceptance = json.loads(source_acceptance.read_text(encoding="utf-8"))

    controls = [record for record in records if str(record.get("prompt")) in CONTROL_PROMPTS]
    missing = set(CONTROL_PROMPTS) - {str(record.get("prompt")) for record in controls}
    if missing:
        raise SystemExit(f"Corpus is missing control prompts: {sorted(missing)}")
    beyonce = [record for record in records
               if str(record.get("family_id")) == args.beyonce_family
               and str(record.get("prompt")) not in CONTROL_PROMPTS]
    if args.beyonce_limit:
        beyonce = beyonce[: args.beyonce_limit]
    rest = [record for record in records
            if record not in controls and record not in beyonce]

    ordered = (controls * max(1, int(args.repeat_controls))) + beyonce + rest
    if args.limit:
        ordered = ordered[: args.limit]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    acceptance_path = out / "acceptance.json"
    train_path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in ordered) + "\n",
                          encoding="utf-8")
    acceptance_path.write_text(json.dumps(acceptance, ensure_ascii=False, indent=2), encoding="utf-8")

    acceptance_families = {str(case.get("family_id")) for case in acceptance}
    acceptance_prompts = {" ".join(str(case.get("prompt", "")).lower().split()) for case in acceptance}
    train_families = {str(record.get("family_id")) for record in ordered}
    train_prompts = {" ".join(str(record.get("prompt", "")).lower().split()) for record in ordered}
    if train_families & acceptance_families:
        raise SystemExit("Family leakage into acceptance")
    if train_prompts & acceptance_prompts:
        raise SystemExit("Prompt leakage into acceptance")

    manifest = {
        "schema": "ziwago.language_curriculum.v1",
        "license": "cc-by-sa-4.0",
        "train_records": len(ordered),
        "train_documents": len(train_families),
        "acceptance_records": len(acceptance),
        "acceptance_documents": len(acceptance_families),
        "cross_split_family_overlap": 0,
        "selection_policy": (f"Приоритетный порядок: {len(controls)} контрольных вопросов "
                             f"× {args.repeat_controls} повторов, затем "
                             f"{len(beyonce)} записей семейства {args.beyonce_family}, затем остальные "
                             f"в порядке исходного корпуса"
                             + (f"; обрезан до {args.limit} записей" if args.limit else "") + "."),
        "bucket_order": ["control_questions", "squad_keep_family", "rest"],
        "control_prompts": list(CONTROL_PROMPTS),
        "buckets": dict(Counter(str(record.get("curriculum_bucket", "rest")) for record in ordered)),
        "training_performed": False,
        "eligible_for_future_training": True,
        "source_sha256": {
            str(source_train): sha256_file(source_train),
            str(source_acceptance): sha256_file(source_acceptance),
        },
        "prepared_files": {
            str(train_path): sha256_file(train_path),
            str(acceptance_path): sha256_file(acceptance_path),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
