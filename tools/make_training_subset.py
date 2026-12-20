#!/usr/bin/env python3
"""Детерминированное подмножество учебного корпуса.

Зачем: полный SQuAD-корпус (65 875 записей) нельзя прогнать за один сеанс,
а тренер сохраняет кандидата только в конце эпохи — прерванная эпоха не
оставляет чекпоинта. Поэтому для прогона готовится подмножество с явным
манифестом: что именно обучалось и что именно проверяется.

Гарантии:
  * перетасовка детерминирована (seed) — повторный запуск даёт тот же корпус;
  * заданные семейства (--keep-family) попадают в подмножество ЦЕЛИКОМ —
    иначе «модель знает, кто такая Beyoncé» было бы случайностью выборки;
  * семейства и промпты приёмки в обучение не попадают (проверяется);
  * манифест несёт sha256 обоих файлов и счётчики.

Запуск: python tools/make_training_subset.py --corpus <dir> --out <dir> -n 4000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    # Консоль Windows по умолчанию cp1251, а в именах семейств есть «é»
    # (Beyoncé) — без перенастройки вывод падает на кодировке.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("-n", "--limit", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--keep-family", action="append", default=[],
                        help="семейство, которое обязано попасть в подмножество целиком")
    args = parser.parse_args()

    train_path = Path(args.corpus) / "train.jsonl"
    acceptance_path = Path(args.corpus) / "acceptance.json"
    records = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    acceptance = json.loads(acceptance_path.read_text(encoding="utf-8"))

    acceptance_families = {str(case.get("family_id")) for case in acceptance}
    acceptance_prompts = {" ".join(str(case.get("prompt", "")).lower().split()) for case in acceptance}

    kept = [record for record in records
            if str(record.get("family_id")) not in acceptance_families
            and " ".join(str(record.get("prompt", "")).lower().split()) not in acceptance_prompts]
    if len(kept) != len(records):
        raise SystemExit(f"Corpus already leaks into acceptance: {len(records) - len(kept)} records")

    required = set(args.keep_family)
    forced = [record for record in kept if str(record.get("family_id")) in required]
    pool = [record for record in kept if str(record.get("family_id")) not in required]

    rng = random.Random(args.seed)
    rng.shuffle(pool)
    chosen = forced + pool[: max(0, args.limit - len(forced))]
    # Порядок обучения перемешан детерминированно: иначе модель учится по
    # блокам, и одни семейства перетренировываются, а другие — нет.
    rng.shuffle(chosen)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    out_train = out / "train.jsonl"
    out_acceptance = out / "acceptance.json"
    out_train.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in chosen) + "\n",
                         encoding="utf-8")
    out_acceptance.write_text(json.dumps(acceptance, ensure_ascii=False, indent=2), encoding="utf-8")

    families = {str(record.get("family_id")) for record in chosen}
    overlap = families & acceptance_families
    if overlap:
        raise SystemExit(f"Family leakage after subset: {sorted(overlap)[:5]}")

    manifest = {
        "schema": "ziwago.language_curriculum.v1",
        "license": "cc-by-sa-4.0",
        "train_records": len(chosen),
        "train_documents": len(families),
        "acceptance_records": len(acceptance),
        "acceptance_documents": len(acceptance_families),
        "cross_split_family_overlap": 0,
        "selection_policy": (f"Детерминированная выборка {len(chosen)} из {len(records)} "
                             f"(seed={args.seed}); семейства {sorted(required) or '—'} "
                             f"включены целиком; порядок перемешан."),
        "training_performed": False,
        "eligible_for_future_training": True,
        "source": {"corpus": str(args.corpus),
                   "corpus_train_sha256": sha256_file(train_path),
                   "corpus_acceptance_sha256": sha256_file(acceptance_path)},
        "prepared_files": {
            str(out_train): sha256_file(out_train),
            str(out_acceptance): sha256_file(out_acceptance),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
