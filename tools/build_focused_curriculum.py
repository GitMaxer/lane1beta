#!/usr/bin/env python3
"""Сфокусированный обучающий корпус для прогона ограниченной длительности.

Зачем: полный корпус SQuAD (65 875 записей) при 20–25 с на запись — это
многочасовой прогон. Здесь собирается корпус, который за то же время даёт
и проверяемую связанную генерацию, и честное покрытие доменов приёмки.

Что внутри (всё фиксируется манифестом):
  * `v6_union` целиком — в нём живут контрольные вопросы (Notre Dame,
    Beyoncé, Montana, Genocide);
  * семейство `squad:article:Beyoncé` целиком из полного SQuAD — без него
    «модель знает, кто такая Beyoncé» было бы случайностью выборки;
  * стратифицированная выборка из смешанного корпуса v8 (wikitext103,
    npc_dialogue_v2, tinystories, dolly15k) — это те домены, на которых
    построена приёмка (116 кейсов, 86 семейств);
  * стратифицированная выборка прочих SQuAD-статей.

Гарантии: нет пересечения семейств и промптов с приёмкой, нет дублей
промптов, манифест несёт sha256 и счётчики.

Запуск:
  python tools/build_focused_curriculum.py --out <dir> --v6 <file> --squad-full <dir> \
      --mixed <file> --acceptance <file> --per-mixed-source 30 --squad-sample 60
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--v6", type=Path, required=True)
    parser.add_argument("--squad-full", type=Path, required=True)
    parser.add_argument("--mixed", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path, required=True)
    parser.add_argument("--per-mixed-source", type=int, default=30)
    parser.add_argument("--squad-sample", type=int, default=60)
    parser.add_argument("--keep-family", action="append", default=["squad:article:Beyoncé"])
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args()

    acceptance = json.loads(args.acceptance.read_text(encoding="utf-8"))
    acceptance_families = {str(case.get("family_id")) for case in acceptance}
    acceptance_prompts = {" ".join(str(case.get("prompt", "")).lower().split()) for case in acceptance}

    v6 = read_jsonl(args.v6)
    squad_full = read_jsonl(args.squad_full / "train.jsonl")
    mixed = read_jsonl(args.mixed)

    keep_families = set(args.keep_family)
    chosen: list[dict] = []
    seen_prompts: set[str] = set()
    stats = Counter()

    def add(record: dict, bucket: str) -> bool:
        key = " ".join(str(record.get("prompt", "")).lower().split())
        if not key or key in seen_prompts:
            stats["skipped_duplicate"] += 1
            return False
        if str(record.get("family_id")) in acceptance_families or key in acceptance_prompts:
            stats["skipped_leak"] += 1
            return False
        seen_prompts.add(key)
        record = dict(record)
        record.setdefault("split", "train")
        record["curriculum_bucket"] = bucket
        chosen.append(record)
        stats[bucket] += 1
        return True

    # 1. Контрольный корпус целиком.
    for record in v6:
        add(record, "v6_union")
    # 2. Отмеченные семейства из полного SQuAD — целиком.
    for record in squad_full:
        if str(record.get("family_id")) in keep_families:
            add(record, "squad_keep_family")
    # 3. Смешанный корпус — поровну из каждого источника (домены приёмки).
    by_source: dict[str, list[dict]] = {}
    for record in mixed:
        by_source.setdefault(str(record.get("source", "unknown")), []).append(record)
    rng = random.Random(args.seed)
    for source in sorted(by_source):
        pool = by_source[source]
        rng.shuffle(pool)
        for record in pool[: args.per_mixed_source]:
            add(record, f"mixed:{source}")
    # 4. Прочие SQuAD-статьи — выборкой по семействам (не по отдельной записи).
    by_family: dict[str, list[dict]] = {}
    for record in squad_full:
        family = str(record.get("family_id"))
        if family in keep_families:
            continue
        by_family.setdefault(family, []).append(record)
    families = sorted(by_family)
    rng.shuffle(families)
    taken = 0
    for family in families:
        if taken >= args.squad_sample:
            break
        for record in by_family[family]:
            if add(record, "squad_other"):
                taken += 1
                break

    rng.shuffle(chosen)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "train.jsonl"
    acceptance_path = out / "acceptance.json"
    train_path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in chosen) + "\n",
                          encoding="utf-8")
    acceptance_path.write_text(json.dumps(acceptance, ensure_ascii=False, indent=2), encoding="utf-8")

    families = {str(record.get("family_id")) for record in chosen}
    overlap = families & acceptance_families
    if overlap:
        raise SystemExit(f"Family leakage: {sorted(overlap)[:5]}")
    prompts = {" ".join(str(record.get("prompt", "")).lower().split()) for record in chosen}
    leaked = prompts & acceptance_prompts
    if leaked:
        raise SystemExit(f"Prompt leakage: {sorted(leaked)[:3]}")

    manifest = {
        "schema": "ziwago.language_curriculum.v1",
        "license": "cc-by-sa-4.0",
        "train_records": len(chosen),
        "train_documents": len(families),
        "acceptance_records": len(acceptance),
        "acceptance_documents": len(acceptance_families),
        "cross_split_family_overlap": 0,
        "selection_policy": (f"Сфокусированный корпус: v6_union целиком + семейства "
                             f"{sorted(keep_families)} из полного SQuAD + по {args.per_mixed_source} "
                             f"записей из каждого источника смешанного корпуса + {args.squad_sample} "
                             f"прочих SQuAD-статей; seed={args.seed}."),
        "buckets": dict(stats),
        "training_performed": False,
        "eligible_for_future_training": True,
        "prepared_files": {
            str(train_path): sha256_file(train_path),
            str(acceptance_path): sha256_file(acceptance_path),
        },
        "source_sha256": {
            str(args.v6): sha256_file(args.v6),
            str(args.mixed): sha256_file(args.mixed),
            str(args.squad_full / "train.jsonl"): sha256_file(args.squad_full / "train.jsonl"),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
