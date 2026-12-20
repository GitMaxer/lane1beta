#!/usr/bin/env python3
"""Замер скорости генерации СТАРОЙ версии (Ziwago-main8) — базовый уровень.

Владелец: «запускаешь норм чекпоинт с генерацией на старой версии, и меришь
скорость — должно быть очень быстро, в рамках 5 минут».

Код берётся из C:\\Users\\yarma\\Desktop\\Ziwago-main8 (старая линия), данные
токенизатора — из Ziwago18 (в Ziwago-main8 каталог data пуст), чекпоинт —
старая линия: ziwago_v11_5_gpt2_parity_master.pt.

Запуск:
  python tools\\probes\\old_version_speed.py --questions 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

OLD_TREE = Path(r"C:\Users\yarma\Desktop\Ziwago-main8")
NEW_TREE = Path(r"C:\Users\yarma\Desktop\Ziwago18")
OLD_CKPT = OLD_TREE / "ziwago_v11_5_gpt2_parity_master.pt"
CURRICULUM = Path(r"D:\Ziwago18-storage\data\hf\squad\language_v19_v6_union\train.jsonl")


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, default=6)
    parser.add_argument("--checkpoint", type=Path, default=OLD_CKPT)
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="без чекпоинта (свежая модель): мастер старой линии "
                             "не грузится на этой машине, а скорость пути генерации "
                             "от весов не зависит")
    args = parser.parse_args()

    # Код старой линии должен быть первым в sys.path: вставляем NEW, потом OLD —
    # тогда OLD оказывается на индексе 0 и импортируется именно он.
    sys.path.insert(0, str(NEW_TREE))
    sys.path.insert(0, str(OLD_TREE))
    import torch                                         # noqa: E402
    torch.set_num_threads(6)

    import ziwago_assistant                              # noqa: E402
    print(json.dumps({"stage": "import", "assistant_from": ziwago_assistant.__file__},
                     ensure_ascii=False), flush=True)

    rows = [json.loads(line) for line in
            CURRICULUM.read_text(encoding="utf-8").splitlines() if line.strip()][: args.questions]

    started = time.perf_counter()
    if args.no_checkpoint:
        # Старый мастер на этой машине не грузится (нужно >7 ГБ при свободных
        # 7.6 ГБ), поэтому меряем скорость пути генерации на свежей модели:
        # скорость зависит от кода, а не от весов.
        original = ziwago_assistant.ZiwagoGenesisDreamOrganismV18

        def without_checkpoint(*args_, **kwargs_):
            kwargs_["auto_load_checkpoint"] = False
            kwargs_["checkpoint_path"] = None
            return original(*args_, **kwargs_)

        ziwago_assistant.ZiwagoGenesisDreamOrganismV18 = without_checkpoint
        # Резолвер мастер-чекпоинта в старой линии «жёстко падает», если файла
        # нет — подсовываем существующий путь, грузить его всё равно не будем.
        ziwago_assistant.resolve_master_checkpoint_path = (
            lambda root=None, explicit_path=None: Path(explicit_path or OLD_CKPT))
        assistant = ziwago_assistant.ZiwagoBiologicalSNNAssistant(
            root=NEW_TREE, checkpoint_path=OLD_CKPT, workers=1, cpu_threads=6, seed=42)
    else:
        assistant = ziwago_assistant.ZiwagoBiologicalSNNAssistant(
            root=NEW_TREE, checkpoint_path=args.checkpoint, workers=1, cpu_threads=6, seed=42)
    load_seconds = time.perf_counter() - started
    print(json.dumps({"stage": "loaded", "load_seconds": round(load_seconds, 1),
                      "checkpoint": str(args.checkpoint)}, ensure_ascii=False), flush=True)

    total = 0.0
    for index, row in enumerate(rows):
        t0 = time.perf_counter()
        try:
            answer = assistant.chat(row["prompt"], max_tokens=48)
            text = str(answer.get("pure_weight_generated_response", ""))[:160]
            err = ""
        except Exception as exc:                        # noqa: BLE001
            text = ""
            err = f"{type(exc).__name__}: {exc}"
        seconds = time.perf_counter() - t0
        total += seconds
        print(json.dumps({"stage": "generation", "index": index, "seconds": round(seconds, 1),
                          "prompt": row["prompt"][:90], "answer": text, "error": err},
                         ensure_ascii=False), flush=True)

    print(json.dumps({"stage": "summary", "questions": len(rows),
                      "total_seconds": round(total, 1),
                      "mean_seconds": round(total / max(1, len(rows)), 1),
                      "load_seconds": round(load_seconds, 1)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
