#!/usr/bin/env python3
"""A/B генерации: дорогой нейро-луч против дешёвого одиночного луча.

Замер 16.11: на восстановленном кандидате вопрос стоит 266–433 с, потому что
`pure_neural_generate_response` уходит в `_synthesize_neural_beam_search`
(beam_width=3, branch_factor=3) со СНИМКОМ состояния коры на каждую ветвь
на каждый токен. Старая линия (Ziwago-main8, v14/v16) луча поиска не имела
вовсе — только `_synthesize_single_beam_from_weights_only`, и это стоило
~1.7 с на вопрос.

Здесь обе ветки на одном и том же кандидате и одном и том же вопросе.

Запуск:
  python tools\\probes\\generation_path_ab.py --checkpoint <путь> --prompt "..."
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                         # noqa: E402


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                    # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", default="Who managed the Destiny's Child group?")
    parser.add_argument("--max-tokens", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(6)

    from ziwago_assistant import ZiwagoBiologicalSNNAssistant
    started = time.perf_counter()
    assistant = ZiwagoBiologicalSNNAssistant(root=ROOT, checkpoint_path=args.checkpoint,
                                            workers=1, cpu_threads=6, seed=20261116,
                                            runtime_version=20)
    core = assistant.organism
    readout = core.dendritic_plateau_readout
    print(json.dumps({"stage": "loaded", "seconds": round(time.perf_counter() - started, 1),
                      "active_vocab": len(readout.col_to_tok)}, ensure_ascii=False), flush=True)

    max_tokens = args.max_tokens or int(readout.max_pos)
    prompt_ids = core.encode_text(args.prompt)

    # --- Дешёвый путь: одиночный луч (как в старой линии) ---
    t0 = time.perf_counter()
    with core.evaluation_context():
        q_vec = core.compute_stimulus_vec64(prompt_ids)
        core._prepare_language_sequence(q_vec)
        ids, _, _ = core._synthesize_single_beam_from_weights_only(
            q_vec, q_vec, (0, 0), max_tokens=max_tokens, use_ngrams=False)
        single_text = core.decode_tokens(ids).strip()
    single_seconds = time.perf_counter() - t0
    print(json.dumps({"stage": "single_beam", "seconds": round(single_seconds, 2),
                      "tokens": len(ids), "answer": single_text[:400]}, ensure_ascii=False), flush=True)

    # --- Проверка заземления: проходит ли ответ политику ---
    grounded = assistant.genesis.authority.ground(args.prompt, single_text)
    print(json.dumps({"stage": "grounding", "grounded": bool(grounded.get("grounded")),
                      "reasons": grounded.get("reasons"),
                      "closure": grounded.get("semantic_closure_score")},
                     ensure_ascii=False), flush=True)

    print(json.dumps({"stage": "summary", "prompt": args.prompt,
                      "single_beam_seconds": round(single_seconds, 2),
                      "single_beam_answer": single_text[:400]}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
