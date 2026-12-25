"""Единый CLI Цифрового организма Ziwago: `python -m docs.archive.connectome <command>`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

from docs.archive.connectome.bpe_trainer import train_bpe_tokenizer
from docs.archive.connectome.config import ChemModulation, make_preset
from docs.archive.connectome.corpus import GPT2Codec, prepare_corpus
from docs.archive.connectome.model import SpikingConnectome
from docs.archive.connectome.probes import probe_sleep_stress, run_all_probes
from docs.archive.connectome.trainer import pretrain_connectome


def _load_model(path: str | Path, device: str = "cpu", *, codec: GPT2Codec) -> SpikingConnectome:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("tokenizer_sha256") != codec.sha256:
        raise ValueError("Incompatible or missing tokenizer fingerprint. Use the original --tokenizer-dir.")
    return SpikingConnectome.from_checkpoint(ckpt, map_location=device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m docs.archive.connectome", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tok = sub.add_parser("train-tokenizer", help="Обучить собственный двуязычный EN+RU BPE-словарь")
    p_tok.add_argument("--out", required=True)
    p_tok.add_argument("--vocab-size", type=int, default=16384)
    p_tok.add_argument("--ru-repeat", type=int, default=2)

    p_prep = sub.add_parser("prepare", help="Собрать бинарные uint16 шарды (EN / EN+RU)")
    p_prep.add_argument("--corpus", choices=("tinystories", "oasst2_en_ru", "oasst2_full_ru", "enru_balanced", "dolly", "en_ru_mix", "enru_large", "enru_chat", "enru_clean_v2", "enru_chat_v2", "enru_clean_v3", "enru_chat_v3"), required=True)
    p_prep.add_argument("--out", required=True)
    p_prep.add_argument("--tokenizer-dir", default=None)
    p_prep.add_argument("--max-train-tokens", type=int, default=10_000_000)
    p_prep.add_argument("--max-val-tokens", type=int, default=500_000)

    p_pre = sub.add_parser("pretrain", help="Сформировать Единый спайковый коннектом (Mode A, GPU)")
    p_pre.add_argument("--data", required=True)
    p_pre.add_argument("--out", required=True)
    p_pre.add_argument("--preset", choices=("micro", "small", "base", "large"), default="base")
    p_pre.add_argument("--steps", type=int, default=1200)
    p_pre.add_argument("--batch-size", type=int, default=12)
    p_pre.add_argument("--grad-accum", type=int, default=2)
    p_pre.add_argument("--seq-len", type=int, default=128)
    p_pre.add_argument("--lr", type=float, default=8e-4)
    p_pre.add_argument("--eval-every", type=int, default=200)
    p_pre.add_argument("--spike-sparsity", type=float, default=0.01)
    p_pre.add_argument("--chem-augment", action="store_true", help="Обучение с аугментацией ChemModulation (ACh/NE/ATP/Ado)")
    p_pre.add_argument("--device", default="cuda")
    p_pre.add_argument("--no-bf16", action="store_true")
    p_pre.add_argument("--seed", type=int, default=42)
    p_pre.add_argument("--sample-prompt", default="Once upon a time")
    p_pre.add_argument("--eval-prompt", action="append", default=None, help="Можно указать несколько (например EN и RU)")
    p_pre.add_argument("--resume", default=None)
    p_pre.add_argument("--migrate-spike-only", action="store_true", help="Fit sensory synapses on train spikes when loading a legacy base")
    p_pre.add_argument("--restart-state", help="Restore an interrupted training schedule from a .train file, writing to a fresh --out")
    p_pre.add_argument("--cuda-fraction", type=float, default=None)
    p_pre.add_argument("--window-offset", type=int, help="Offset in shuffled training windows for old weights without a saved cursor")

    p_chat = sub.add_parser("chat", help="Свободная генерация через живой поток Mode B")
    p_chat.add_argument("--checkpoint", required=True)
    p_chat.add_argument("--prompt", required=True)
    p_chat.add_argument("--max-tokens", type=int, default=80)
    p_chat.add_argument("--temperature", type=float, default=0.7)
    p_chat.add_argument("--top-k", type=int, default=30)
    p_chat.add_argument("--ach", type=float, default=0.7)
    p_chat.add_argument("--ne", type=float, default=0.3)
    p_chat.add_argument("--ht", type=float, default=0.3)
    p_chat.add_argument("--deliberate", action="store_true")
    p_chat.add_argument("--evolve-metabolism", action="store_true", help="Carry ATP/Ado from each token to the next")
    p_chat.add_argument("--adaptive-ne", action="store_true", help="Adaptive tonic LC-NE driven by predictive entropy EMA")
    p_chat.add_argument("--use-ca3", action="store_true")
    p_chat.add_argument("--tokenizer-dir", default=None)
    p_chat.add_argument("--device", default="cpu")

    p_live = sub.add_parser("live", help="Живой шаг: обучение факту без BPTT + сон + ответ")
    p_live.add_argument("--checkpoint", required=True)
    p_live.add_argument("--save", default=None)
    p_live.add_argument("--fact", required=True)
    p_live.add_argument("--question", required=True)
    p_live.add_argument("--sleep", action="store_true")
    p_live.add_argument("--cortex-only", action="store_true", help="Reload without DG, CA3 and sparse motor changes before answering and saving")
    p_live.add_argument("--lr", type=float, default=0.12)
    p_live.add_argument("--evolve-metabolism", action="store_true", help="Update ATP/Ado on every encoding and recall step")
    p_live.add_argument("--paired-replay", action="store_true", help="Observe a second physiology trajectory for the same cortical trace")
    p_live.add_argument("--cortical-rank", type=int, help="Increase the SWS synapse budget without erasing learned directions")
    p_live.add_argument("--tokenizer-dir", default=None)
    p_live.add_argument("--device", default="cpu")

    p_probe = sub.add_parser("probe", help="Запустить 5 анти-театральных проверок")
    p_probe.add_argument("--checkpoint", required=True)
    p_probe.add_argument("--tokenizer-dir", default=None)
    p_probe.add_argument("--device", default="cpu")

    p_sbench = sub.add_parser("sleep-bench", help="Стресс-тест сна vs wake_only на 50+ фактах с помехами")
    p_sbench.add_argument("--checkpoint", required=True)
    p_sbench.add_argument("--facts", type=int, default=50)
    p_sbench.add_argument("--noise", type=int, default=30)
    p_sbench.add_argument("--tokenizer-dir", default=None)
    p_sbench.add_argument("--device", default="cpu")

    p_insp = sub.add_parser("inspect", help="Показать граф-манифест и историю обучения коннектома")
    p_insp.add_argument("--checkpoint", required=True)

    args = parser.parse_args(argv)

    if args.cmd == "train-tokenizer":
        meta = train_bpe_tokenizer(args.out, vocab_size=args.vocab_size, ru_repeat=args.ru_repeat)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "prepare":
        manifest = prepare_corpus(
            args.corpus, args.out,
            tokenizer_dir=args.tokenizer_dir,
            max_train_tokens=args.max_train_tokens,
            max_val_tokens=args.max_val_tokens,
        )
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "pretrain":
        cfg = make_preset(args.preset, max_seq_len=max(128, args.seq_len))
        pretrain_connectome(
            args.data, args.out, cfg=cfg,
            steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
            seq_len=args.seq_len, lr=args.lr, eval_every=args.eval_every,
            spike_sparsity_weight=args.spike_sparsity,
            chem_augment=args.chem_augment,
            device_name=args.device, use_bf16=not args.no_bf16,
            seed=args.seed, sample_prompt=args.sample_prompt,
            eval_prompts=args.eval_prompt,
            resume_from=args.resume,
            migrate_spike_only=args.migrate_spike_only,
            restart_state=args.restart_state,
            cuda_fraction=args.cuda_fraction,
            window_offset=args.window_offset,
        )
        return 0

    tok_dir = getattr(args, "tokenizer_dir", None)
    codec = GPT2Codec(tokenizer_dir=tok_dir) if tok_dir else GPT2Codec()

    if args.cmd == "chat":
        model = _load_model(args.checkpoint, args.device, codec=codec)
        model.eval()
        chem = ChemModulation(ach=args.ach, ne=args.ne, ht=args.ht)
        ids, meta = model.generate_live(
            codec.encode(args.prompt), max_new_tokens=args.max_tokens,
            temperature=args.temperature, top_k=args.top_k,
            chem=chem, use_ca3=args.use_ca3, allow_deliberation=args.deliberate,
            update_physiology=args.evolve_metabolism, adaptive_ne=args.adaptive_ne,
        )
        print(json.dumps({"prompt": args.prompt, "reply": codec.decode(ids), **meta}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "live":
        model = _load_model(args.checkpoint, args.device, codec=codec)
        model.eval()
        if args.cortical_rank is not None:
            model.reserve_cortical_rank(args.cortical_rank)
        teach = model.teach_episode_live(
            codec.encode(args.question), codec.encode(args.fact),
            text=args.question, answer_text=args.fact, lr=args.lr,
            paired_replay=args.paired_replay,
            update_physiology=args.evolve_metabolism,
        )
        sleep_rep = None
        if args.sleep:
            sleep_rep = model.sleep_consolidate(codec.encode, current_ado=max(0.25, teach["final_ado"]))
        if args.cortex_only:
            model = SpikingConnectome.from_checkpoint(
                model.export_checkpoint(codec.sha256, cortex_only=True), args.device,
            ).eval()
        ids, meta = model.generate_live(
            codec.encode(args.question), max_new_tokens=40, temperature=0.0, use_ca3=True,
            update_physiology=args.evolve_metabolism,
        )
        if args.save:
            with Path(args.save).open("xb") as out:
                torch.save(model.export_checkpoint(codec.sha256), out)
        print(json.dumps({
            "question": args.question,
            "reply": codec.decode(ids),
            "teach": teach,
            "sleep": sleep_rep,
            "cortex_only": args.cortex_only,
            **meta,
        }, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "probe":
        model = _load_model(args.checkpoint, args.device, codec=codec)
        res = run_all_probes(model, codec)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["all_passed"] else 1

    if args.cmd == "sleep-bench":
        model = _load_model(args.checkpoint, args.device, codec=codec)
        res = probe_sleep_stress(model, codec, n_facts=args.facts, n_noise=args.noise)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "inspect":
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        print(json.dumps({
            "format": ckpt.get("format"),
            "topology_manifest": ckpt.get("topology_manifest"),
            "ca3_episodes": len(ckpt.get("ca3", {}).get("episodes", [])),
            "online_plastic_tokens": len(ckpt.get("online_token_deltas", {})),
            "sleep_stats": ckpt.get("sleep_stats"),
            "metrics_tail": ckpt.get("metrics_history", [])[-3:],
        }, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
