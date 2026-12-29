"""One tiny native tick-path null control; fixture encoder is a stand-in.

No checkpoint, native GPT-2 assets, learning, collision study or retention test.
"""
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools" / "probes"))
from test_v19_spiking_language import tiny_core
from amnl_lexicon import Lexicon
from amnl_flat_shadow import FlatShadow


def test_same_input_reaches_tiny_flat_ticks():
    torch.set_num_threads(1)
    text = "What neurons"
    lex = Lexicon()
    lex.add(list(b"What"))
    records = []
    for arm in ("direct", "amnl_shadow"):
        random.seed(19)
        torch.manual_seed(19)
        core = tiny_core()
        core.life.cfg.ticks_per_token = 1
        ids = (core.encode_text(text) if arm == "direct" else
               FlatShadow(core, lex, native_tokenizer_sha256=core.tokenizer_sha256)
               .encode(text.encode()).native_ids)
        start = int(core.chemistry.tick)
        frames = []
        inputs = []
        for token_id in ids:
            v = core.get_vec64(token_id)
            inputs.append(v)
            out = core.life.present(core, v, plastic_override=False,
                                    hippocampal_learning_override=False)
            frames.append(len(out.zone_event_frames))
        records.append(dict(arm=arm, ids=tuple(ids), ticks=int(core.chemistry.tick)-start,
                            frames=frames, inputs=inputs))
    a, b = records
    assert a["ids"] == b["ids"] and len(a["ids"]) > 0
    assert a["ticks"] == b["ticks"] and a["ticks"] > 0
    assert a["frames"] == b["frames"]
    assert all(torch.equal(x, y) for x, y in zip(a["inputs"], b["inputs"]))
    print("tiny Flat null control:", {k: v for k, v in a.items() if k != "inputs"},
          {k: v for k, v in b.items() if k != "inputs"})
