"""Learn two new scene realizations from paired BPE only, then read the unmodified questions."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
import sys
import json
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def parallel():
    # Teaching events only. Both paired renderings move the same variable spans.
    import re
    rows=voice.read((Path(__file__).resolve().parents[2] / "tools" / "voice_role_parallel.json"))
    morning=[]
    bare=[]
    for i,r in enumerate(rows):
        a,b=re.fullmatch(r"Today (\w+) gave (\w+) a book\.",r["event"]).groups()
        noun=("book","gift","letter")[i%3]
        reference=f"{a} gave {b} a {noun}."
        morning.append(("Today "+reference,f"This morning {a} handed a {noun} to {b}."))
        bare.append((reference,f"{a} gave a {noun} to {b}."))
    return morning,bare


def cases():
    # Explicit labels are scored after generation. No template or label enters the runner's forward.
    return [
        ("Today Alice gave Carol a ticket. Who gave the ticket?", "Alice."),
        ("Today Alice gave Carol a ticket. Who got the ticket?", "Carol."),
        ("This morning Alice handed a ticket to Carol. Who gave the ticket?", "Alice."),
        ("This morning Alice handed a ticket to Carol. Who got the ticket?", "Carol."),
        ("David gave a ring to Bob. Who received the ring?", "Bob."),
        ("David gave a ring to Bob. Who handed over the ring?", "David."),
        ("This morning Bob handed a card to David. Who handed over the card?", "Bob."),
        ("Carol gave a lamp to Alice. Who got the lamp?", "Alice."),
        ("Bob gave a card to David. Who gave the card?", "Bob."),
        ("This morning Carol handed a lamp to Alice. Who received the lamp?", "Alice."),
        ("This morning Bob handed a card to David. Who got the card?", "David."),
        ("Carol gave a lamp to Alice. Who gave the lamp?", "Carol."),
        ("Bob gave a card to David. Who received the card?", "David."),
        ("This morning Carol handed a lamp to Alice. Who handed over the lamp?", "Carol."),
        ("Yesterday Carol received a hat from Alice. Who gave the hat?", "Alice."),
        ("Today Bob received a hat from David. Who got the hat?", "Bob."),
    ]


def main(folder,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language import query_preparation as qp
    from ziwago.cognition.language.role_alignment import fit_span_alignment, transport_event
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    profile=torch.load(folder/f"ac_bd{n}.pt",map_location="cpu",weights_only=True)
    cfg=profile["cfg"]
    phase=profile["phase_map"]
    require("alignment" in phase and "span_maps" not in phase and n==cfg["seed"],"Wrong source")
    core=voice.build(cfg)
    voice.restore(core,profile,"native")
    start=marker(core)
    encode=core.encode_text
    maps=[]
    for examples in parallel():
        sequences=[(encode(a),encode(b)) for a,b in examples]
        mapping=fit_span_alignment(sequences)
        require(all(transport_event(b,[mapping],alignment=phase["alignment"])==a
                    for a,b in sequences),"Inconsistent teaching map")
        maps.append(mapping)
    candidate=dict(profile,phase_map=qp.validate_phase_map(dict(phase,span_maps=maps)))
    require(all(transport_event(encode(b),maps,alignment=phase["alignment"])==encode(a)
                for examples in parallel() for a,b in examples),"Overlapping teaching maps")
    with (folder/f"forms{n}.pt").open("xb") as file:
        torch.save(candidate,file)
    deployed=torch.load(folder/f"forms{n}.pt",map_location="cpu",weights_only=True)
    voice.record(stage="spec",seed=n,config=cfg,ids=profile["ids"],maps=maps,parent=start,
                 active=torch.where(phase["rms"]>0)[0].tolist(),projector=voice.fingerprint(profile["W"]))
    old=qp.prepare_ordered_residual_input
    taps=[]
    def intercept(*args,**kwargs):
        raw,rec=old(*args,**kwargs)
        orig=rec["prompt_ids"]
        moved=rec["sensory_ids"]
        offset=int(rec["phase_shift"])
        active=[i+offset for i in torch.where(phase["rms"]>0)[0].tolist()]
        taps.append(dict(original=orig,moved=moved,ordered=voice.fingerprint(raw),offset=offset,
                         observed=[moved[i] if 0<=i<len(moved) else None for i in active]))
        return raw,rec
    asks=[json.loads(l) for l in (folder/f"ask{n}.log").read_text(encoding="utf-8").splitlines()
          if l.startswith("{") and json.loads(l).get("stage")=="free"]
    require(len(asks)==6,"Missing original CLI run")
    for arm,p in (("before",profile),("after",deployed)):
        voice.restore(core,p,"native")
        with core.evaluation_context(),patch.object(qp,"prepare_ordered_residual_input",intercept):
            require(marker(core)==start,"Initial state changed")
            for j,(text,expected) in enumerate(cases()):
                taps.clear()
                response=voice.generate(core,text,cfg,8,continuous=True)
                tap,=taps
                require(tap["original"]==encode(text),"Changed question")
                if arm=="before" and j<len(asks):
                    require(all(asks[j][k]==response[k] for k in ("prompt","ids","spikes","ticks","poles")),
                            "CLI trajectory drift")
                gold=encode(expected)+[core.eos_token_id]
                voice.record(stage="free",arm=arm,index=j,trace=tap,expected=expected,
                             exact=response["ids"]==gold,target=gold[0],**response)
        require(marker(core)==start and voice.frozen(core)==profile["frozen"]
                and torch.equal(core.spiking_language_loop.w_projector,profile["W"])
                and all(torch.equal(getattr(core.dendritic_plateau_readout,k),profile["memory"][k])
                        for k in voice.BANK),"Physical or weight drift")
    voice.record(stage="checked",seed=n,parent=start)


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
