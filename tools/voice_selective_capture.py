"""Take independent verified reference decisions without an update."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active import collect
from voice_selective_data import references
from probe_voice_role_fork import marker
from rescore_population_credit import load,require,select


def main(d,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.experience import ActiveExperience
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    np.random.seed(n)
    old=d.parent/"voice_active_experience"
    p=torch.load(old/f"repair{n}.pt",map_location="cpu",weights_only=True)
    spec,=select(load(old,f"explore{n}"),"commit",arm="repair")
    require(p["cfg"]["seed"]==n and voice.fingerprint(p["W"])==spec["projector"],"Wrong parent")
    core=voice.build(p["cfg"])
    voice.restore(core,p,"native")
    start=marker(core)
    diary=ActiveExperience.from_state(p["experience"])
    voice.record(stage="spec",seed=n,ids=p["ids"],cfg=p["cfg"],source=spec["projector"],parent=start)
    events=collect(core,p["cfg"],"anchors",d,n,examples=references())
    for item in events:
        require(not diary.contains(item["uid"]) and not diary.unobserved([item["pair"]]),
                "Anchor needs a fresh verified view of an existing relation")
    require(marker(core)==start and torch.equal(p["W"],core.spiking_language_loop.w_projector)
            and voice.frozen(core)==p["frozen"] and all(
            torch.equal(getattr(core.dendritic_plateau_readout,k),p["memory"][k]) for k in voice.BANK),
            "Parent drift")
    voice.record(stage="checked",seed=n,pairs=len(events),complete=sum(all(e["observed"]) for e in events))


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
