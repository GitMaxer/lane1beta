"""Cross the direction of a fact, wording and question at one pre-prompt state."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active_eval import rollout
from voice_focus_bench import EVENTS
from voice_partner_length import views
from voice_selective_fit import read
from rescore_population_credit import require
from probe_voice_role_fork import marker


def cases():
    for event,(a,b,thing,when,_) in enumerate(EVENTS):
        for direction,(src,dst) in enumerate(((a,b),(b,a))):
            for passive in (False,True):
                for side,(prompt,_) in enumerate(views(src,dst,thing,when,passive)):
                    yield (event,direction,int(passive),side),prompt


def run(d,n):
    import torch
    import numpy as np
    from ziwago.cognition.language import query_preparation as sensory
    from ziwago.cognition.language.event_focus import focus_product
    np.random.seed(n)
    data = read(d,"shared",n)
    cfg = data["cfg"]
    core = voice.build(cfg)
    voice.restore(core,data,"native")
    start = marker(core)
    loop = core.spiking_language_loop
    real = sensory.finish_ordered_residual
    probes = []
    def monitor(organism,native,raw,report):
        q, details = real(organism,native,raw,report)
        probes.append(dict(native=native.clone(), ordered=raw.clone(), query=q.clone(),
                           sensory=list(report["sensory_ids"]), shift=report["phase_shift"]))
        return q, details
    events = []
    voice.record(stage="spec", seed=n, parent=start, ids=data["ids"], budget=1,
                 projector=voice.fingerprint(data["W"]))
    for key,prompt in cases():
        with core.evaluation_context(), patch.object(sensory,"finish_ordered_residual",monitor):
            require(marker(core)==start,"Contaminated fork")
            response,steps = rollout(core,cfg,prompt,1)
            step, = steps
            row, = probes
            probes.clear()
            x = step["x"]
            if step["active"]:
                require(torch.equal(focus_product(x[:64],loop.role_basis),x[384:512]),
                        "Unmatched onset code")
            row.update(key=key,prompt=prompt,active=step["active"],x=x,raster=step["raster"],
                       words=response["ids"],ticks=step["ticks"],scores=step["scores"])
            events.append(row)
        require(marker(core)==start and not loop.partner_trace.count_nonzero(),"Branch drift")
        voice.record(stage="onset",seed=n,key=key,prompt=prompt,active=row["active"],ids=row["words"],
                     shift=row["shift"],raster=row["raster"],ticks=row["ticks"],
                     signature=voice.fingerprint(row["ordered"],row["native"],row["query"],x))
    require(torch.equal(loop.w_projector,data["W"]) and voice.frozen(core)==data["frozen"]
            and all(torch.equal(getattr(core.dendritic_plateau_readout,k),data["memory"][k])
                    for k in voice.BANK),"Changed parent")
    with (d/f"fork{n}.pt").open("xb") as file:
        torch.save(events,file)
    voice.record(stage="checked",seed=n,observations=len(events),parent=marker(core))


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    run(Path(sys.argv[1]),int(sys.argv[2]))
