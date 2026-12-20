"""Directional loss of information at the sensory phase map, measured pre and post Mesh."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from voice_active_eval import rollout
from voice_selective_fit import read
from voice_relation_axis import active_bank
from rescore_population_credit import load,require,select
from probe_voice_role_fork import marker


def study(d,n):
    old=d.parent/"voice_partner_trace"
    episodes=active_bank(d.parent/"voice_selective_memory",n)
    for job,stem in (("grow","events_native"),("teach","events_native_send")):
        data=read(old,stem,n)
        indices=select(load(old,job+str(n)),"support")[0]["matched"]
        episodes.extend(data[i] for i in indices)
    return episodes


def contrasts():
    # The answer target is deliberately absent. All views ask about the recipient.
    for field,phrase in (("reference","Today John sent Tom a ring."),
                         ("action","Today John gave Tom a ring."),
                         ("time","Yesterday John sent Tom a ring."),
                         ("object","Today John sent Tom a card."),
                         ("voice","Today Tom was sent a ring by John.")):
        yield field,phrase+" Who received the "+("card" if field=="object" else "ring")+"?"


def run(d,n):
    import torch
    import numpy as np
    from ziwago.cognition.language.phase_novelty import reopen_sites
    from ziwago.cognition.language import query_preparation as sensory
    np.random.seed(n)
    data=read(d,"axis",n)
    core=voice.build(data["cfg"])
    voice.restore(core,data,"native")
    start=marker(core)
    episodes=study(d,n)
    receipts={uid for uid,_,ok,flags in data["experience"]["receipts"] if ok and all(flags)}
    require({e["uid"] for e in episodes}==receipts and len(episodes)==len(receipts),"Wrong input bank")
    prompts=[prompt for ep in episodes for prompt,_ in ep["views"]]
    require(not set(prompts).intersection(dict(contrasts()).values()),"Seen probe")
    old=core.voice_phase_map
    proposal,coverage=reopen_sites(core,old,prompts)
    active=old["rms"].nonzero().flatten().tolist()
    voice.record(stage="spec",seed=n,parent=start,prior_sites=active,**coverage)
    samples={}
    original=sensory.finish_ordered_residual
    probes=[]
    def monitor(organism,native,raw,report):
        q,details=original(organism,native,raw,report)
        probes.append(dict(native=native.clone(), ordered=raw.clone(), query=q.clone(),
                           sensory=list(report["sensory_ids"]), shift=report["phase_shift"]))
        return q, details
    try:
        for label,phase in (("old",old),("reopen",proposal)):
            core.voice_phase_map=phase
            current={}
            for field,prompt in contrasts():
                with core.evaluation_context(),patch.object(sensory,"finish_ordered_residual",monitor):
                    require(marker(core)==start,"Initial state changed")
                    response,steps=rollout(core,data["cfg"],prompt,1)
                    step,=steps
                    row,=probes
                    probes.clear()
                    row.update(prompt=prompt,first=response["ids"],raster=step["raster"],ticks=step["ticks"],
                               afferent=step["x"][:64],feature=step["x"],active=step["active"])
                    current[field]=row
                require(marker(core)==start,"Branch drift")
                ref=current["reference"]
                voice.record(stage="contrast",arm=label,field=field,seed=n,query=prompt,
                             first=row["first"],active=row["active"],shift=row["shift"],
                             same_raster=ref["raster"]==row["raster"],distances={
                                 k:float((ref[k]-row[k]).norm()) for k in
                                 ("native","ordered","query","afferent","feature")})
            samples[label]=current
    finally:
        core.voice_phase_map=old
    for field in samples["old"]:
        require(torch.equal(samples["old"][field]["native"],samples["reopen"][field]["native"]),
                "Changed native context")
    require(marker(core)==start and voice.frozen(core)==data["frozen"] and
            torch.equal(core.spiking_language_loop.w_projector,data["W"]),"Parent changed")
    with (d/f"novelty{n}.pt").open("xb") as file:
        torch.save(dict(samples=samples,proposal=proposal),file)
    voice.record(stage="checked",seed=n,parent=start)


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    run(Path(sys.argv[1]),int(sys.argv[2]))
