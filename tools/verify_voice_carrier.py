"""Audit the new carrier and its dependence on the identity of positive FF senders."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_population_credit import load, require, select


def main(folder,n):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import torch.nn.functional as F
    from ziwago.cognition.language.cell_binding import bind_contacts,source_mass
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    from ziwago.cognition.language.local_projector import LocalProjector
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    old=torch.load(folder.parent/"voice_dynamic_binding"/f"bound{n}.pt",map_location="cpu",weights_only=True)
    fitted=torch.load(folder/f"repeatability{n}.pt",map_location="cpu",weights_only=True)
    goal=fitted["zone"]["W"]
    path=folder/f"frames{n}"
    layout=torch.load(path/"layout.pt",map_location="cpu",weights_only=True)
    obs=select(load(folder,f"record{n}"),"onset")
    require(len(obs)==96,"Missing frames")
    learner_loop=SimpleNamespace(token_ids=old["ids"],d_features=516,w_projector=torch.empty_like(goal),
                                 last_spike_nonzero=True)
    learner=LocalProjector.resume(learner_loop,old["statistics"])
    cold=[]
    for r in obs:
        packet=torch.load(path/(r["tag"]+".pt"),map_location="cpu",weights_only=True)
        frames=[SimpleNamespace(**v) for v in packet["frames"]]
        for f in frames:
            reconstructed=source_mass(f.spikes_by_zone[:,0],layout["targets"],layout["weights"],
                                      f.mesh_activity[0],f.mesh_final_source[0])
            torch.testing.assert_close(reconstructed,f.cell_source_mass,atol=0,rtol=0)
        cell=bind_contacts(frames)
        torch.testing.assert_close(cell,packet["cell"],atol=0,rtol=0)
        code=bind_contacts(frames,control="zone")
        # Set the strength of every admitted direct FF sender to one. Then
        # remove direct selectivity entirely while preserving the original
        # final Mesh winner mass and event gate from the source frames.
        for f in frames:
            f.cell_contacts={z:(idx,F.normalize(val,dim=1)) for z,(idx,val) in f.cell_contacts.items()}
        uniform=bind_contacts(frames,control="zone")
        total=code.new_zeros(128)
        for f in frames:
            ff=F.normalize(f.zone_afferents[:,0],dim=1)
            total+=f.cell_source_mass.sum(1)@torch.cat((ff.clamp_min(0),(-ff).clamp_min(0)),1)
        all_senders=F.normalize(total,dim=0)
        x=packet["x"]
        require(voice.fingerprint(x)==r["feature"],"Feature drift")
        if r["tag"].startswith("cold_"):
            cold.append((x,code,r["target"]))
        def logits(t):
            v=x.clone()
            v[384:512]=t
            return (v@goal).tolist()
        voice.record(stage="check",tag=r["tag"],target=r["target"],ticks=len(frames),
                     exact=logits(code),equal=logits(uniform),all_senders=logits(all_senders),
                     magnitude_l2=float((code-uniform).norm()),gate_l2=float((code-all_senders).norm()))
    require(len(cold)==16,"Need all verified training onsets")
    learner.retract(torch.stack([x for x,c,t in cold]),[t for x,c,t in cold])
    for x,c,t in cold:
        learner_loop.last_features=x.clone()
        learner_loop.last_features[384:512]=c
        require(learner.observe(learner_loop,t),"Missing teacher state")
    learner.commit(learner_loop)
    require(torch.equal(learner_loop.w_projector,goal),"Different lab control W")
    profile=dict(old,architecture_id=CoincidenceLanguageLoop.CELL_CARRIER,
                 cfg=dict(old["cfg"],onset_code="cell-carrier"),statistics=learner.state_dict(),W=goal)
    with (folder/f"carrier{n}.pt").open("xb") as file:
        torch.save(profile,file)
    voice.record(stage="checked",seed=n,ids=old["ids"],W=voice.fingerprint(goal))


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
