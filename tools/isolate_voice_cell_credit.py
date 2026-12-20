"""What fraction of the apparent effect requires moving old sensory rows of W?"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from rescore_population_credit import load, require, select
from analyze_voice_cells import measure


def restricted(old, stats):
    """Minimize the unchanged objective, conditional on all non-population rows."""
    import torch
    gram=stats["gram"].clone()
    gram.diagonal().add_(stats["ridge"])
    cross=stats["cross"]
    centered=cross-cross.mean(1,keepdim=True)
    sl=slice(384,512)
    fixed=old.double().clone()
    fixed[sl]=0
    residual=centered[sl]-gram[sl]@fixed
    w=old.clone()
    w[sl]=torch.cholesky_solve(residual,torch.linalg.cholesky(gram[sl,sl])).to(old)
    require(torch.equal(w[:384],old[:384]) and torch.equal(w[512:],old[512:]),"Leaked row update")
    torch.testing.assert_close(gram[sl]@w.double(),centered[sl],rtol=1.e-5,atol=1.e-6)
    return w


def main(folder,n):
    voice.verify_limiter()
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    old=torch.load(folder.parent/"voice_dynamic_binding"/f"bound{n}.pt",map_location="cpu",weights_only=True)
    data=torch.load(folder/f"cell{n}.pt",map_location="cpu",weights_only=True)
    torch.testing.assert_close(restricted(old["W"],old["statistics"]),old["W"],atol=1e-6,rtol=1e-5)
    w=restricted(old["W"],data["statistics"])
    with (folder/f"restricted{n}.pt").open("xb") as file:
        # Evaluation only. The unconstrained training statistics are not
        # a resume contract for this constrained projection.
        torch.save({k:(w if k=="W" else v) for k,v in data.items() if k!="statistics"},file)
    change=data["W"]-old["W"]
    voice.record(stage="updates",seed=n,restricted=float((w-old["W"]).norm()),
                 full=float(change.norm()),per_block=[float(c.norm()) for c in
                 change.split((64,64,256,128,4))],population_energy=float(
                 change[384:512].double().square().sum()/change.double().square().sum()))
    log=load(folder,f"record{n}")
    primary=["source_"+r["key"] for r in select(log,"paired")]
    alt=[s.replace("source_","donor_") for s in primary]
    entries={}
    for r in select(log,"onset"):
        k=r["tag"]
        if k not in primary and k not in alt:
            continue
        sample=torch.load(folder/f"frames{n}"/f"{k}.pt",map_location="cpu",weights_only=True)
        require(voice.fingerprint(sample["x"])==r["feature"], "Feature drift")
        entries[k]=dict(x=sample["x"],cell=sample["cell"],target=r["target"])
    require(len(entries)==64 and len(primary)==32, "Unpaired branches")
    code={k:s["cell"] for k,s in entries.items()}
    zero={k:torch.zeros_like(v) for k,v in code.items()}
    for label,weights in (("restricted",w),("old",old["W"]),("full",data["W"])):
        measure(label,weights,code,entries,primary,alt,data["ids"])
        measure(label+"_removed",weights,zero,entries,primary,alt,data["ids"])
    voice.record(stage="checked",seed=n,ids=data["ids"],projector=voice.fingerprint(w))


if __name__=="__main__":
    main(Path(sys.argv[1]),int(sys.argv[2]))
