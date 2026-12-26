"""Fit one constrained laboratory projector on exactly the original expansion."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
import sys
sys.path.insert(0,str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from rescore_population_credit import load,require,select


def main(folder):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    from ziwago.cognition.language.local_projector import preserve_contrasts
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for n in (42,43):
        def read(name):
            return torch.load(folder/f"{name}{n}.pt",map_location="cpu",weights_only=True)
        prior=read("repair")
        full=read("links")
        growth=load(folder,f"grow{n}")
        k=len(prior["ids"])
        require(select(growth,"extend")[0]["source"]==voice.fingerprint(prior["W"]) and
                select(growth,"commit",arm="links")[0]["projector"]==voice.fingerprint(full["W"])
                and full["ids"][:k]==prior["ids"] and prior["frozen"]==full["frozen"],
                "Unmatched vocabulary extension")
        w=preserve_contrasts(prior["W"],full["W"])
        delta=w[:,:k].double()-prior["W"].double()
        require(torch.equal(w[:,k:],full["W"][:,k:]),"Changed new token columns")
        # No unconstrained resume on a profile with a constrained optimum.
        dst={key:value for key,value in full.items() if key!="statistics"}
        dst["W"]=w
        dst["constraint"]="old_column_differences_v1"
        with (folder/f"protected{n}.pt").open("xb") as f:
            torch.save(dst,f)
        require(torch.equal(read("protected")["W"],w),"Save failure")
        voice.record(stage="commit",seed=n,source=voice.fingerprint(full["W"]),
                     parent=voice.fingerprint(prior["W"]),projector=voice.fingerprint(w),
                     old_ids=prior["ids"],ids=full["ids"],max_contrast_error=float(
                         (delta.amax(dim=1)-delta.amin(dim=1)).max()),
                     support=full["statistics"]["counts"].tolist())
    voice.record(stage="checked",seeds=[42,43])


if __name__=="__main__":
    main(Path(sys.argv[1]))
