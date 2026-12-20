"""Proof-by-replay on frozen consistent profiles. Requires limited_run.py."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from replay_voice_roles import packets, feature, view
from voice_address_bounds import audit


def main(base):
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    import numpy as np
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for stem in ("cross","replica"):
        folder=base/(stem+"_frames")
        data=torch.load(base/(stem+".pt"),map_location="cpu",weights_only=True)
        rows=[json.loads(l) for l in (base/(stem+".log")).read_text(encoding="utf-8").splitlines()
              if l.startswith('{"stage": "free"')]
        loop=CoincidenceLanguageLoop(SimpleNamespace(n_in=64,neurons_per_column=data["cfg"]["width"],
                                                     n_columns=data["cfg"]["columns"]))
        with np.load(folder/"layout.npz") as f:
            e,t,w=[torch.from_numpy(f[n]) for n in ("E","T","W")]
            if not torch.equal(w,data["W"]) or f["ids"].tolist()!=data["ids"]:
                raise ValueError("Mismatched decoder")
        loop.mesh_vector_encoder,loop.temporal_encoder=e,t
        loop.ensure_tokens(data["ids"])
        for i,row in enumerate(rows):
            with np.load(folder/f"{i:03d}.npz") as f:
                z={k:torch.from_numpy(f[k]) for k in f.files}
            if any(voice.fingerprint(z[k])!=v for k,v in row["first"]["hashes"].items()):
                raise ValueError("Physical hash mismatch")
            frames=packets(z)
            x=feature(loop,frames)
            torch.testing.assert_close(x,z["features"],rtol=0,atol=0)
            mass=loop.last_mesh_population_bins.mean(0)
            decision=audit(x,w,mass,e,t,data["ids"])
            rolled=feature(loop,view(frames,"addresses"))
            if not torch.allclose(rolled[:384],x[:384],atol=1.e-6,rtol=1.e-5):
                raise ValueError("Lost mass or zone in address control")
            shifted=x.clone()
            shifted[384:512]=mass.roll(1)@e@t
            torch.testing.assert_close(rolled,shifted,rtol=1.e-5,atol=1.e-6)
            if decision["winner"]!=row["ids"][0]:
                raise ValueError("Cannot reproduce first choice")
            active=loop.last_mesh_population_ticks.ne(0).any(1)
            voice.record(stage="address",seed=data["cfg"]["seed"],index=i,split=row["split"],
                active_ticks=int(active.sum()),duration=len(frames),target=row["first"]["target"],
                raw_norm=float(loop.last_mesh_population_ticks.norm()),**decision)
        voice.record(stage="checked",seed=data["cfg"]["seed"],rows=len(rows),W=voice.fingerprint(w))


if __name__=="__main__":
    main(Path(sys.argv[1]))
