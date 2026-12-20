"""Show what reaches the learned variable phases, before cortical processing."""
from pathlib import Path
import sys
import argparse

sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from check_voice_role_transfer import blocks,new_blocks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",type=Path)
    args=parser.parse_args()
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    from ziwago.cognition.language.query_preparation import phase_innovations
    torch.set_grad_enabled(False)
    data=torch.load(args.profile,map_location="cpu",weights_only=True)
    core=voice.build(data["cfg"])
    voice.restore(core,data,"native")
    reference=core.voice_phase_map
    variable=reference["rms"].nonzero().flatten().tolist()
    rows=voice.read(Path(__file__).with_name("voice_role_crossed.json"))
    for name,pairs in {**blocks(rows),**new_blocks(rows)}.items():
        for prompt,_ in pairs:
            ids=core.encode_text(prompt)
            X=torch.stack([core.get_vec64(t) for t in ids]).numpy()
            r,offset=phase_innovations(X,reference)
            actual=[core.decode_token(ids[i+offset]).strip() if 0<=i+offset<len(ids)
                    else None for i in variable]
            voice.record(stage="phase",condition=name,prompt=prompt,shift=offset,
                         observed=actual,variable=variable,fallback=not bool(r.any()))
    voice.record(stage="checked",seed=data["cfg"]["seed"],frozen=voice.frozen(core))


if __name__=="__main__":
    main()
