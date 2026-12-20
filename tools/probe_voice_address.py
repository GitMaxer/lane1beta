"""Identify the input fragments and physical CA3 pole selected before decoding."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import mesh_voice as voice


def main():
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_grad_enabled(False)
    data = torch.load(sys.argv[1],map_location="cpu",weights_only=True)
    core = voice.build(data["cfg"])
    voice.restore(core,data,"native")
    for question in ("Где находится Токио?", "Токио — это в какой стране?", "Токио это в какой стране?",
                     "В какой стране находится Токио?", "Где находится Берлин?", "Где находится Осло?",
                     "Что производят пчёлы?", "Назови столицу Франции.", "What is the capital of Portugal?"):
        ids = core.encode_text(question)
        kept = core.clause_content_ids(ids)
        with core.evaluation_context():
            core.compute_clause_attractor_poles(question)
            voice.record(stage="address",question=question,pieces=[core.decode_token(i) for i in ids],
                         ids=ids,kept=kept,poles=core.last_selected_ca3_pole_indices,
                         resonance=core.last_selected_ca3_pole_resonances)


if __name__=="__main__":
    main()
