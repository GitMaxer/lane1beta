"""Leave one unordered TRAIN participant pair out, never score output names."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.resolve()))
import mesh_voice as voice
from fit_voice_stability import training
from rescore_population_credit import load, require, select


def evaluate(folder, n):
    import torch
    import torch.nn.functional as F
    from ziwago.cognition.language.role_product import fit_shared_transport, fit_transport
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop as SLL
    profile, anchors, pairs, missing, x, y, a = training(folder, n)
    x,y,a = x.double(),y.double(),a.double()
    group = {}
    for r in select(load(folder, f"record{n}"), "onset"):
        if r["tag"] in anchors:
            # Grouping metadata only. Both role questions, sentence directions
            # and histories of one pair are kept out of its training fold.
            words = r["prompt"].split()
            require(words[0]=="Today" and words[2]=="gave", "Unexpected teaching sentence")
            group[r["tag"]] = tuple(sorted((words[1], words[3])))
    people = sorted(set(group.values()))
    require(len(people)==4 and len(group)==32, "Unaccounted training scenes")
    ridge = profile["statistics"]["ridge"]
    def fit(b, c, e):
        return dict(identity=b.new_zeros(64,64), aligned=fit_transport(b,c,ridge),
                    shared=fit_shared_transport(b,c,e,ridge,rank=2),
                    separate=fit_shared_transport(b,c,e,ridge,rank=2,full_sensor=True))
    out = {}
    for g in people:
        mask = torch.tensor([group[k]==g for k in anchors])
        variant = torch.tensor([group[r["key"]]==g for r in pairs])
        require(int(mask.sum())==8 and 3<=int(variant.sum())<=4, "Unbalanced folds")
        for arm,delta in fit(x[~variant],y[~variant],a[~mask]).items():
            def error(t,ref):
                return (1-F.cosine_similarity(t+t@delta,ref)).tolist()
            errors = dict(variant=error(y[variant],x[variant]),
                          cold=error(a[mask][:4],a[mask][:4]),warm=error(a[mask][4:],a[mask][4:]))
            voice.record(stage="out_of_fold", seed=n, excluded=g, arm=arm, errors=errors)
            agg=out.setdefault(arm,{k:[] for k in errors})
            for k,v in errors.items():
                agg[k].extend(v)
    means={arm:{k:sum(v)/len(v) for k,v in e.items()} for arm,e in out.items()}
    worst={arm:max(values.values()) for arm,values in means.items()}
    passed=worst["separate"]<min(v for k,v in worst.items() if k!="separate")
    voice.record(stage="crossfit", seed=n, means=means, worst=worst, passed=passed)
    if passed:
        matrices=fit(x,y,a)
        delta=matrices["separate"]
        for arm in ("aligned","shared"):
            ref=torch.load(folder/f"{arm}{n}.pt", map_location="cpu", weights_only=True)
            torch.testing.assert_close(matrices[arm],ref["event_correction"],rtol=1.e-10,atol=1.e-12)
        candidate=dict(profile,architecture_id=SLL.ALIGNED_PRODUCT, event_correction=delta,
                       cfg=dict(profile["cfg"],onset_code="aligned-product"))
        candidate.pop("statistics")
        with (folder/f"separate{n}.pt").open("xb") as f:
            torch.save(candidate,f)
        voice.record(stage="profile", seed=n, correction=voice.fingerprint(delta),
                     projector=voice.fingerprint(profile["W"]), norm=float(delta.norm()),ridge=ridge,rank=2)
    return passed


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    passes=[evaluate(Path(sys.argv[1]),n) for n in (42,43)]
    voice.record(stage="checked", eligible=all(passes))
