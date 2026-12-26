"""Adapt the paired onset and locally refit W without new observations."""

# Keep direct-path and module invocation independent of the current directory.
from pathlib import Path as _TrainingPath
import sys as _training_sys
_training_root = _TrainingPath(__file__).resolve().parents[2]
if str(_training_root) not in _training_sys.path:
    _training_sys.path.insert(0, str(_training_root))
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0, str((Path(__file__).resolve().parents[2] / "tools")))
import mesh_voice as voice
from voice_partner_fit import expanded_bank
from voice_selective_fit import read
from voice_relation_axis import fit_basis, margin
from rescore_population_credit import require


def calibrate(bank, ridge, n):
    import torch
    from ziwago.cognition.language.event_focus import fit_focus, focus_product
    from ziwago.cognition.language.role_product import role_product
    edges = []
    require(len(bank) % 2 == 0, "Incomplete lesson")
    for a, b in zip(bank[::2], bank[1::2], strict=True):
        require(a[3] == b[3] and a[1][0] == b[2] and b[1][0] == a[2], "Invalid counterpart")
        edges.append(a[3])
    pairs = torch.stack([x[0,:64] for x, *_ in bank]).reshape(-1, 2, 64)
    stats = []
    for edge in sorted(set(edges)):
        test = torch.tensor([e == edge for e in edges])
        train = pairs[~test]
        a, sign = fit_basis(train.flatten(0,1), ridge)
        b = fit_focus(train, ridge)
        # Both signed readers should be identical to numerical precision.
        torch.testing.assert_close(sign * a["axis"]/a["scale"], b["reader"])
        for x in pairs[test]:
            scores = margin(x, a) * sign
            row = dict(edge=edge, signs=int(scores[0] > 0) + int(scores[1] < 0))
            for key, model, transform in (("axis", a, role_product), ("shared", b, focus_product)):
                u, v = (transform(view, model)[:64] for view in x)
                row[key] = float(torch.nn.functional.cosine_similarity(u, v, dim=0))
            stats.append(row)
    voice.record(stage="out_of_pair", seed=n, n=len(stats), edges=len(set(edges)),
                 correct=sum(r["signs"] for r in stats),
                 alignment={key: sum(r[key] for r in stats)/len(stats) for key in ("axis","shared")})
    return {"axis": fit_basis(pairs.flatten(0,1),ridge)[0], "shared": fit_focus(pairs, ridge)}


def recode(bank, profile):
    import torch
    from ziwago.cognition.language.event_focus import focus_product
    from ziwago.cognition.language.partner_trace import read_population,counterpart
    from ziwago.cognition.language.role_product import role_product
    transform = focus_product if profile["cfg"]["onset_code"] == "event-focus" else role_product
    rows = []
    for x, *_ in bank:
        z = x.clone()
        z[0,384:512] = transform(x[0,:64], profile["role_basis"])
        memory = counterpart(z[0,384:512])
        for i in range(1,len(x)):
            z[i,384:512] = read_population(x[i], memory, profile["partner_gate"])
        rows.append(z)
    return torch.cat(rows)


def fit(d,n):
    import torch
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop as SLL
    from ziwago.cognition.language.local_projector import LocalProjector
    source = d.parent/"voice_partner_trace"
    prior = read(source,"retimed",n)
    require(prior["architecture_id"] == SLL.PARTNER_TRACE and prior["cfg"]["seed"] == n, "Wrong parent")
    bank = list(expanded_bank(source,n))
    stats, ids = prior["statistics"],prior["ids"]
    require(len(bank) == 2*len(prior["experience"]["receipts"]) and "retention" not in stats,
            "Incomplete experience")
    labels = [t for _, row, *_ in bank for t in row]
    classes = torch.tensor([ids.index(t) for t in labels])
    y = torch.nn.functional.one_hot(classes,len(ids)).double()
    original = recode(bank,prior)
    def verify(x, state):
        torch.testing.assert_close(x.double().T@x.double(), state["gram"], atol=1e-10,rtol=1e-10)
        torch.testing.assert_close(x.double().T@y, state["cross"], atol=1e-10,rtol=1e-10)
        require(torch.equal(state["counts"],y.sum(0).long()),"Support changed")
    verify(original,stats)
    for arm, params in calibrate(bank,stats["ridge"],n).items():
        result = dict(prior,role_basis=params)
        if arm=="shared":
            result.update(architecture_id=SLL.EVENT_FOCUS,cfg=dict(prior["cfg"],onset_code="event-focus"))
        new = recode(bank,result)
        require(torch.equal(original[:,:384],new[:,:384]) and torch.equal(original[:,512:],new[:,512:]),
                "Collateral feature change")
        loop = SimpleNamespace(w_projector=prior["W"].clone(), d_features=new.shape[1], token_ids=ids,
                               last_spike_nonzero=True)
        trainer = LocalProjector(loop.d_features,ids,stats["ridge"])
        for feature,token in zip(new,labels,strict=True):
            loop.last_features = feature
            require(trainer.observe(loop,token),"Missing verified evidence")
        trainer.commit(loop)
        result.update(W=loop.w_projector,statistics=trainer.state_dict())
        verify(new,result["statistics"])
        with (d/f"{arm}{n}.pt").open("xb") as file:
            torch.save(result,file)
        saved = read(d,arm,n)
        require(torch.equal(saved["W"],result["W"]) and saved["experience"] == prior["experience"]
                and torch.equal(saved["partner_gate"],prior["partner_gate"]) and saved["ids"] == ids
                and all(torch.equal(saved["role_basis"][k],v) for k,v in params.items()),
                "Checkpoint mismatch")
        voice.record(stage="fit", seed=n, arm=arm, profile=result["architecture_id"], support=trainer.counts.tolist(),
                     W=voice.fingerprint(saved["W"]), basis=voice.fingerprint(*params.values()),
                     prior=voice.fingerprint(prior["W"]), errors=int(((new@result["W"]).argmax(1)!=classes).sum()),
                     observations=len(labels), gate=voice.fingerprint(saved["partner_gate"]))


if __name__=="__main__":
    voice.verify_limiter()
    sys.path.insert(0,str(voice.ROOT))
    import torch
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    for seed in (42,43):
        fit(Path(sys.argv[1]),seed)
