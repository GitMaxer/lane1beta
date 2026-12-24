"""Replay a committed training prefix for unsupervised calibration, then score held-out prompts.

The only persisted calibration statistic is the sum of fresh SLL observations.
Each group runs under evaluation rollback, without releasing adaptation. No
held-out observation or prediction is passed to the calibration accumulator.
"""
import argparse
from contextlib import contextmanager
from itertools import islice
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scalable_learning as io


def prefix(c, source, plan, progress):
    remaining = progress["positions"]
    for row in io.records(source, split="train"):
        for cue, ids in io.episodes(c, row, plan["chunk"]):
            if remaining < len(ids):
                raise ValueError("Commit splits a training window")
            remaining -= len(ids)
            yield row.key, cue, ids
            if not remaining:
                return
    raise ValueError("Commit beyond the source")


def collect(c, cfg, examples, steps, group, label):
    import torch
    it = iter(examples)
    while batch := list(islice(it, group)):
        tape = io.Tape(c, False)
        targets = [ids[:steps] for _, _, ids in batch]
        with c.evaluation_context():
            io.voice.collect(c, cfg, [(cue, "") for _, cue, _ in batch], targets,
                             tape, True, observer=tape.receive, emit_trace=False,
                             release_adaptation=False)
        d = tape.save()
        d["onset"] = torch.tensor([i == 0 for ids in targets for i in range(len(ids))])
        d["groups"] = [key for (key, _, _), ids in zip(batch, targets) for _ in ids]
        io.voice.record(stage="observation", split=label, windows=len(batch),
                        fresh=tape.evidence, positions=len(tape.x), ticks=int(d["ticks"][:,2].sum()))
        yield d


def equalize_imprints(loop, support):
    """Conserve mean squared column strength over credited train exposures.

    Only change the magnitude of previously taught columns. Keep their
    learned directions and every untrained column, with no inference mask.
    """
    import torch
    w = loop.w_projector
    if not support or getattr(loop, "decoder_axis", None) is not None:
        raise ValueError("Need credited exposures and the native full decoder")
    cols = torch.tensor([loop.token_to_col[t] for t in support], device=w.device)
    count = torch.tensor(list(support.values()), device=w.device, dtype=torch.float64)
    norms = w.norm(dim=0).index_select(0, cols).double()
    if not torch.isfinite(norms).all() or not (norms > 0).all():
        raise ValueError("Invalid learned column")
    energy = norms.square() @ count
    radius = (energy / count.sum()).sqrt()
    for selected, factors in zip(cols.split(1024), (radius / norms).split(1024), strict=True):
        tile = w.index_select(1, selected)
        w.index_copy_(1, selected, tile.mul_(factors.to(tile)))
    after = w.norm(dim=0).index_select(0, cols).double().square() @ count
    io.voice.record(stage="equalize", exposures=int(count.sum()), columns=len(support),
                    norm_before=[float(norms.min()),float(norms.max())], radius=float(radius),
                    energy_before=float(energy), energy_after=float(after))


def score_rows(loop, read, cols, pos, groups):
    """Keep only one vocabulary vector at a time, never an N by N matrix.

    For a fixed target column the sum of its logits across other prompts
    equals the dot product with their summed inputs. Exclude the target's
    own prompt family, including repeated examples in that family.
    """
    import torch
    def totals(keys):
        _, inv, counts = keys.unique(dim=0, return_inverse=True, return_counts=True)
        sums = torch.zeros((len(counts), read.size(1)), dtype=torch.float64)
        sums.index_add_(0, inv, read.double())
        return sums[inv], counts[inv]
    all_x, all_n = totals(pos)
    own_x, own_n = totals(torch.stack((pos,groups), dim=1))
    count = all_n - own_n
    other = ((all_x - own_x) * loop.w_projector.index_select(1,cols).T.double()).sum(1)
    result = []
    for row, col in zip(read, cols, strict=True):
        scores = row @ loop.w_projector
        true = scores[col]
        result.append((scores.argmax(), (scores > true).sum()+1, scores.logsumexp(0)-true, true.clone()))
    best, rank, nll, target = (torch.stack(part) for part in zip(*result))
    return best, rank, nll, count, count*target.double()-other


def compare(loop, observations, axis, support, eos, *, balance=False):
    """Same logits path, same physical observations. No selection on held-out labels."""
    import torch
    valid = observations["fresh"]
    x = observations["x"][valid]
    targets = observations["y"][valid]
    onset = observations["onset"]
    ix = torch.arange(len(onset))
    pos = (ix - (ix * onset).cummax(0).values)[valid]
    unique = {key:i for i,key in enumerate(dict.fromkeys(observations["groups"]))}
    groups = torch.tensor([unique[k] for k in observations["groups"]])[valid]
    seen = torch.tensor([int(t) in support for t in targets])
    cols = torch.tensor([loop.token_to_col[int(t)] for t in targets])
    if not len(x):
        raise ValueError("No held-out event to score")
    io.voice.record(stage="geometry", vocab=len(loop.token_ids), fresh=len(x),
                    positions=len(onset), groups=int(groups.unique().numel()),
                    energy_share=float((x @ axis).square().sum() / x.square().sum()))
    for mode in ("native", "equalized" if balance else "residual"):
        if mode == "residual":
            loop.set_decoder_axis(axis)
        elif mode == "equalized":
            equalize_imprints(loop, support)
        read = loop.decoder_input(x)
        best, rank, nll, count, contrast = score_rows(loop,read,cols,pos,groups)
        winners = torch.tensor([loop.token_ids[int(j)] for j in best])
        for label, mask in (("all",torch.ones_like(seen)), ("onset",pos==0), ("seen_onset",(pos==0)&seen),
                            ("continuation",pos>0), ("seen_content",seen & (targets!=eos))):
            if not mask.any():
                continue
            k, counts = winners[mask].unique(return_counts=True)
            pairs = int(count[mask].sum())
            io.voice.record(stage="paired", mode=mode, subset=label, n=int(mask.sum()),
                            top1=int(((best==cols) & mask).sum()), top5=int((rank[mask]<=5).sum()),
                            nll=float(nll[mask].mean()), median_rank=int(rank[mask].median()),
                            distinct=len(k), most_common=int(k[counts.argmax()]), count=int(counts.max()),
                            other_pairs=pairs,
                            own_minus_other=float(contrast[mask].sum()/pairs) if pairs else None)


@contextmanager
def restored(a):
    """Share one checked, disposable owner across same-state interventions."""
    from tools import scalable_live as live
    state = io.load(a.snapshot)
    plan, p = state["plan"], state["progress"]
    if state["format"] != live.FORMAT or io.digest(a.source) != plan["source"]:
        raise ValueError("Wrong live source")
    cfg = plan["cfg"]
    owner = live.build(io, cfg)
    c = owner.core_organism
    try:
        live.check_basis(plan["basis"], io.signature(c, cfg))
        c.load_runtime_state(state.pop("runtime"))
        owner.load_v19_state(state.pop("outer"))
        loop = c.spiking_language_loop

        def verify():
            if (live.clock(c) != state["clock"] or live.fingerprints(c, io) != state["weights"]
                    or loop.token_ids != sorted(c._id_to_token_raw)):
                raise RuntimeError("Restore or rollback failed")

        verify()
        yield c, state, verify
    finally:
        c.close()


def run(a):
    import torch
    from tools import scalable_live as live
    with restored(a) as (c, state, verify):
        plan, p = state["plan"], state["progress"]
        cfg, loop = plan["cfg"], c.spiking_language_loop
        label = dict(parent=io.digest(a.snapshot), basis=plan["basis"], clock=state["clock"],
                     steps=a.steps, group_size=a.group, positions=p["positions"])
        io.voice.record(stage="restored", **label)
        if a.profile:
            total = torch.zeros(loop.d_features, dtype=torch.float64)
            fresh = count = 0
            seen = set()
            train = islice(prefix(c, a.source, plan, p), a.windows)
            for d in collect(c, cfg, train, a.steps, a.group, "train"):
                total += d["x"][d["fresh"]].double().sum(0)
                fresh += int(d["fresh"].sum())
                count += len(d["x"])
                seen.update(d["groups"])
            verify()
            if fresh < 2 or not torch.isfinite(total).all() or total.norm() == 0:
                raise RuntimeError("Insufficient calibration signal")
            io.atomic(a.profile, dict(format="sll-common-1", **label, split="train",
                                      observed=count, fresh=fresh, groups=sorted(seen), total=total))
            io.voice.record(stage="profile", observed=count, fresh=fresh, groups=len(seen),
                            sha256=io.digest(a.profile), average_norm=float(total.norm()/fresh))
        if a.heldout:
            rows = islice(io.records(a.source, split="heldout"), a.skip, a.skip+a.rows)
            heldout = ((r.key, *next(io.episodes(c, r, plan["chunk"]))) for r in rows)
            batches = list(collect(c, cfg, heldout, a.steps, a.group, "heldout"))
            verify()
            io.atomic(a.heldout, dict(format="sll-observations-1", **label, split="heldout", skip=a.skip,
                                     groups=[k for b in batches for k in b["groups"]],
                                     **{k:torch.cat([b[k] for b in batches])
                                        for k in ("x", "y", "ticks", "fresh", "onset")}))
            io.voice.record(stage="heldout", sha256=io.digest(a.heldout), rollback=True)
        if a.compare:
            from tools.scalable_margin import exposure_counts
            profile, heldout = a.compare
            data = io.load(heldout)
            axis, _ = live.calibration(io, profile, a.snapshot, state)
            if (data["format"] != "sll-observations-1" or data["split"] != "heldout"
                    or data["parent"] != label["parent"] or data["basis"] != label["basis"]
                    or set(io.load(profile)["groups"]).intersection(data["groups"])):
                raise ValueError("Wrong or overlapping observations")
            _, credited = exposure_counts(io, state, a.source)
            compare(loop, data, axis, credited, c.eos_token_id, balance=a.balance)
            if a.balance:
                state["weights"]["W"] = io.voice.fingerprint(loop.w_projector)
            else:
                state["weights"]["decoder_axis"] = io.voice.fingerprint(axis)
            verify()
        def replies(mode):
            for prompt in a.prompt:
                result = io.voice.generate(c, prompt, cfg, a.limit)
                verify()
                io.voice.record(stage="free", mode=mode, rollback=True, **result)

        if a.balance and not a.compare:
            from tools.scalable_margin import exposure_counts
            replies("native")
            _, credited = exposure_counts(io, state, a.source)
            equalize_imprints(loop, credited)
            state["weights"]["W"] = io.voice.fingerprint(loop.w_projector)
            verify()
        replies("equalized" if a.balance else "residual" if a.compare else "saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("PROFILE", "HELDOUT"))
    parser.add_argument("--balance", action="store_true", help="Compare energy-preserving W equalization on a temporary owner")
    parser.add_argument("--skip", type=int, default=0, help="Offset in held-out records")
    parser.add_argument("--windows", type=int, default=48)
    parser.add_argument("--rows", type=int, default=24)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    if args.skip < 0 or (args.balance and not (args.compare or args.prompt)):
        parser.error("Use a nonnegative offset and --balance with --compare or --prompt")
    if min(args.windows, args.rows, args.group, args.steps, args.limit) <= 0:
        parser.error("Expected positive budgets")
    if not (args.profile or args.heldout or args.prompt or args.compare):
        parser.error("Choose at least one output")
    if os.name == "nt":
        io.verify_job()
    import torch
    with torch.no_grad():
        run(args)
