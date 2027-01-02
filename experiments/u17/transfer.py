"""Different links, initial states, port bindings, sampling rates and mixtures."""
from hkb import LivingBook
from hkb.witness import Unresolved
from .study import research, score, summarize, save
from .worlds import Lab

DOMAINS = ("permuted", "double", "partial", "foreign")
METHODS = ("local", "reuse", "evolve", "request")


def run():
    rows = []
    for seed in range(17100, 17116):
        training = Lab(seed)
        donor_log, donor = research(training)
        for domain in DOMAINS:
            lab = Lab(seed, kind="fork", domain=domain, short=True)
            sessions = {}
            books = {}
            for method in METHODS:
                book = books[method] = LivingBook()
                parents = () if method == "local" or donor is None else (book.register(donor),)
                policy = "evolve" if method == "request" else method
                sessions[method] = research(lab, book=book, parents=parents,
                                            policy=policy, extend=method == "request")
            results = score(lab, sessions)
            for k, (log, child) in sessions.items():
                results[k]["cost"] = 1532+956+576*int(bool(log["extensions"]))
                if donor and child and k != "local":
                    books[k].withdraw(training.source("B", 0).lineage[0])
                    try:
                        books[k].active(child.key)
                    except Unresolved:
                        results[k]["blocked"] = True
                    else:
                        raise ValueError("orphaned dependent version")
            rows.append(dict(seed=seed, domain=domain, donor=donor_log, runs=results))
    summary = {d: {k: summarize([r["runs"][k] for r in rows if r["domain"] == d])
                   for k in METHODS} for d in DOMAINS}
    return dict(paired=rows, summary=summary,
                readings={k: sum(r["runs"][k]["cost"] for r in rows) for k in METHODS})


if __name__ == "__main__":
    save("transfer", run())
