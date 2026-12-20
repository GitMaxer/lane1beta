"""Cross-check a revised profile against a fresh single correct lesson."""
from pathlib import Path
import sys
import json

sys.path.insert(0, str(Path(__file__).parent.resolve()))
import mesh_voice as voice


def records(path, stage):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            if row["stage"] == stage:
                yield row


def main():
    voice.verify_limiter()
    import torch
    torch.set_num_threads(1)
    directory = Path(sys.argv[1])
    def model(name):
        return torch.load(directory / (name+"42.pt"), map_location="cpu", weights_only=True)
    fixed, clean, append = (model(key) for key in ("corrected", "clean", "append"))
    for data in (clean, append):
        if (set(data["ids"]) != set(fixed["ids"]) or data["frozen"] != fixed["frozen"]
                or data["cfg"] != fixed["cfg"]):
            raise ValueError("Incompatible conditions")
        for field in voice.BANK:
            torch.testing.assert_close(data["memory"][field], fixed["memory"][field], atol=0, rtol=0)
    # Compare by token identity. Appending a new group at a different time
    # can change the order of the decoder's columns.
    def delta(other):
        cols = [other["ids"].index(t) for t in fixed["ids"]]
        stats, ref = other["statistics"], fixed["statistics"]
        return dict(W=float((other["W"][:, cols] - fixed["W"]).abs().max()),
                    gram=float((stats["gram"] - ref["gram"]).abs().max()),
                    cross=float((stats["cross"][:, cols] - ref["cross"]).abs().max()),
                    counts=int((stats["counts"][cols] - ref["counts"]).abs().sum()))
    train = {}
    for key in ("mislesson", "corrected", "append", "clean"):
        episode, = records(directory / f"teach_{key}42.log", "episode")
        train[key] = episode
    if train["corrected"]["capture"] != train["append"]["capture"]:
        raise ValueError("Different intervention features")
    ref = list(records(directory/"corrected.log", "free"))
    for key in ("mislesson", "append", "corrected"):
        scored = []
        for i, row in enumerate(records(directory / f"{key}.log", "free")):
            if i >= 3:
                break
            if row["prompt"] != ref[i]["prompt"] or row["poles"] != ref[i]["poles"]:
                raise ValueError("Incomparable prompts or CA3 recall")
            ids = row["ids"]
            gold = ref[i]["gold"]
            position = next((j for j in range(max(len(ids),len(gold)))
                             if ids[j:j+1] != gold[j:j+1]), None)
            scored.append(dict(prompt=row["prompt"], answer=row["answer"], finish=row["finish"],
                               first_error=position, exact=ids == gold and row["finish"]=="learned_eos"))
        if len(scored) != 3:
            raise ValueError("Missing comparisons")
        voice.record(stage="compare", model=key, cases=scored)
    voice.record(stage="revision", clean_max_errors=delta(clean), append_max_errors=delta(append),
                 bank=voice.fingerprint(*fixed["memory"].values()), training=train)


if __name__ == "__main__":
    main()
