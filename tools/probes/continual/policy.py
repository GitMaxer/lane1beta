"""Train-only controls for the fresh Flat sequential probe."""
from functools import wraps
from ziwago.cortex.spiking_language import _PREDICTIONS

POLICIES = ("stock",)


class TrainingPolicy:
    def __init__(self, name, eos):
        self.name, self.eos = name, eos
        self.receipts = []

    def take_receipts(self):
        rows, self.receipts = self.receipts, []
        return rows

    def start_second(self, weights):
        return {"policy": self.name}

    def wrap(self, loop, second):
        original = loop.learn

        @wraps(original)
        def learn(out, target, token_ids, *, task_modulation, modulators):
            credit = _PREDICTIONS.get(loop)
            if credit is None or credit[0] is not out:
                raise RuntimeError("unbound credit")
            result = original(out, target, token_ids, task_modulation=task_modulation, modulators=modulators)
            self.receipts.append({"target": int(target), "updated": result["updated"],
                                  "delta": result.get("readout_applied_delta_norm"),
                                  "frames": [int(f.tick_id) for f in out.zone_event_frames]})
            return result
        return learn
