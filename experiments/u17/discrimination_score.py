"""Held-out responses for the separate unknown-time comparison."""
from .discrimination import CASES, METHODS, run as forecast, condition
from .study import save
from .timing_score import score_panel

PIN = "7a0e6ed31153d4857cd7b4f373fbb7740967f99c9f965fc5b519e5f0c2a48928"


def run():
    return score_panel("discrimination_forecasts.json", PIN, forecast, condition, CASES,
                       METHODS, "previous", "separate")


if __name__ == "__main__":
    save("discrimination_score", run())
