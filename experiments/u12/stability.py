"""Fresh replication after the variance criterion stopped too soon."""
import json
from .cost import run as compare


def run():
    return compare(first=12700, methods=("variance", "stop", "stable"))


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, separators=(",", ":")))
