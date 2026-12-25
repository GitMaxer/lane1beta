"""Entry-point guide for active Flat; archived commands are intentionally separate."""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m ziwago",
        description="Ziwago / Lane1: active Flat organism. Use the existing Flat tools.",
        epilog=("Flat: python run_ziwago_v19.py --help; "
                "python tools/train_trace_first.py --help. "
                "Historical SpikingConnectome commands are archived: "
                "python -m docs.archive.connectome --help (from repository root)."),
    )
    p.parse_args(argv)
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
