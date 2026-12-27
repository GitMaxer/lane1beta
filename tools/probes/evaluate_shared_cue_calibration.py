#!/usr/bin/env python3
"""Offline family-separated gain-grid analysis of an explicit native probe."""
from __future__ import annotations
from dataclasses import asdict
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.probes.deep_research.shared_calibration import load_shared_cases,fit_policy,evaluate_policy


def evaluate(report,*,selection_rule="nll_only"):
    cases=load_shared_cases(report)
    policy,fit=fit_policy(cases['calibration'],selection_rule=selection_rule)
    return {'schema':'ziwago.research.shared_cue_calibration.v1','fit_policy':asdict(policy),
            'fit_diagnostics':fit,'heldout_evaluation':evaluate_policy(policy,cases['heldout']),
            'release_permitted':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--selection-rule',choices=('nll_only','rank_guarded'),default='nll_only')
    args=parser.parse_args()
    result=evaluate(json.loads(args.input.read_text(encoding='utf-8')),selection_rule=args.selection_rule)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return 0
if __name__=='__main__':raise SystemExit(main())
