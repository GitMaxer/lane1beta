"""Structural receipt verification; does not by itself prove execution."""
import argparse
import json
from pathlib import Path
from .capacity_panel import ARMS, WIDTHS, LOADS, SEEDS, summarize


def verify(receipt):
    if receipt.get('production_enabled') is not False or 'not actual Flat' not in receipt['origin']:
        raise ValueError('capacity panel must remain synthetic')
    groups = receipt['owners']
    if tuple(g['seed'] for g in groups) != SEEDS or receipt['seeds'] != list(SEEDS):
        raise ValueError('held owners missing or duplicated')
    expected = {(w,l,a) for w in WIDTHS for l in LOADS for a in ARMS}
    for g in groups:
        rt = g['routing']
        if rt['queries'] != 512 or rt['selected_reads'] != 1024 or rt['route_updates'] != 384:
            raise ValueError('route exposure mismatch')
        if not 0 <= rt['top1'] <= rt['selected_coverage'] <= 512 or rt['router_pending_bytes'] != 0 or rt['router_receipt_bytes'] != 0:
            raise ValueError('invalid route evidence')
        rows = g['rows']
        if len(rows) != len(expected) or {(r['width'],r['load'],r['arm']) for r in rows} != expected:
            raise ValueError('arm missing or duplicated')
        for r in rows:
            n = r['load']*8; w = r['width']
            if r['n'] != n or r['page_bytes'] != w*8*4 or r['dictionary_bytes'] != 64*w*4 or r['h_bytes_per_query'] != 256:
                raise ValueError('memory/denominator mismatch')
            if not all(type(r[k]) is int and 0 <= r[k] <= n for k in ('clean_top1','noise_top1','clean_topk','noise_topk','clean_oracle','clean_permuted')):
                raise ValueError('invalid recall count')
            if not 0 <= r['nonedited_preserved'] <= r['nonedited_before'] <= n-1:
                raise ValueError('invalid retention count')
            if r['edit_correct'] not in (0,1) or r['untouched_other_zone_bytes'] is not True:
                raise ValueError('local write evidence failed')
    expected_summary = summarize(groups)
    for k in ('aggregate','routing','router_bytes_per_owner','seeds'):
        if receipt[k] != expected_summary[k]:
            raise ValueError('derived summary mismatch: '+k)
    return {'verified_worlds':len(groups),'verified_rows':sum(len(g['rows']) for g in groups),
            'equal_page_budgets':True,'production_enabled':False,'scope':'structural consistency; synthetic, not native proof'}


def main():
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);args=p.parse_args()
    print(json.dumps(verify(json.loads(args.receipt.read_text())),indent=2))

if __name__ == '__main__':
    main()
