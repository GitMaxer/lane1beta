"""Audit upstream NKB-1 receipts without retraining or choosing from targets.

This is an offline qualification gate, never invoked during inference.
No report boolean is accepted in lieu of actual generated IDs + finish.
"""
from __future__ import annotations
from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

EOS = 50256

def exact(row):
    return row['ids'] == row['expected'] and row['finish'] == 'learned_eos'

def summary(rows):
    by = defaultdict(list)
    for r in rows:
        expected = r['expected']
        if len(expected) >= 2 and expected[-1] == EOS and EOS not in expected[:-1]:
            by[(expected[0], r['key'].rsplit('.', 1)[-1])].append(r)
    pairs = []
    for group in by.values():
        if len(group) != 2:
            continue
        a,b = group
        if a['prompt'] == b['prompt'] or a['expected'][1] == b['expected'][1]:
            continue
        pairs.append(group)
    lexical_pairs = [(a,b) for a,b in pairs if a['expected'][1] != EOS and b['expected'][1] != EOS]
    first = lambda r: bool(r['ids'] and r['ids'][0] == r['expected'][0])
    continuation = lambda r: len(r['ids']) >= 2 and r['ids'][1] == r['expected'][1] and r['ids'][1] != EOS
    return dict(n=len(rows), exact=sum(map(exact, rows)),
                first=sum(map(first, rows)), second=sum(map(continuation, rows)),
                correct_first_and_lexical_second=sum(first(r) and continuation(r) for r in rows),
                eos=sum(r['finish']=='learned_eos' and bool(r['ids']) and r['ids'][-1]==EOS for r in rows),
                eos_without_content=sum(r['ids']==[EOS] and r['finish']=='learned_eos' for r in rows),
                pairs=len(pairs), both_first=sum(first(a) and first(b) for a,b in pairs),
                both_exact=sum(exact(a) and exact(b) for a,b in pairs),
                lexical_pairs=len(lexical_pairs), lexical_both_exact=sum(exact(a) and exact(b) for a,b in lexical_pairs),
                port_reached=sum(bool(r.get('port_windows')) for r in rows),
                without_legacy_witness=sum('legacy_witness' in r and not any(r['legacy_witness']) for r in rows))

def audit(receipt):
    if receipt.get('schema') != 'native_knowledge_consolidation.v1' or receipt.get('origin') != 'actual_cpu_flat':
        raise ValueError('not an NKB-1 physical receipt')
    if receipt.get('vocabulary') != 50257:
        raise ValueError('not full registered vocabulary')
    panels = {k:summary(receipt[k]) for k in ('qualification','raw_stock','pre','final')}
    q, raw, final = (panels[k] for k in ('qualification','raw_stock','final'))
    # Never infer autonomous qualification from a legacy bound read.
    raw_pass = bool(raw['n'] and raw['lexical_pairs'] and raw['lexical_both_exact']==raw['lexical_pairs'] and raw['both_exact']==raw['pairs'] and raw['exact']==raw['n'])
    q_pass = bool(q['n'] and q['pairs'] and q['both_exact']==q['pairs'] and q['exact']==q['n'])
    final_pass = bool(final['n'] and final['lexical_pairs'] and final['lexical_both_exact']==final['lexical_pairs'] and final['both_exact']==final['pairs'] and final['exact']==final['n'])
    independent = receipt.get('sensory_policy') == 'typed_source_independent' and final['port_reached'] == final['n'] and final['n']>0
    return dict(seed=receipt['seed'],arm=receipt['arm'],panels=panels,
                legacy_qualified=q_pass, legacy_distinct_lexical_qualified=bool(q['lexical_pairs'] and q['lexical_both_exact']==q['lexical_pairs']), raw_autonomous_qualified=raw_pass,
                independent_port_access=independent, final_continuation_qualified=final_pass,
                # The workflow publishes receipts, not restoreable owner checkpoints.
                checkpoint_available=False, ready_for_causal_native_ASAP=False,
                reasons=[x for x,c in [
                    ('no autonomous raw qualification in this receipt',not raw_pass),
                    ('independent typed source not demonstrated',not independent),
                    ('final both-correct continuation criterion not met',not final_pass),
                    ('receipt is not a restorable qualified checkpoint',True)] if c])

def load(path):
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names=[n for n in z.namelist() if n.endswith('.json') and not n.endswith('/')]
            for n in names:
                if z.getinfo(n).file_size > 32*1024*1024:
                    raise ValueError('receipt too large')
                data=z.read(n)
                receipt=json.loads(data)
                if isinstance(receipt,dict) and receipt.get('schema')=='native_knowledge_consolidation.v1':
                    yield n,hashlib.sha256(data).hexdigest(),receipt
    else:
        data=path.read_bytes()
        yield path.name,hashlib.sha256(data).hexdigest(),json.loads(data)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('receipts',nargs='+',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    out=[]
    for path in a.receipts:
        for name,sha,r in load(path):
            out.append(dict(artifact=path.name, file=name,receipt_sha256=sha,**audit(r)))
    if not out:
        raise ValueError('no matching receipts')
    result=json.dumps(out,indent=2,ensure_ascii=False)+'\n'
    if a.output: a.output.write_text(result)
    else: print(result,end='')
if __name__=='__main__':main()
