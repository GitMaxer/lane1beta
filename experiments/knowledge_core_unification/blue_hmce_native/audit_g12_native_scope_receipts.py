#!/usr/bin/env python3
"""Archived actual G12c receipt eligibility for the prospective native seam.

No new Flat/MoE owner: reconstruct the previously verified actual bank and
writer sidecar from frozen partial audit, then exercise source-only authority
chain and physical novelty gates. Does not run decoder or change a prior read.
"""
import argparse,collections,json,types
from pathlib import Path
import torch
from audit_native_v3 import iter_receipts,req
from audit_g12_conflict_partial import verified_prefix
from audit_g12_read_bridge import source_index,native_ob,load_train
from relation_gate import FIELDS
import g12_read_bridge as bridge
import g12_native_read_scope as scope


def run(path):
    s=verified_prefix(path);bank=s['banks']['conflict_true'];owner=s['terms']['conflict_true']['owner'];req('conflict_true'in s['restored'],'actual completed historical branch, not live owner');cases=None;raw_by_id={};pairs=[];pending=collections.defaultdict(dict);reads={}
    for r in iter_receipts(path):
        if r['stage']=='start':cases=source_index(r);raw_by_id={k:c['raw']for k,c in cases.items()}
        a=r.get('arm');stage=r['stage']
        if a in ('stock_A','conflict_true') and stage=='relation_write':
            # Native batch writes and observer receipts interleave by actual
            # order, exact recorded source identity; no teacher data or target.
            k=(a,r['wave']);pending[k].setdefault(r['source'],[]).append(r)
        elif a in ('stock_A','conflict_true')and stage=='ca3_write':
            k=(a,r['wave']);rel=pending[k][r['key']].pop(0);pairs.append((rel,r))
        elif stage=='panel'and(a,r['tag'])in (('stock_A','post-first'),('conflict_true','retention-first'),('conflict_true','post-second')):reads[a,r['tag'],r['key']]=native_ob(r,cases[r['key']]['raw'])
    req(len(pairs)==192 and all(not rs for p in pending.values()for rs in p.values()),'actual complete ordinary A96 and true B96 writer pairs')
    ro=types.SimpleNamespace(**{f:torch.from_numpy(v.copy())for f,v in zip(FIELDS,bank.values)});archive=types.SimpleNamespace(dendritic_plateau_readout=ro)
    authority=scope.RowAuthority.from_actual_writes(archive,owner,raw_by_id,bridge.route,pairs)
    req(authority.actual_write_receipts_verified and authority.verified_write_count==192 and authority.full_bank_sha==bank.sha()and authority.provenance_sha==scope.source_rows_sha([set(__import__('ast').literal_eval(x)for x in r)for r in bank.rows]),'actual independent reconstructed published bank/provenance matches new exact authority')
    records=[]
    for k,c in cases.items():
        if c['facet']=='color'and c['split']=='train':
            records.append(scope.PairedTrainingRead('fit'if c['template']==0 else'cal',reads['stock_A','post-first',k],reads['conflict_true','retention-first',k]))
    novelty=scope.PhysicalNovelty(records);req(novelty.owner==owner,'exact historical actual current owner in fit/CAL ledger')
    roster=scope.FrozenSourceRoster(scope.SourcePlan(c['raw'],'fit'if c['facet']=='color'and c['split']=='train'and c['template']==0 else'cal'if c['facet']=='color'and c['split']=='train'else'held'if c['facet']=='color'and c['category']=='known_paraphrase'else'safety')for c in cases.values())
    out=[]
    for k,c in cases.items():
        if c['facet']=='color'and c['split']=='train':continue
        o=reads['conflict_true','retention-first'if c['facet']=='color'else'post-second',k];n=novelty.assess(o);provenance=authority.admits(o.row,bridge.route(o.raw));called=[]
        def fail_if_called(x):called.append(True);raise RuntimeError('unqualified archived alias/safety must never access candidate')
        decision=scope.ReadDecision(roster,c['raw'],owner,bridge.route,authority,novelty,'candidate',fail_if_called)
        z,r=decision.decide(o);req(not called and scope.sha(z)==scope.sha(o.read),'exact stock fallback for all actual archived source-ambiguous/alias/safety cases')
        out.append(dict(source=k,category=c['category'],facet=c['facet'],row=o.row,row_keys=[repr(x)for x in sorted(authority.row_keys.get(o.row,()),key=repr)],exclusive_writer_provenance=provenance,physical_novelty=n,status=r['status']))
    return dict(scope='archived actual native writer/read eligibility only, no owner or actual scoring',actual_verified_write_pairs=authority.verified_write_count,current_native_bank_rows=len(authority.row_keys),singleton_source_rows=sum(len(v)==1 for v in authority.row_keys.values()),ambiguous_source_rows=sum(len(v)>1 for v in authority.row_keys.values()),authority_sha=authority.digest,native_full_bank_sha=authority.full_bank_sha,source_provenance_sha=authority.provenance_sha,fit_cal_actual_state_fingerprints=len(novelty.fingerprints),fit_cal_actual_read_hashes=len(novelty.reads),primary_held_physical_novel=sum(x['facet']=='color'and x['category']=='known_paraphrase'and x['physical_novelty']['physical_novel']for x in out),exclusive_held_source_provenance=sum(x['facet']=='color'and x['category']=='known_paraphrase'and x['exclusive_writer_provenance']for x in out),source_proposal_calls=0,all_exact_stock=len(out),rows=out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:v for k,v in d.items()if k!='rows'})
