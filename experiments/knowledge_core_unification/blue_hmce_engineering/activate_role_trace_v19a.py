#!/usr/bin/env python3
"""Separate narrow experimental entry for frozen V19, after actual4057.
Frozen v1 remains CLOSED. No native owner in default verification mode.
"""
from __future__ import annotations
import argparse,contextlib,gzip,hashlib,io,json
from pathlib import Path
from types import MappingProxyType
import run_role_trace_v19 as v19
from role_trace_probe_v19 import need,sha,digest
HERE=Path(__file__).resolve().parent
REPLICATION_PINS={
'SHA256SUMS-4057':'0729089182ad27d246f8f0b2b8b348d383f785c24c4beced92da751fe131ebd6',
'audit-4057.json':'02bf1a2f53af2672b018db23c428119d15e0b5a6932ba3bad0827b9a6520df24',
'RAW-PARTS-4057.sha256':'a0de44919722a50288244e930d289605b528824e034bfcf526db5c19ad49e368',
'cross-cohort-prereg-check.json':'abcf2eb255c5592e0391b19c3f16f7c1a7c72e3188963e1f4019c3bd81fa14b9',
'preflight-4057.json':'5b06f356913d62911b3ca04e6397e9537a52380a9aaa569a9416a7cd6d918487',
'HIDDEN_REPL_PREREG_4057.md':'d7c30a62b6c1d1832670ed63662fe6f390ff98fd5159af4c06fb70f62367bb09'}
PARTS={
'raw-4057.jsonl.gz.part-00':'0a07abe8937c4902fc0c01eaafae790f18b8e48f9403d0fbdf3559c51777c3c1',
'raw-4057.jsonl.gz.part-01':'951ab9c433757b351ff42aae15d0762d353d1764ee3a71aca92d9ef3f30d123e',
'raw-4057.jsonl.gz.part-02':'f9cbb2e9f3f67fa701dae84213dd148a7f59af5f3ecca51f769abb93f2b948d9'}
RAW='c1008f8788cd5ccac2d89f729309329dd374412837cbb1e5e31eb1f9fd4af89b'
GZ='d38ee2b1a6ebe37a06c697aae0705ed75e69835dac8b6799e9764b0922282525'
class Parts(io.RawIOBase):
    def __init__(self,paths):self.paths=iter(paths);self.current=None
    def readable(self):return True
    def readinto(self,buf):
        while True:
            if self.current is None:
                p=next(self.paths,None)
                if p is None:return 0
                self.current=p.open('rb')
            n=self.current.readinto(buf)
            if n:return n
            self.current.close();self.current=None
    def close(self):
        if self.current is not None:self.current.close();self.current=None
        super().close()
def file_hash(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def exact_v19_sources():
    p=json.loads((HERE/'V19A_SOURCE_PINS.json').read_text())
    for k,v in p.items():need(file_hash(HERE/k)==v,'frozen V19 source/manifest '+k)
    need(not v19.APPROVED_INDEPENDENT_REPLICATION,'frozen V19 standalone gate remains closed')
    return p
def verify_actual4057(path):
    for k,v in REPLICATION_PINS.items():need(file_hash(path/k)==v,'exact independent4057 package '+k)
    for line in (path/'SHA256SUMS-4057').read_text().splitlines():
        v,k=line.split();need(Path(k).name==k and file_hash(path/k)==v,'verified final published package member '+k)
    for k,v in PARTS.items():need(file_hash(path/k)==v,'exact actual raw compressed part '+k)
    manifest={line.split()[1]:line.split()[0]for line in (path/'RAW-PARTS-4057.sha256').read_text().splitlines()};need(manifest==PARTS,'exact complete raw compressed roster and ordered parts')
    h=hashlib.sha256()
    for k in PARTS:
        with (path/k).open('rb')as f:
            for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    need(h.hexdigest()==GZ,'exact assembled compressed raw digest')
    h=hashlib.sha256();n=0;lines=0
    with io.BufferedReader(Parts([path/k for k in PARTS]))as stream,gzip.GzipFile(fileobj=stream,mode='rb')as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b);n+=len(b);lines+=b.count(b'\n')
    need(h.hexdigest()==RAW and n==200682074 and lines==5005,'actual complete independent4057 lossless raw bytes')
    x=json.loads((path/'audit-4057.json').read_text());c=json.loads((path/'cross-cohort-prereg-check.json').read_text())
    need(x['seed']==4057 and x['raw_sha']==RAW and x['complete']and x['structural_pass'] and x['strict_held_acquisition_gate'] and x['actual_W_path_matched'] and x['stock_parity'] and not x['structural_errors']and x['terminal']['status']=='COMPLETE'and x['terminal']['same_owner'] and not x['terminal']['release_permitted'] and set(x['restored'])=={'stock','key_only','source_cue','common_cue_sham'},'independent actual complete native structural and hidden acquisition strict gate')
    need(c['seeds']==[4051,4057] and c['disjoint_all_badges'] and c['disjoint_all_participants'] and c['disjoint_exact_raw_and_BPE_sources'] and c['strict_gate_unchanged'] and not(set(c['badges_4051'])&set(c['badges_4057'])) and not(set(c['participants_4051'])&set(c['participants_4057'])),'independent disjoint cohorts, not seed-only')
    strata=('pair_only','grammar_only','both');m=x['metrics'];held={arm:sum(v[s]['acquired']for s in strata)for arm,v in m.items()};paired={arm:sum(v[s]['both_acquired']for s in strata)for arm,v in m.items()}
    w=x['dose'];diff=abs(w['source_cue']['actual_W_path']-w['common_cue_sham']['actual_W_path'])/max(w['source_cue']['actual_W_path'],w['common_cue_sham']['actual_W_path'])
    need(held=={'stock':8,'key_only':12,'source_cue':18,'common_cue_sham':15} and paired=={'stock':0,'key_only':0,'source_cue':8,'common_cue_sham':5} and diff<=.05 and all(m['source_cue'][s]['both_acquired']>=1 and all(m['source_cue'][s]['acquired']>=m[a][s]['acquired']for a in m)for s in strata),'independent explicit hidden counts and bounded actual W dose')
    return dict(seed=4057,raw_sha=RAW,gzip_sha=GZ,raw_bytes=n,lines=lines,independent_disjoint_cohorts=True,held_acquired=held,both_acquired_pairs=paired,W_relative_diff=diff,approved_scope='exposed4051 mechanism-only native own-role first cue, read-only after fixed ordinary training; no independent efficacy or release',release_permitted=False)
@contextlib.contextmanager
def narrow_approval(proof):
    need(type(proof)is dict and proof.get('raw_sha')==RAW and proof.get('gzip_sha')==GZ and proof.get('seed')==4057 and proof.get('raw_bytes')==200682074 and proof.get('lines')==5005 and proof.get('independent_disjoint_cohorts') is True and proof.get('held_acquired')=={'stock':8,'key_only':12,'source_cue':18,'common_cue_sham':15} and proof.get('both_acquired_pairs')=={'stock':0,'key_only':0,'source_cue':8,'common_cue_sham':5} and proof.get('W_relative_diff')==0.014332240900561571 and proof.get('release_permitted')is False and not v19.APPROVED_INDEPENDENT_REPLICATION,'strict new separate prospective observed gate only')
    # Deliberately process-local; do not edit the existing immutable file.
    approved=MappingProxyType(dict(proof));v19.APPROVED_INDEPENDENT_REPLICATION=approved
    try:yield approved
    finally:
        need(v19.APPROVED_INDEPENDENT_REPLICATION is approved,'foreign replaced experimental approval')
        v19.APPROVED_INDEPENDENT_REPLICATION={}
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--donor',type=Path,required=True);p.add_argument('--replication',type=Path,required=True);p.add_argument('--verify-only',action='store_true');p.add_argument('--run-mechanism-only',action='store_true');p.add_argument('--include-held',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--seconds',type=int,default=2400);a=p.parse_args()
    a.repo=a.repo.resolve();a.assets=a.assets.resolve();a.donor=a.donor.resolve();a.replication=a.replication.resolve()
    pins=exact_v19_sources();h,prior=v19.imports(a);proof=verify_actual4057(a.replication);v19.verify_only(a,h,prior)
    if a.verify_only:
        need(not a.run_mechanism_only and a.out is None,'verification only no native owner');print(json.dumps(dict(stage='V19A_NARROW_APPROVAL_PREFLIGHT',pins=pins,actual4057=proof,owner_created=False,standalone_v19_activation=False,mechanism_entry_requires_explicit_owner_slot=True),sort_keys=True));return
    need(a.run_mechanism_only and a.out is not None,'explicit assigned narrow mechanism-only native owner slot')
    with a.out.open('xb')as handle,gzip.GzipFile(filename='',mode='wb',fileobj=handle,mtime=0,compresslevel=3)as g:
        n=0
        def emit(z):
            nonlocal n
            r=(json.dumps(z,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode();n+=len(r);need(n<=1024**3,'bounded raw receipts');g.write(r);g.flush()
        try:
            emit(dict(stage='v19a_verified_narrow_approval',actual4057=proof,pins=pins,own_authority_only=True,pos_after_zero_untouched=True,release_permitted=False))
            with narrow_approval(proof):
                v19.run(a,h,emit,v19.ACTIVATION)
            emit(dict(stage='terminal',status='V19A_MECHANISM_COMPLETE_EXACT_RESTORE',approval_closed=True,release_permitted=False))
        except BaseException as e:emit(dict(stage='terminal',status='FAIL',error=str(e),release_permitted=False));raise
if __name__=='__main__':main()
