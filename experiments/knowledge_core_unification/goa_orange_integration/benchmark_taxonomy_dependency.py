"""Actual official GTDB/NCBI records, explicit dependency/time boundary."""
import argparse,csv,gzip,hashlib,json,tarfile
from pathlib import Path
from collections import Counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import EVENT,QUERY,encode
from .direct_alternative_atlas import current_direct_alternatives
from .dependency_group_guard import guard_current_dependencies

META_SHA='cf2bb46db5e731034c527e243c194720834f593daac87a177bf3033565a91c6c'
GTDB_SHA='c89ca02f3c824c7c143132857fcf791f3b5015e7c59c2303765d8e11f5f44876'
NCBI_SHA='33155b57e7c291845d2393c4f0a81f74c3809db694be63153ba9df2dd835b6b8'
GROUP='gtdb-ncbi-known-dependency'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        while chunk:=f.read(1<<20):h.update(chunk)
    return h.hexdigest()

def lineage(text):
    return {p[:1]:p[3:]for p in text.split(';')if len(p)>3 and p[1:3]=='__'}

def load_metadata(meta,tax):
    if sha(meta)!=META_SHA or sha(tax)!=GTDB_SHA:raise ValueError('official GTDB pinned archive mismatch')
    with gzip.open(tax,'rt')as f:official=dict(line.rstrip('\n').split('\t')for line in f)
    with gzip.open(meta,'rt')as f:rows=list(csv.DictReader(f,delimiter='\t'))
    assert len({r['accession']for r in rows})==len(rows)==len(official)
    for r in rows:assert r['gtdb_taxonomy']==official[r['accession']]
    return rows

def ncbi_direct_genus(path,taxids):
    if sha(path)!=NCBI_SHA:raise ValueError('official NCBI pinned archive mismatch')
    nodes={};genera=set()
    with tarfile.open(path,'r:gz')as t:
        f=t.extractfile('nodes.dmp')
        for line in f:
            a,b,rank,*_=line.rstrip(b'\n').split(b'\t|\t')
            taxid=int(a);parent=int(b)
            if taxid in taxids:nodes[taxid]=(parent,rank)
            if rank==b'genus':genera.add(taxid)
        needed={parent for parent,rank in nodes.values()if rank==b'species'and parent in genera}
        names={}
        f=t.extractfile('names.dmp')
        for line in f:
            a,name,unique,kind=line.rstrip(b'\t|\n').split(b'\t|\t')
            taxid=int(a)
            if taxid in needed and kind==b'scientific name':
                text=name.decode('utf-8')
                if taxid in names and names[taxid]!=text:raise ValueError('duplicate scientific name')
                names[taxid]=text
    result={taxid:names[parent]for taxid,(parent,rank)in nodes.items()if rank==b'species'and parent in names}
    return result,dict(requested=len(taxids),found_nodes=len(nodes),direct_species_to_genus=len(result),unique_direct_genera=len(names))

def ident(label):return 'taxon:'+hashlib.sha256(label.encode()).hexdigest()[:32]
def event(subject,target,ctx,time,source,event_id,rank):
    return encode(dict(version=EVENT,origin='external',source=source,revision=0,group=GROUP,event=event_id,scope='taxonomy-explicit',context=ctx,time=time,predicate='assigned_'+rank,
        left=subject,right=ident(target),present=True,before={},after={},intervals={}))

def query(subject,ctx,time,rank):
    return encode(dict(version=QUERY,scope='taxonomy-explicit',context=ctx,time=time,provenance='taxonomy-snapshot',cue64=[0.]*64,micro={},uncertain=False,
        orientations=[dict(predicate='assigned_'+rank,from_role='genome',identity=subject,to_role='taxon',confidence=.9)]))

def actual_fixture(sample,a_time,b_time,rank):
    acc,a,b=sample;subject='genome:'+acc;ns='taxaudit:'+hashlib.sha256((acc+rank+str(a_time)+str(b_time)).encode()).hexdigest()[:20]
    body=KnowledgeBody(ns,tuple(sorted({subject,ident(a),ident(b)})),{'assigned_'+rank:('genome','taxon')})
    # Explicit contexts are the actual two classification views; collapsed
    # context is diagnostic of discarding source/version, not a new fact.
    body.write(event(subject,a,'view-a',a_time,'a:context','edge-a',rank));body.write(event(subject,b,'view-b',b_time,'b:context','edge-b',rank))
    body.write(event(subject,a,'diagnostic-collapse',0,'a:collapsed','collapsed',rank));body.write(event(subject,b,'diagnostic-collapse',0,'b:collapsed','collapsed',rank))
    raw=body.dumps();results=[]
    for ctx,time in (('view-a',a_time),('view-b',b_time),('diagnostic-collapse',0)):
        q=query(subject,ctx,time,rank);x=current_direct_alternatives(body,namespace=ns,packet=q)
        guard=guard_current_dependencies(body,namespace=ns,packet=q,dependency_map=((GROUP,'shared-dependency'),))
        assert x.source_status==guard.source_status and not x.alternatives and not guard.execution_permitted and body.dumps()==raw
        expected='conflict'if ctx=='diagnostic-collapse'and a!=b else 'insufficient_evidence'
        assert x.source_status==expected,(rank,ctx,x.source_status,expected)
        results.append((x.source_status,guard.status,x.source_bytes))
    return results

def run(meta,tax,ncbi):
    rows=load_metadata(meta,tax)
    taxids={int(r['ncbi_species_taxid'])for r in rows if r['ncbi_species_taxid'].isdigit()}
    direct,ncbi_counts=ncbi_direct_genus(ncbi,taxids);comparisons={}
    for rank,symbol in (('phylum','p'),('family','f'),('genus','g')):
        cases=[]
        for r in rows:
            a=lineage(r['gtdb_taxonomy']).get(symbol);b=lineage(r['ncbi_taxonomy']).get(symbol)
            if a and b:cases.append((r['accession'],a,b))
        comparisons['same_release_'+rank]=(cases,220,220,rank)
    for kind in ('ncbi_drift','gtdb_current'):
        cases=[]
        for r in rows:
            t=r['ncbi_species_taxid'];a=lineage(r['ncbi_taxonomy']if kind=='ncbi_drift'else r['gtdb_taxonomy']).get('g')
            b=direct.get(int(t))if t.isdigit()else None
            if a and b:cases.append((r['accession'],a,b))
        comparisons[kind]=(cases,220,20270102,'genus')
    summary={};rng=np.random.default_rng(26401)
    for name,(cases,ta,tb,rank)in comparisons.items():
        agree=[x for x in cases if x[1]==x[2]];diff=[x for x in cases if x[1]!=x[2]]
        samples=[agree[i]for i in rng.permutation(len(agree))[:24]]+[diff[i]for i in rng.permutation(len(diff))[:24]]
        counts=Counter();source_bytes=0
        for case in samples:
            for j,(status,guard,nbytes)in enumerate(actual_fixture(case,ta,tb,rank)):
                counts[('fused_'if j==2 else 'separate_')+status]+=1;source_bytes+=nbytes
        summary[name]=dict(matched=len(cases),agree=len(agree),different=len(diff),actual_hkb_cases=len(samples),actual_reads=6*len(samples),source_bytes_alternatives=source_bytes,counts=dict(counts))
    return dict(gtdb_metadata_sha=META_SHA,gtdb_taxonomy_sha=GTDB_SHA,ncbi_taxdump_sha=NCBI_SHA,ncbi_acquisition='2027-01-02 UTC',gtdb_release='R220 2024',metadata_rows=len(rows),ncbi_direct=ncbi_counts,comparisons=summary,caveat='Exact labels and explicit species taxid direct parent only. GTDB uses NCBI as reference, no independent-witness claim. NCBI current vs historical release different observation contexts/time; fused conflict is diagnostic of erased context, not a scientific error. Ephemeral HKB with same dependency group, no authority or native operation.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--metadata',type=Path,required=True);p.add_argument('--taxonomy',type=Path,required=True);p.add_argument('--ncbi',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(a.metadata,a.taxonomy,a.ncbi),indent=2))
