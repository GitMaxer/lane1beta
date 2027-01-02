"""Independent exact archive and paired old/new ledger verification."""
import gzip
import hashlib
import json
from pathlib import Path

P=Path(__file__).parent

def load(name):
    return json.loads(gzip.decompress((P/name).read_bytes()))

def test_gy44_exact_archives():
    entries=json.loads((P/'GY44_BENCHMARK_ARCHIVES.json').read_text())
    assert len(entries)>=14 and len({r['archive'] for r in entries})==len(entries)
    for r in entries:
        blob=(P/r['archive']).read_bytes();raw=gzip.decompress(blob)
        assert len(blob)==r['archive_size'] and len(raw)==r['original_size']
        assert hashlib.sha256(blob).hexdigest()==r['archive_sha256']
        assert hashlib.sha256(raw).hexdigest()==r['original_sha256']

def test_actual_author_paired_baseline_and_fresh_distinct_maps():
    x=load('U16_AUTHORED_GRAPH_RESULTS.json.gz');y=load('U16_AUTHORED_GRAPH_FIXED_RESULTS.json.gz')
    assert x['reference_pins']==y['reference_pins']==62 and x['authored_maps']==y['authored_maps']==23
    assert len(x['panels'])==len(y['panels'])==210
    cases=old_arms=loss=post=component=0
    for a,b in zip(x['panels'],y['panels']):
        assert {k:v for k,v in a.items() if k!='rows'}=={k:v for k,v in b.items() if k!='rows'}
        assert len(a['rows'])==len(b['rows'])==8
        for old,new in zip(a['rows'],b['rows']):
            cases+=1;old_arms+=len(old['arms']);post+=new['fixed_post'];component+=new['fixed_component']
            assert all(new['arms'][m]==v for m,v in old['arms'].items())
            assert all(new[k]==v for k,v in old.items() if k!='arms')
            aa=new['arms'];f=aa['fixed'];s=aa['seeded'];p=aa['fixed_post'];c=aa['fixed_component']
            if f['L'] is not None and s['L'] is not None:loss+=s['L']<f['L']
            for prior,cur in ((f,p),(p,c)):
                if prior['L'] is not None:assert cur['L']==prior['L'] and cur['U']<=prior['U']
                if prior['complete']:assert cur['complete']
    assert (cases,old_arms,loss,post,component)==(1680,8400,106,64,288)
    rows=[r for seed in (330201,330229,331103,331137) for r in load(f'GY44_FIXED_GRAPH_{seed}.json.gz')['rows']]
    assert len(rows)==1792 and len({r['world'] for r in rows})==140
    assert len({(r['seed'],r['family'],r['n'],r['world']) for r in rows})==224
    assert sum(r['used']['fp'] for r in rows)==224 and sum(r['used']['fc'] for r in rows)==379
    for r in rows:
        aa=r['arms']
        for old,new in (('fixed','fixed_post'),('fixed_post','fixed_component'),('seeded','seeded_post'),('seeded_post','seeded_component')):
            a,b=aa[old],aa[new]
            if a['L'] is not None:assert b['L']==a['L'] and b['U']<=a['U']
            if a['complete']:assert b['complete']
    prior={r['world'] for name in ('POST_K3_RESULTS.json.gz','COMPONENT_K3_RESULTS.json.gz','SEED_REUSE_RESULTS.json.gz','CLIQUE_K3_BOUND_RESULTS.json.gz') for r in load(name)}
    unique={r['world'] for r in rows}
    assert len(unique&prior)==68 and len(unique-prior)==72
    novel=[r for r in rows if r['world'] not in prior]
    assert len(novel)==576 and sum(r['used']['fp'] for r in novel)==102 and sum(r['used']['fc'] for r in novel)==113
