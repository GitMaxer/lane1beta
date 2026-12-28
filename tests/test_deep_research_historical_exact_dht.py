"""Pure detached differential tests, no native owner or storage."""
import dataclasses
import math
import random

import pytest

from tools.probes.deep_research.historical_exact_dht import (
    HistoricalExactDHT, HistoricalLimits, HistoricalRow,
)

SOURCE="a"*64


def snapshot(rows,*,shards=2,blocks=8,block_len=7,limits=HistoricalLimits(),source=SOURCE):
    return HistoricalExactDHT(rows,source_receipt_sha256=source,shards=shards,
                             blocks=blocks,block_len=block_len,limits=limits)


def oracle(rows,q,bl,k):
    """Independent literal scalar complete scan, no packed helpers."""
    n=len(q[0])
    result=[]
    for row in rows:
        accum=0.;hits=0
        for s,(u,v) in enumerate(zip(q,row.original_codes,strict=True)):
            if s==1:
                inactive=round(.5*(bl-1))
                a={j for j,x in enumerate(u) if x!=(inactive+3*j)%bl}
                b={j for j,x in enumerate(v) if x!=(inactive+3*j)%bl}
                union=a|b
                sim=len(a&b)/len(union) if union else 0.
            else:
                sim=sum(int(a==b) for a,b in zip(u,v,strict=True))/n
            if sim>=.25:
                accum+=sim*(1.+.05*row.salience)
                hits+=1
        if hits:
            result.append((row.episode_id,accum,hits))
    return tuple(sorted(result,key=lambda r:(-r[1],r[0]))[:k])


def code(rng,s,n,bl):
    return tuple(tuple(rng.randrange(bl) for _ in range(n)) for _ in range(s))


@pytest.mark.parametrize("s,n,bl",[(1,8,1),(2,8,3),(4,16,7),(4,32,64),(3,17,255),(4,256,256)])
def test_randomized_complete_scalar_exact_and_dedup(s,n,bl):
    rng=random.Random(5861+s+n+bl)
    rows=tuple(HistoricalRow(3*i,code(rng,s,n,bl),
                             (-1.,-0.,0.,.6,20.)[i%5]) for i in range(24))
    q=tuple(code(rng,s,n,bl) for _ in range(7))+(rows[0].original_codes,rows[0].original_codes)
    h=snapshot(rows,shards=s,blocks=n,block_len=bl)
    for k in (1,5,50):
        a=h.query_window(q,expected_snapshot_sha256=h.snapshot_sha256,top_k=k)
        b=h.query_window(q,expected_snapshot_sha256=h.snapshot_sha256,top_k=k,deduplicate=True)
        assert a.receipts==b.receipts
        assert b.unique==len(set(q)) and b.scored_residents==len(set(q))*len(rows)
        assert a.scored_residents==len(q)*len(rows)
        assert a.historical_only and not a.execution_permitted
        for query,receipt in zip(q,b.receipts,strict=True):
            assert receipt.hits==oracle(rows,query,bl,k)
            assert receipt.historical_only and not receipt.execution_permitted
            assert h.validate_historical_receipt(query,receipt)


def test_ties_inactive_dg_and_signed_zero_historical_receipts():
    inactive=tuple((round(.5*6)+3*i)%7 for i in range(8))
    q=((0,)*8,inactive)
    rows=(HistoricalRow(2,q,-0.),HistoricalRow(19,q,0.))
    h=snapshot(rows)
    r=h.query(q,expected_snapshot_sha256=h.snapshot_sha256)
    assert r.hits==((2,1.,1),(19,1.,1))
    equal=snapshot(rows)
    # Deliberately equal historical content, NOT proof that any owner lives.
    assert equal.snapshot_sha256==h.snapshot_sha256
    assert equal.validate_historical_receipt(q,r)
    changed=snapshot((HistoricalRow(2,q,0.),rows[1]))
    assert changed.snapshot_sha256!=h.snapshot_sha256
    with pytest.raises(ValueError):changed.validate_historical_receipt(q,r)
    other=snapshot(rows,source="b"*64)
    with pytest.raises(ValueError):other.validate_historical_receipt(q,r)
    with pytest.raises(ValueError):h.validate_historical_receipt(q,dataclasses.replace(r,receipt_sha256="0"*64))
    with pytest.raises(ValueError):h.validate_historical_receipt(q,dataclasses.replace(r,hits=r.hits[::-1]))


def test_empty_history_and_joint_work_refusal_before_scoring(monkeypatch):
    q=((0,)*8,(1,)*8)
    h=snapshot(())
    assert h.query(q,expected_snapshot_sha256=h.snapshot_sha256).hits==()
    rows=tuple(HistoricalRow(i,q,1.) for i in range(4))
    # score work for one unique query: 4 rows*2 shards*3 bits=24.
    h=snapshot(rows,limits=HistoricalLimits(max_score_work=24))
    b=h.query_window((q,q),expected_snapshot_sha256=h.snapshot_sha256,deduplicate=True)
    assert b.score_work==24 and b.scored_residents==4
    def never(*args,**kwargs):
        raise AssertionError("score called before joint work refusal")
    monkeypatch.setattr(HistoricalExactDHT,"_score",never)
    with pytest.raises(ValueError,match="joint score work"):
        h.query_window((q,q),expected_snapshot_sha256=h.snapshot_sha256)


@pytest.mark.parametrize("kind",["id_order","duplicate","float_id","bool_symbol","noncanonical_list",
                                "bad_symbol","bad_salience","int_salience","source","geometry",
                                "resident_cap","symbol_cap","descriptor_cap"])
def test_malformed_snapshot_refusal(kind):
    q=((0,)*8,(1,)*8)
    rows=(HistoricalRow(2,q,1.),)
    kw={}
    if kind=="id_order":rows=(HistoricalRow(3,q,1.),HistoricalRow(2,q,1.))
    elif kind=="duplicate":rows=(rows[0],rows[0])
    elif kind=="float_id":rows=(HistoricalRow(2.,q,1.),)
    elif kind=="bool_symbol":rows=(HistoricalRow(2,((True,)*8,q[1]),1.),)
    elif kind=="noncanonical_list":rows=(HistoricalRow(2,[q[0],q[1]],1.),)
    elif kind=="bad_symbol":rows=(HistoricalRow(2,((7,)*8,q[1]),1.),)
    elif kind=="bad_salience":rows=(HistoricalRow(2,q,float("nan")),)
    elif kind=="int_salience":rows=(HistoricalRow(2,q,1),)
    elif kind=="source":kw["source"]=""
    elif kind=="geometry":kw["blocks"]=7
    elif kind=="resident_cap":
        rows=(rows[0],HistoricalRow(3,q,1.));kw["limits"]=HistoricalLimits(max_residents=1)
    elif kind=="symbol_cap":kw["limits"]=HistoricalLimits(max_symbols=15)
    elif kind=="descriptor_cap":kw["limits"]=HistoricalLimits(max_index_bytes=4096)
    with pytest.raises(ValueError):snapshot(rows,**kw)


@pytest.mark.parametrize("kind",["query_count","result_count","query_symbols","bad_query","wrong_snapshot","bad_k","bad_dedup"])
def test_query_preflight_refusal(kind):
    q=((0,)*8,(1,)*8)
    rows=(HistoricalRow(2,q,1.),HistoricalRow(3,q,1.))
    opts={}
    if kind=="query_count":opts["limits"]=HistoricalLimits(max_queries=1)
    elif kind=="result_count":opts["limits"]=HistoricalLimits(max_hits=3)
    elif kind=="query_symbols":opts["limits"]=HistoricalLimits(max_symbols=32)
    h=snapshot(rows,**opts);qs=(q,q);kw=dict(expected_snapshot_sha256=h.snapshot_sha256,top_k=2)
    if kind=="query_symbols":qs=(q,q,q)
    elif kind=="bad_query":qs=(q,((0.,)*8,q[1]))
    elif kind=="wrong_snapshot":kw["expected_snapshot_sha256"]="0"*64
    elif kind=="bad_k":kw["top_k"]=True
    elif kind=="bad_dedup":kw["deduplicate"]=1
    with pytest.raises(ValueError):h.query_window(qs,**kw)


def test_receipt_rejects_numeric_equal_typed_byte_tamper():
    q=((0,)*8,(1,)*8)
    h=snapshot((HistoricalRow(1,q,-20.),))
    r=h.query(q,expected_snapshot_sha256=h.snapshot_sha256)
    assert r.hits[0][1]==0.
    eid,_,hits=r.hits[0]
    with pytest.raises(ValueError):
        h.validate_historical_receipt(q,dataclasses.replace(r,hits=((eid,-0.,hits),)))
    with pytest.raises(ValueError):
        h.validate_historical_receipt(q,dataclasses.replace(r,hits=((True,0.,hits),)))
