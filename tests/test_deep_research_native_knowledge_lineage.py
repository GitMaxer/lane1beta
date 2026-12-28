"""Cross-session history only, actual native source observations in each journal."""
from dataclasses import replace
import pytest

from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.deep_research.native_knowledge_archive import encode_archive,decode_archive
from tools.probes.deep_research.native_knowledge_lineage import KnowledgeLineage,StreamAnchor
from test_deep_research_native_knowledge_journal import Fixture,KEY,OTHER
from test_deep_research_native_knowledge_archive import fresh_for


def freeze(f):
    raw,pin=encode_archive(f.j.audit(expected_head=f.j.head),expected_head=f.j.head)
    return decode_archive(raw,expected_pin=pin)


def append(c,h):
    return c.append(h,anchors=c.required_anchors(h,expected_head=c.head),
                    expected_head=c.head,expected_pin=h.pin)


def test_real_local_observations_cross_session_corrections_withdrawals_and_global_clock():
    f=Fixture();a,=f.commit(f.write("A",17));b,=f.commit(f.write("B",18))
    c0=KnowledgeLineage.empty();h1=freeze(f);c1=append(c0,h1)
    g=Fixture()
    # A new content revision; B genuinely re-observed, then withdrawn in
    # the new native session. Both B events are explicit local transactions.
    a2,=g.commit(g.write("A",18,begin=4,end=8))
    b2,=g.commit(fresh_for(g,b,value=18))
    tomb,=g.commit(g.write("B",91,begin=6,operation="retract",previous=b2.version_sha256))
    h2=freeze(g);anchors=c1.required_anchors(h2,expected_head=c1.head)
    assert anchors==(StreamAnchor(KEY,"A",a2.version_sha256,a.version_sha256),
                     StreamAnchor(KEY,"B",b2.version_sha256,b.version_sha256))
    c2=c1.append(h2,anchors=anchors,expected_head=c1.head,expected_pin=h2.pin)
    assert c2.transactions==5 and c2.row_count==5 and c2.links[-1].transaction_offset==2
    assert c1.transactions==2 and c0.row_count==0
    def p(t,tx):return c2.project(KEY,valid_at=t,known_at=tx,expected_head=c2.head)
    assert p(5,2).status=="conflict"
    assert p(5,3).status=="agreement"
    assert p(6,5).versions==(a2.version_sha256,tomb.version_sha256)
    assert p(6,5).value_sha256==data_sha256((18,))
    assert p(8,5).versions==(a.version_sha256,tomb.version_sha256)
    assert p(8,5).value_sha256==data_sha256((17,))
    assert p(5,0).status=="unknown"
    assert not p(5,5).execution_permitted and not hasattr(c2,"qualify")
    assert a.claim.native_episode_id==a2.claim.native_episode_id  # scoped local IDs can repeat


def test_cross_session_anchor_expected_head_and_pin_strict_atomicity():
    f=Fixture();a,=f.commit(f.write("A",17));h1=freeze(f);c=append(KnowledgeLineage.empty(),h1)
    g=Fixture();b,=g.commit(g.write("A",18));h2=freeze(g)
    anchor,=c.required_anchors(h2,expected_head=c.head)
    for wrong in ((),(replace(anchor,previous_global_version=None),),
                  (replace(anchor,first_local_version=a.version_sha256),)):
        with pytest.raises(ValueError,match="ancestry"):
            c.append(h2,anchors=wrong,expected_head=c.head,expected_pin=h2.pin)
    with pytest.raises(ValueError):c.append(h2,anchors=(anchor,),expected_head=c.genesis,expected_pin=h2.pin)
    with pytest.raises(ValueError):c.append(h2,anchors=(anchor,),expected_head=c.head,expected_pin=h1.pin)
    assert c.transactions==1 and c.row_count==1 and c.project(KEY,valid_at=0,known_at=1,expected_head=c.head).versions==(a.version_sha256,)
    with pytest.raises(ValueError):append(c,h1)


def test_same_content_later_source_step_accepted_but_reused_or_incompatible_refused():
    f=Fixture();a,=f.commit(f.write("A",17));c=append(KnowledgeLineage.empty(),freeze(f))
    good=Fixture();b,=good.commit(fresh_for(good,a,value=17))
    d=append(c,freeze(good));assert d.transactions==2
    for step,tick in [(0,a.binding.observed_tick),(2,a.binding.observed_tick+2)]:
        g=Fixture();g.commit(fresh_for(g,a,step=step,tick=tick,value=17))
        with pytest.raises(ValueError,match="chronology"):append(c,freeze(g))
    # A later local observation cannot reopen a prior already-consumed step.
    g=Fixture();g.commit(fresh_for(g,a,value=17))
    with pytest.raises(ValueError,match="chronology"):append(d,freeze(g))


def test_generation_order_or_tampered_link_refused():
    f=Fixture();f.commit(f.write("A",17));g=Fixture();g.commit(g.write("A",18))
    c=append(append(KnowledgeLineage.empty(),freeze(f)),freeze(g))
    a,b=c.links
    for links,hs in (((b,a),c.histories),((a,replace(b,transaction_offset=100)),c.histories),
                     ((a,replace(b,head="a"*64)),c.histories),(c.links,tuple(reversed(c.histories)))):
        with pytest.raises(ValueError):KnowledgeLineage(c.genesis,links,hs)
    with pytest.raises(ValueError):c.project(KEY,valid_at=0,known_at=3,expected_head=c.head)
    with pytest.raises(ValueError):c.project(KEY,valid_at=True,known_at=2,expected_head=c.head)


def test_multikey_batch_preserved_as_one_global_transaction_and_unknown():
    f=Fixture()
    a=f.write("A",17);b=f.write("A",18,key=OTHER)
    f.commit(a,b)
    c=append(KnowledgeLineage.empty(),freeze(f));assert c.transactions==1
    assert c.project(OTHER,valid_at=0,known_at=0,expected_head=c.head).status=="unknown"
    assert c.project(KEY,valid_at=0,known_at=1,expected_head=c.head).status=="agreement"
    assert c.project(OTHER,valid_at=0,known_at=1,expected_head=c.head).status=="agreement"
    g=Fixture();g.commit(g.write("A",19,key=OTHER));d=append(c,freeze(g))
    assert d.transactions==2 and d.row_count==3
    assert d.project(KEY,valid_at=0,known_at=2,expected_head=d.head).value_sha256==data_sha256((17,))
    assert d.project(OTHER,valid_at=0,known_at=2,expected_head=d.head).value_sha256==data_sha256((19,))


def test_empty_generation_and_same_session_extension_cannot_fork():
    f=Fixture();c=KnowledgeLineage.empty()
    with pytest.raises(ValueError,match="empty"):append(c,freeze(f))
    a,=f.commit(f.write("A",17));d=append(c,freeze(f))
    f.commit(f.write("A",18,previous=a.version_sha256))
    with pytest.raises(ValueError,match="reused"):append(d,freeze(f))


def test_cross_session_all_withdrawn_never_revives_old_assertion():
    f=Fixture();a,=f.commit(f.write("A",17));c=append(KnowledgeLineage.empty(),freeze(f))
    g=Fixture();b,=g.commit(fresh_for(g,a,value=17))
    d,=g.commit(g.write("A",91,operation="retract",previous=b.version_sha256))
    c2=append(c,freeze(g))
    p=c2.project(KEY,valid_at=0,known_at=3,expected_head=c2.head)
    assert p.status=="withdrawn" and p.value_sha256 is None and p.versions==(d.version_sha256,)
    assert c2.project(KEY,valid_at=0,known_at=1,expected_head=c2.head).versions==(a.version_sha256,)
