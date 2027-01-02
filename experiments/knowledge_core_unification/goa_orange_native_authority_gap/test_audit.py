"""Reject attempts to turn separate valid source receipts into a grant."""
from dataclasses import replace
from pathlib import Path
import tempfile
import pytest
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from .witness import setup_external,run_pair
from .audit import audit_unbound


def test_audit_never_accepts_raw_address_or_unvalidated_native_page():
    b,m,states,a,z,q,qb=setup_external(28461)
    with pytest.raises(ValueError):audit_unbound(m,q.address,None,None)
    with pytest.raises(ValueError):audit_unbound(m,replace(q,pins=q.pins[:1]),None,None)


def test_actual_native_carrier_stays_unbound_after_external_revision_and_revocation():
    # Separate repeat of first fixed witness as a true physical regression.
    with tempfile.TemporaryDirectory()as d:r=run_pair(28461,13711,n4._root(d))
    assert r['status']=='unbound_confirmed'and r['native_bank_unchanged']and r['native_lease_still_valid_after_revoke']
    for key in ('initial','foreign','same_value_revision','restored_foreign'):
        x=r[key];assert x['geometry_equal']and x['status']=='geometry_equal_but_source_unbound'and not x['joined_authority']and not x['execution_permitted']
    assert not r['different_relation_revision']['geometry_equal']and r['relation_revision_evidence']['groups']==2
    assert r['refusal']['stale_external_packet']and r['refusal']['revoked_issue']and r['refusal']['foreign_native_lease']
