"""Optional independent adversarial test of authorized local real archive."""
import json,os,tempfile
from pathlib import Path
import pytest
from experiments.knowledge_core_unification.yellow.y634.gate import gate

@pytest.fixture(scope='module')
def paths():
    p=os.environ.get('Y634_PRIOR_ARCHIVE');r=os.environ.get('Y634_RETRY_ARCHIVE')
    if not p or not r:pytest.skip('authorized local native audit required')
    return Path(p),Path(r)

def check_reject(paths,fn):
    prior,retry=paths;x=json.loads(retry.read_bytes());fn(x)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'mutated.json';p.write_text(json.dumps(x))
        with pytest.raises((ValueError,AssertionError,KeyError)):gate(prior,p)

def test_valid(paths):assert gate(*paths)['current_source_attempts']==0

def test_other_error(paths):check_reject(paths,lambda x:x.__setitem__('error','ValueError: current physical mismatch'))

def test_hidden_current_scope(paths):check_reject(paths,lambda x:x.__setitem__('diag',{}))

def test_held_attempt(paths):check_reject(paths,lambda x:x.__setitem__('held',[{}]))

def test_bridge_numeric_change(paths):check_reject(paths,lambda x:x['B_bridge'].__setitem__('old_output_max_drift',1.0))

def test_historical_values_change(paths):check_reject(paths,lambda x:x['historical_A']['carrier'][0]['receipt'].__setitem__('values','00'))

def test_compact_actual_summary():
    p=Path(__file__).parent
    a=json.loads((p/'28693.audit.json').read_text())
    assert a['physical_ticks']==393 and a['preview_ticks']==286 and a['diag_journal_exact_rows']==495
    assert a['attempted_sources']==a['qualified_sources']==2 and a['bridge_provenance_comparison_exact']
    assert not a['physical_authority'] and not a['production_activation'] and not a['energy_authority']
    assert [s['control_observed'] for s in a['sources']]==[12,12]
    assert [s['alternate_observed'] for s in a['sources']]==[16,16]
    assert all(s['actual_old_prefix_bitwise'] and s['complete_field'] and not s['physical_authority'] for s in a['sources'])
    assert sum(s['archive_full_owner_exact_rows'] for s in a['sources'])==0
    assert sum(s['actual_selected_parity'] for s in a['sources'])==7
