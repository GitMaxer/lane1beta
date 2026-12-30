import copy,json
from pathlib import Path
import pytest
from audit_projection import report, hidden, cold
def data():return json.loads(Path(__file__).with_name('evidence_projection.json').read_text())
def test_actual_summary_recomputed():
    r=report(data());assert r['hidden']['4051']['strict'] and r['hidden']['4057']['strict'] and not r['hidden']['4057-4x512']['strict']
    c=r['cold']['total'];assert (c['cases'],c['aligned'],c['winner_equal'],c['base_first_spikes'],c['scale_first_spikes'])==(128,503,6,46345,91987)
    assert all(v['panels']['final-A']['exact']==24 and v['panels']['final-B']['exact']==0 for v in r['phase'].values())
    assert r['release_permitted'] is False
def test_duplicate_pair_refused():
    d=data()['hidden']['4051'];p=d['arms']['source_cue']['both']['pairs'];p[1]=copy.deepcopy(p[0])
    with pytest.raises(ValueError,match='pair partition'):hidden(d)
def test_availability_cannot_pass():
    d=data()['hidden']['4051'];d['arms']['source_cue']['both']['eventful']=7
    with pytest.raises(ValueError,match='availability'):hidden(d)
def test_tied_scale_cannot_claim_strict():
    d=data()['hidden']['4057-4x512'];d['strict']=True
    with pytest.raises(ValueError,match='strict acquisition'):hidden(d)
def test_missing_stage_or_unmatched_frame_refused():
    d=data()['cold'];del d['arms']['source_cue'][0]['same_hash']['first_presented']
    with pytest.raises(ValueError,match='stage inventory'):cold(d)
    d=data()['cold'];d['arms']['source_cue'][0]['frames'][1][0][0]+=1
    with pytest.raises(ValueError,match='clock continuity'):cold(d)
