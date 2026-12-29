from test_occurrence import cores,receipt
from occurrence import reverse
from typed import typed_view
def test_same_type_schema_not_same_identity(cores):
 a,b=[typed_view(receipt(cores[0],t)) for t in ('doctor follows pilot','pilot follows doctor')]
 assert a['schema']==b['schema']=='person follows person'
 assert a['schema_sha']==b['schema_sha'] and a['source_sha']!=b['source_sha']
 assert reverse((' '+a['schema']).encode(),a['edits'])==b' doctor follows pilot'
 assert reverse((' '+b['schema']).encode(),b['edits'])==b' pilot follows doctor'
def test_repeated_filler_has_two_occurrences(cores):
 a=typed_view(receipt(cores[0],'doctor follows doctor'))
 assert a['schema']=='person follows person' and len(a['edits'])==2 and a['edits'][0]['occurrence']!=a['edits'][1]['occurrence']
def test_unknown_stays_untyped(cores):
 a=typed_view(receipt(cores[0],'dancer follows baker'))
 assert a['schema']=='dancer follows baker' and not a['edits']
def test_conflicting_overlap_deferred(cores):
 a=typed_view(receipt(cores[0],'archive red valve status'));assert a['schema']=='archive red valve status' and a['deferred_indices']==[0,1]
def test_order_independent(cores):
 a,b=[typed_view(receipt(c,'archive 猫 follows 狗')) for c in cores];assert a==b
def test_canonical_present_does_not_invent(cores):
 a=typed_view(receipt(cores[0],'doctor follows person'));assert a['schema']=='doctor follows person' and not a['edits']
