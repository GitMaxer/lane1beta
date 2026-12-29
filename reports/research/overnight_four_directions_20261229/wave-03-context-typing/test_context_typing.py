import copy
from probe import gate,receipt,residual,rank,cos

def row(i,v,t):
 return {'ids':[i],'q':v,'clock':[t,t,t]}
def samples():
 a=[row(1,[1.,0.],1),row(2,[0.,1.],2),row(3,[0.,0.],3)]
 b=[row(2,[0.,1.],1),row(1,[1.,0.],2),row(3,[0.,0.],3)]
 owners={7:{'source':[3],'receipt':receipt(a)},9:{'source':[3],'receipt':receipt(b)},11:{'source':[4],'receipt':[[1],[2],[4]]}}
 return a,b,owners
def test_same_source_different_order():
 a,b,o=samples()
 assert a[-1]['ids']==b[-1]['ids']
 assert gate([9,7,11],o,a)==7
 assert gate([7,9,11],o,b)==9
def test_no_direct_lookup():
 a,b,o=samples()
 assert gate([9],o,a) is None
 assert gate([7],o,a) is None
def test_duplicate_owners_fail_closed():
 a,b,o=samples();o[12]=copy.deepcopy(o[7])
 assert gate([7,9,12],o,a) is None
def test_wrong_history_and_unknown_source():
 a,b,o=samples();a[0]['ids']=[10]
 assert gate([7,9,11],o,a) is None
 a[-1]['ids']=[50]
 assert gate([7,9,11],o,a) is None
def test_missing_clock_and_reordered_without_clock():
 a,b,o=samples()
 assert gate([7,9],o,a[1:]) is None
 a[0],a[1]=a[1],a[0]
 assert receipt(a) is None
 assert gate([7,9],o,a) is None
def test_no_mixed_clocks():
 a,b,o=samples();a[2]['clock'][1]+=1
 assert receipt(a) is None
def test_leading_irrelevant_event_not_used():
 a,b,o=samples()
 assert gate([9,7],o,[row(15,[1.,1.],0),*a])==7
def test_order_contrast_sign():
 a,b,o=samples()
 assert cos(residual(a),residual(b)) < -.99999
 assert residual(a[1:]) is None
def test_ties_and_degenerate_context():
 assert rank({1:.8,2:.8}) is None
 assert rank({1:.8,2:.79})==1
 assert cos([0.,0.],[1.,0.]) is None
def test_unique_same_source_not_in_candidate_pool():
 a,b,o=samples()
 assert gate([11],o,a) is None

def test_count_certificate_no_owner_ids_and_no_return_absent():
 from scale import counts,count_gate
 a,b,o=samples();m=counts(o)
 assert set(m.values())=={1}
 assert count_gate([7],o,a,m)==7
 assert count_gate([9],o,a,m) is None
 assert count_gate([],o,a,m) is None
def test_count_certificate_duplicate_even_outside_returned():
 from scale import counts,count_gate
 a,b,o=samples();o[12]=copy.deepcopy(o[7]);m=counts(o)
 assert count_gate([7],o,a,m) is None
def test_count_gate_unknown_clock_rejected():
 from scale import counts,count_gate
 a,b,o=samples();m=counts(o);a[1]['clock'][1]+=1
 assert count_gate([7,9],o,a,m) is None
def test_count_gate_missing_multiplicity_fails():
 from scale import count_gate
 a,b,o=samples()
 assert count_gate([7,9],o,a,{}) is None
def test_count_ledger_stale_counterexample_not_a_safety_guarantee():
 from scale import counts,count_gate
 a,b,o=samples();stale=counts(o);o[12]=copy.deepcopy(o[7])
 # A stale uniqueness count can incorrectly certify one of two owners.
 # Integration must couple the count ledger and live owner transaction.
 assert count_gate([7],o,a,stale)==7
 assert count_gate([7],o,a,counts(o)) is None
