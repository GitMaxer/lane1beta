import copy
import pytest
from ledger import Ledger,key,before_write
from byte_window import occurrence
from ziwago.memory.hippocampus import _provenance_adjacent,_chronology_key,_chronology_conflicts
from collections import Counter
def occ(offset,sha='a',cursor=20,row=b'line'):
 return occurrence(sha*64,cursor,row,offset)
def add(l,o,n=2,final=False,before=0,tick=10):
 c=l.plan(o,n,final,before,tick);l.commit(o,n,final,before,tick,c);return c
def pair(a,b):
 return _provenance_adjacent(a,b,1,Counter(_chronology_key(c) for c in (a,b) if c),_chronology_conflicts([a,b]))
def test_interleaving_and_cross_source_namespace():
 l=Ledger('pass')
 a=add(l,occ(0),before=0,tick=10)
 b=add(l,occ(0,'b'),before=10,tick=20)
 a1=add(l,occ(2),before=20,tick=30)
 b1=add(l,occ(2,'b'),before=30,tick=40)
 assert pair(a,a1) and pair(b,b1) and not pair(a,b1)
def test_gap_and_reverse_start_new_segments():
 l=Ledger('pass')
 a=add(l,occ(0),tick=10);b=add(l,occ(4),before=10,tick=20)
 c=add(l,occ(2),before=20,tick=30)
 d=add(l,occ(6),before=30,tick=40)
 assert [x['step'] for x in (a,b,c,d)]==[0,0,0,0] and len({x['trajectory_id'] for x in (a,b,c,d)})==4
def test_duplicate_breaks_active_segment():
 l=Ledger('pass');a=add(l,occ(0),tick=10);assert add(l,occ(0),before=10,tick=20) is None
 b=add(l,occ(2),before=20,tick=30);assert b['step']==0 and not pair(a,b)
def test_two_occurrences_identical_bytes_distinct_cursor():
 l=Ledger('pass');a=add(l,occ(0),tick=10);b=add(l,occ(0,cursor=40),before=10,tick=20)
 assert a['trajectory_id']!=b['trajectory_id']
def test_pass_namespace():
 assert add(Ledger('pass1'),occ(0))['trajectory_id']!=add(Ledger('pass2'),occ(0))['trajectory_id']
def test_final_does_not_extend():
 l=Ledger('pass');a=add(l,occ(0),final=True);b=add(l,occ(2),before=10,tick=20);assert b['step']==0 and not pair(a,b)
def test_plan_pure_and_stale_commit():
 l=Ledger('pass');a=l.plan(occ(0),2,False,0,10);assert not l.seen and not l.last
 bad=dict(a,tick=11)
 with pytest.raises(ValueError):l.commit(occ(0),2,False,0,10,bad)
 assert not l.seen
 l.commit(occ(0),2,False,0,10,a)
 with pytest.raises(ValueError):l.commit(occ(2),2,False,0,20,l.plan(occ(2),2,False,10,20))
@pytest.mark.parametrize('bad',[dict(corpus_sha='Z'*64),dict(row_cursor=True),dict(window_offset=-1),dict(row_sha='z'*64)])
def test_bad_occurrence(bad):
 with pytest.raises(ValueError):key(dict(occ(0),**bad))
@pytest.mark.parametrize('n,final,b,t',[(0,False,0,10),(2,0,0,10),(2,False,10,10),(2,False,-1,10)])
def test_bad_clock(n,final,b,t):
 with pytest.raises(ValueError):Ledger('p').plan(occ(0),n,final,b,t)
def observed():
 q=dict(before=0,after=2,hashes=['ec','dg','ca3','ctx'])
 credits=[]
 for i,t in enumerate((5,6)):
  receipt=dict(pair_id='a',target_position=i,target_token_id=t,prefix_ids=[5,6][:i],event_id='e',window_offset=0,event_position=i)
  credits.append(dict(receipt=receipt,before=2+i*4,after=6+i*4,frames=list(range(3+i*4,7+i*4))))
 r=dict(query=q,credits=credits,event=dict(event_id='e',window_offset=0),before=0)
 s=dict(tick=10,onset_hashes=q['hashes'],receipt=credits[-1]['receipt'])
 return r,s
def test_prewrite():
 r,s=observed();assert before_write(r,[5,6],s)
@pytest.mark.parametrize('field',['clock','target','prefix','event','frame','onset','receipt'])
def test_prewrite_tampering(field):
 r,s=observed()
 if field=='clock':s['tick']=11
 elif field=='target':r['credits'][0]['receipt']['target_token_id']=9
 elif field=='prefix':r['credits'][1]['receipt']['prefix_ids']=[9]
 elif field=='event':r['credits'][1]['receipt']['event_position']=4
 elif field=='frame':r['credits'][0]['frames']=[3,4,7,8]
 elif field=='onset':s['onset_hashes']=['other']
 else:s['receipt']=dict(s['receipt'],pair_id='bad')
 assert not before_write(r,[5,6],s)
