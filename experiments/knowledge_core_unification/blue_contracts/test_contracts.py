import dataclasses,sys,json
from pilot_scope import LiteralOccurrence,Registry,PoleRow
from alias_ledger import Ledger,Ground
from event_row_scope import EventScope
from path_scope import PathScope
from contracts import qualified_event,qualified_path
from hardened_scopes import ValidatedEventScope,ValidatedPathScope
import numpy as np
class Owner:pass
def receipt(scope,raw,literal,role,cls,sid='s',suffix=''):
 b=literal.encode();i=raw.index(b)
 return LiteralOccurrence(scope,sid,0,sid+':'+role+suffix,raw,i,i+len(b),role,cls,literal)
def reg(*rs):
 r=Registry()
 for x in rs:r.add(x)
 return r
def main():
 outcome={}
 raw=b'At north hall, Jack gave a note to Emma.'
 scope='note_transfer_v1|event_location:north'
 p=receipt(scope,raw,'Jack','giver','person');w=receipt(scope,raw,'north','event_context','place')
 r=reg(p,w);assert qualified_event(r,p,w);outcome['event_exact']='PASS'
 # Malformed receipt is an actual registry-current record, not forged bytes.
 wrong=receipt(scope,raw,'north','untyped_context','object');r2=reg(p,wrong);o=Owner();s=EventScope(o,r2,{'s':wrong},'scope_only')
 v=np.zeros(64,dtype=np.float32);v[0]=1;row=PoleRow(p,v)
 outcome['existing_event_scope_accepts_current_wrong_class_map']=bool(s.current_event(p))
 assert not qualified_event(r2,p,wrong);assert not ValidatedEventScope(o,r2,{'s':wrong},'scope_only').eligible_rows(o,(row,),p);outcome['validator_rejects_wrong_context_type']='PASS'
 r.revoke(w.occurrence_id);assert not qualified_event(r,p,w);outcome['event_revocation']='PASS'
 raw2=b'Jack sent a note. It was stamped then filed then sealed.'
 sc='note_transfer_v1|route:stamped/filed/sealed';p2=receipt(sc,raw2,'Jack','giver','person');steps=tuple(receipt(sc,raw2,x,'step-'+str(i),'relation_step')for i,x in enumerate(('stamped','filed','sealed')))
 r=reg(p2,*steps);assert qualified_path(r,p2,steps);outcome['ordered_path_exact']='PASS'
 assert not qualified_path(r,p2,steps[::-1]);outcome['ordered_path_reversal']='PASS'
 o=Owner();s=PathScope(o,r,{'s':steps[::-1]},'static')
 outcome['existing_path_scope_accepts_current_reversed_step_map']=bool(s.current_path(p2));assert not ValidatedPathScope(o,r,{'s':steps[::-1]},'static').eligible_rows(o,(PoleRow(p2,v),),p2)
 r.revoke(steps[1].occurrence_id);assert not qualified_path(r,p2,steps);outcome['step_revocation']='PASS'
 g=Ground('Jack','id1','g1','a');alias=Ground('John','id1','g1','b')
 assert Ledger([g,g]).resolve('Jack')is None;outcome['duplicate_alias_group_refused']='PASS'
 assert Ledger([g,dataclasses.replace(g,group='g2',occurrence='c')]).resolve('Jack')=='id1';outcome['two_independent_ground_groups']='PASS'
 assert Ledger([g,dataclasses.replace(g,group='g2',occurrence='c'),dataclasses.replace(g,opaque='id2',group='g3',occurrence='d')]).resolve('Jack')is None;outcome['conflicting_ground_refused']='PASS'
 try:Ledger([g,dataclasses.replace(g,opaque='id2')])
 except ValueError:outcome['duplicate_ground_occurrence_conflict']='PASS'
 else:raise AssertionError
 print(json.dumps(outcome,indent=2))
if __name__=='__main__':main()
