"""Exact two-stage optimistic pruning for fixed actual edge/branch/tonic
candidate set. No activation authority. Candidate callbacks are separate
stock-current probe and active-current preview; uncalled outcomes never
observed. Lex objective is Y574, no new cost metric or steering."""
from fractions import Fraction as F
def ident(s):return tuple(s['subset']),tuple(s['edge'])
def key(s,tonic):return (-len(s['subset']),F(*s['mass']),tonic,F(*s['edge_cost']),*ident(s))
def select(specs,probe,active):
 if len({ident(s) for s in specs})!=len(specs):raise ValueError('duplicate current exact candidate')
 for s in specs:
  if not s['subset'] or tuple(s['subset'])!=tuple(sorted(set(s['subset']))) or F(*s['mass'])<=0 or F(*s['edge_cost'])<0:raise ValueError('invalid fixed candidate')
 ordered=sorted(specs,key=lambda s:key(s,0));best=None;best_key=None;proof=[]
 for s in ordered:
  lb=key(s,0)
  if best_key is not None and lb>=best_key:
   proof.append(dict(id=ident(s),status='skip_stock_and_active',bound_tonic=0));continue
  p=probe(s)
  if p['status']=='partial_or_missing_refusal':
   proof.append(dict(id=ident(s),status='stock_probe_refusal'));continue
  if p['status']!='prepared_full_conditional' or type(p['minimum_units']) is not int or p['minimum_units']<0:raise ValueError('actual staged current local receipt required')
  n=p['minimum_units'];lb=key(s,n)
  if n==0:
   if not p.get('zero_result'):raise ValueError('actual zero-tonic stock result required')
   r=p['zero_result'];kind='stock_result'
  else:
   if p.get('zero_result') is not None:raise ValueError('positive plan cannot be qualified by stock probe')
   if best_key is not None and lb>=best_key:
    proof.append(dict(id=ident(s),status='skip_active_after_stock',bound_tonic=n));continue
   r=active(s,p);kind='active_result'
  if r['status'] not in ('qualified','refused'):raise ValueError('actual candidate result')
  proof.append(dict(id=ident(s),status=kind,qualification=r['status'],bound_tonic=n))
  if r['status']=='qualified':
   if type(r['cost_tonic']) is not int or r['cost_tonic']!=n or F(*r['cost_branch'])!=F(*s['mass']) or ident(r)!=ident(s) or F(*r['edge_cost'])!=F(*s['edge_cost']):raise ValueError('actual qualified costs must equal prescribed current plan')
   if best_key is None or lb<best_key:best=r;best_key=lb
 return best,proof
