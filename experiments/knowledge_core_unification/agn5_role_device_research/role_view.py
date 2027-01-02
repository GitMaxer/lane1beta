"""Specialized source view: role pair (O,R,OR) vs context complement.
Fixed typed lane semantics are existing AGN input, not a learned answer/role.
Only physical actual delivered coordinates are read; no missing reconstruction,
no change to contact budget or source. Test if role-oriented physical event
trajectory becomes less sensitive to unrelated third-role context.
"""
import numpy as np
from contact_readout import direction
from causal_swap_search import SearchAdapter
VIEWS={'full':(0,1,2,3,4,5,6),'role':(0,1,3),'context':(2,4,5,6),'role_sham':(2,4,5)}
def view_direction(alpha,branch,ff,contacts,mix,view):
 mask=np.zeros(7,bool);mask[list(VIEWS[view])]=True;delta=np.where(mask,branch,0.);c=contacts*mask[:,None];return direction(alpha,delta,ff,c,mix)
class ViewAdapter(SearchAdapter):
 def __init__(self,*args,view,**kw):
    if view not in VIEWS:raise ValueError('unknown source view')
    super().__init__(*args,source_fn=lambda a,b,f,c,m:view_direction(a,b,f,c,m,view),**kw);self.view=view
