from dataclasses import replace
import numpy as np,pytest
from .directory import *
P='a'*64;Q='b'*64;E='c'*64;N='d'*64
def test_collision_and_row_pin():
 x=np.arange(64,dtype=np.float32);y=x+1;a=Registration(P,Q,E,N,0,row_pin(x),Q);b=Registration(Q,P,E,N,1,row_pin(y),P);d=Directory();d=d.register(a,expected=d.sha,actual_row=x,namespace=N);d=d.register(b,expected=d.sha,actual_row=y,namespace=N)
 kw=dict(source_sha=P,source_plan=Q,encoder_sha=E,namespace=N,expected=d.sha,actual_rows=[x,y]);assert d.resolve(**kw)['row']==0 and not d.resolve(**kw)['fact_authority']
 assert d.resolve(**(kw|{'source_sha':Q}))['row'] is None
 assert d.resolve(**(kw|{'actual_rows':[x+1,y]}))['status']=='stale_actual_row'
 assert d.resolve(**(kw|{'expected':P}))['status']=='stale_directory'
 c=replace(b,row=0,row_sha=row_pin(x));d2=d.register(c,expected=d.sha,actual_row=x,namespace=N);assert d2.resolve(**(kw|{'expected':d2.sha}))['status']=='shared_row_unresolved'
 with pytest.raises(ValueError):d.register(a,expected=P,actual_row=x,namespace=N)
 with pytest.raises(ValueError):d.register(a,expected=d.sha,actual_row=y,namespace=N)
