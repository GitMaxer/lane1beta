"""Reuse actual Wave17 verified writer with real native public event observations."""
import inspect,textwrap
from actual import train
from event_live import public_observe
from event_receipt import event_key
s=textwrap.dedent(inspect.getsource(train))
a="observed=[seal(observe(c,hf,txt)) for txt in history] if history else [];onset=clock(c)+1\n    if observed:assert validated(observed,onset,v)==list(history) or tuple(validated(observed,onset,v))==tuple(history)"
b="observed=[public_observe(o,c,hf,txt) for txt in history] if history else [];onset=clock(c)+1\n    if observed:assert event_key(observed,onset,v)==tuple(history)"
assert s.count(a)==1
ns=dict(train.__globals__,public_observe=public_observe,event_key=event_key);exec(compile(s.replace(a,b),'<wave18-public-observed-trainer>','exec'),ns);train_public=ns['train']
