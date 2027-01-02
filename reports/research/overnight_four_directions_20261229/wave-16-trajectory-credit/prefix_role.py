"""Research ordered response prefix cue. Empty/one explicit previous cue parity."""
import torch
import torch.nn.functional as F
import inspect,textwrap,types
def ordered_prefix(vectors,last):
    if len(vectors)<=1:return last
    if any(v.shape!=last.shape or not torch.isfinite(v).all() for v in vectors):raise ValueError('prefix geometry')
    # Preserve causal order with recency-indexed permutation. All terms are actual
    # already observed token vectors, not a future token or target label.
    z=F.normalize(vectors[0].to(last).flatten(),dim=0)
    for v in vectors[1:]:
        z=F.normalize(z.roll(1)+F.normalize(v.to(last).flatten(),dim=0),dim=0)
    if not bool(torch.isfinite(z).all()):raise ValueError('prefix result')
    return z.reshape_as(last)
def variant(original):
    f=original.__func__;src=textwrap.dedent(inspect.getsource(f));needle='mesh_base_inputs.append(previous[-1])'
    assert src.count(needle)==1
    changed=src.replace(needle,'mesh_base_inputs.append(wave16_prefix(prefix_vectors, previous[-1]))')
    ns=dict(f.__globals__,wave16_prefix=ordered_prefix);exec(compile(changed,'<wave16-ordered-prefix>','exec'),ns)
    return types.MethodType(ns[f.__name__],original.__self__)
