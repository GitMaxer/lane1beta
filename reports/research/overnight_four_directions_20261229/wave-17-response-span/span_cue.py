"""Explicit stable prefix reference, no alteration of native position or memory votes."""
import inspect,textwrap,types
import torch
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER
from layout import raw,exact
from prefix_role import ordered_prefix
from probe import sha

def byte_ids(core,b):
    vocab={v:k for k,v in core._id_to_token_raw.items() if len(v)==1}
    return [vocab[_GPT2_BYTE_ENCODER[x]] for x in b]

def reference(core,prefix,last,arm):
    if not prefix or arm=='native':return last
    b=raw(core._id_to_token_raw,list(prefix))
    if arm=='canonical_last':
        try:ids=exact(b.decode('utf-8','strict'))
        except UnicodeDecodeError:ids=byte_ids(core,b)
        assert raw(core._id_to_token_raw,ids)==b
        return core.get_vec64(ids[-1]).to(last)
    if arm=='ordered_byte':
        vs=[core.get_vec64(i).to(last) for i in byte_ids(core,b)]
        return ordered_prefix(vs,vs[-1])
    raise ValueError('unknown reference')

def variant(original,arm,records):
    f=original.__func__;src=textwrap.dedent(inspect.getsource(f));needle='mesh_base_inputs.append(previous[-1])';assert src.count(needle)==1
    def hook(core,prefix,last):
        v=reference(core,prefix,last,arm)
        records.append(dict(prefix=list(prefix),bytes_hex=raw(core._id_to_token_raw,list(prefix)).hex(),native_sha=sha(last),reference_sha=sha(v),shape=list(v.shape),norm=float(v.norm())))
        return v
    changed=src.replace(needle,'mesh_base_inputs.append(wave17_reference(self, prefix, previous[-1]))')
    ns=dict(f.__globals__,wave17_reference=hook);exec(compile(changed,'<wave17-span-reference>','exec'),ns)
    return types.MethodType(ns[f.__name__],original.__self__)
