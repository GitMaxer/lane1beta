"""M323 owner-scoped current lexical path field lease (research only).
Full qualified read verified once on admission. While a consumer holds a
lease scope, the lexical, corpus and path owners' RLocks protect the current
source versions. Exact cue/context fingerprint and immutable bytes required.
No external authority, no fact/action admission, no hostile same-process
or reentrant publisher guarantee. A reentrant publication is detected.
"""
from contextlib import contextmanager
from hashlib import sha256
import numpy as np
from .lexical_path_field import LexicalPathField,PathFieldReceipt

def cue_pin(word,context):
    if type(context)is not tuple or len(context)>32:raise ValueError('bounded context cues')
    h=sha256();h.update(len(context).to_bytes(4,'little'))
    for value in (word,)+context:
        x=np.asarray(value,dtype='<f8')
        if x.shape!=(64,) or not np.isfinite(x).all():raise ValueError('finite native64 cue')
        h.update(x.tobytes())
    return h.hexdigest()

class LexicalFieldLease:
    def __init__(self,field,receipt,word,context,*,expected_lexical,expected_paths):
        if type(field)is not LexicalPathField or type(receipt)is not PathFieldReceipt:raise ValueError('qualified field receipt')
        self._field=field;self._lex=field.authority.lexical;self._corpus=self._lex.base;self._paths=field.authority.paths;self._cue=cue_pin(word,context);self._lex_pin=expected_lexical;self._path_pin=expected_paths;self._closed=False
        with self._lex._lock,self._corpus._lock,self._paths._lock:
            if not field.verify(receipt,word,context,expected_lexical=expected_lexical,expected_paths=expected_paths):raise ValueError('current full field verification required')
            if receipt.field.flags.writeable:raise ValueError('immutable field required')
            self._receipt=receipt
    def _current(self):return not self._closed and self._lex.current(self._lex_pin) and self._paths.pin()==self._path_pin
    @contextmanager
    def current(self,field,word,context):
        if field is not self._field or cue_pin(word,context)!=self._cue:
            yield None;return
        with self._lex._lock,self._corpus._lock,self._paths._lock:
            if not self._current():yield None;return
            yield self._receipt.field
            if not self._current():raise RuntimeError('source publication inside read scope')
    def close(self):
        with self._lex._lock,self._corpus._lock,self._paths._lock:self._closed=True
