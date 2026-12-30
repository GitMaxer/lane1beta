"""Bound the actual source-only dose by true native token position."""
import contextlib,functools,math
from credit import req
ARMS={
 "off":("off",.125,.125),
 "sham0125":("sham",.125,.125),
 "sham065":("sham",.65,.65),
 "true01875":("context",.1875,.1875),
 "true065":("context",.65,.65),
 "onset065":("context",.65,.125),
 "continuation065":("context",.125,.65),
}
@contextlib.contextmanager
def qualified_phase(rt,lp,hook,onset,continuation):
    req(all(type(v)is float and math.isfinite(v)and .125<=v<=.65 for v in (onset,continuation)),"predeclared bounded phase gain")
    original=rt.NativeTokenScope.scope
    @contextlib.contextmanager
    @functools.wraps(original)
    def scope(s):
        with original(s):
            core=s.core();native=core._language_token_components
            @functools.wraps(native)
            def components(q,prefix,pos,*args,**kw):
                req(type(pos)is int and pos>=0 and len(prefix)==pos and s.frame is None,"actual current native position")
                before=lp.ANGLE
                req(before==.125,"competing context dose")
                lp.ANGLE=onset if pos==0 else continuation
                try:return native(q,prefix,pos,*args,**kw)
                finally:lp.ANGLE=before
            with hook(core,"_language_token_components",components):yield
    rt.NativeTokenScope.scope=scope
    try:yield
    finally:
        req(rt.NativeTokenScope.scope is scope and lp.ANGLE==.125,"phase scope ownership")
        rt.NativeTokenScope.scope=original
