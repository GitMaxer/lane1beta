"""Hard stock page-reference quote precondition for one paused cooperative owner.

The quote is an upper bound on page-reference materialization, not CPU/time.
Exact reviewed source bytes plus actual currently loaded count-bearing stock
functions must match. This is not a Python sandbox, nor a protection against
a malicious callback that mutates and restores code between checks.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import CodeType, FunctionType
import importlib
import sys

_PINS = {
    'ziwago.memory.native_knowledge_core':
        'ffc50b78098bac4bec36b0c4b31872f734acae64e7238c61de94fa5cec8b15dd',
    'ziwago.memory.native_knowledge_coordinates':
        '9d786174c8b97adf3182226557b23e0abfdc5da736d8843053f8bef605d1f439',
    'ziwago.memory.native_knowledge_port':
        '4b5602dd544b60ffa30dc7e12c7f64e6419ecd99a65ad696faa374da41e373e9',
}
_CORE, _COORD, _PORT = tuple(_PINS)
# Explicit call graph, including geometry helpers which are not counted as
# inventory materializations in the reviewed implementation. Source pin
# catches future transitive source edits; current code checks the exposed call
# path and directly invoked numeric/property dependencies.
_FUNCTIONS = {
    _CORE: ('NativeKnowledgeCore.pages','Layout.pairs','Layout.slices','Layout.names',
            'Page.fingerprint','HarmonicCode.fingerprint','HarmonicCode.__post_init__',
            'frozen','digest','number','integer'),
    _COORD: ('CoordinateView._guard','CoordinateView._geometry','CoordinateView._page',
             'CoordinateView._field','CoordinateView.compose','CoordinateView.validate',
             '_seal','_reference','plan_role_read'),
    _PORT: ('Lane.__post_init__','lanes'),
}
_VIEW_NAMES = ('_guard','_geometry','_page','_field','compose','validate')

def _code_tree(code):
    for item in code.co_consts:
        if isinstance(item, CodeType):
            yield item
            yield from _code_tree(item)

@lru_cache(maxsize=3)
def _expected(source, filename):
    # Same interpreter and optimize setting as the running stock import.
    code=compile(source, filename, 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    return {getattr(c,'co_qualname',c.co_name):c for c in _code_tree(code)}

def _source(module, pin):
    try:
        f=Path(module.__file__)
        if f.suffix!='.py' or f.stat().st_size>256*1024:
            raise ValueError('unsupported stock source location')
        b=f.read_bytes()
    except (AttributeError, OSError, TypeError) as e:
        raise ValueError('hard native inventory cap requires pinned stock source bytes') from e
    if sha256(b).hexdigest()!=pin:
        raise ValueError('hard native inventory cap unsupported stock source ABI')
    return b, str(f)

def _function(module, name):
    v=module
    for part in name.split('.'):
        v=vars(v).get(part)
        if v is None:
            raise ValueError('hard native inventory cap missing stock executable ABI')
    if type(v) is property:
        v=v.fget
    if type(v) is not FunctionType:
        raise ValueError('hard native inventory cap unsupported stock executable ABI')
    return v

class NativeInventoryABI:
    """Optional hard-cap guard. No bank.pages access or inventory scan.

    A source-upgraded integrator must review the new complete call graph,
    then revise the explicit source pins and proof of quote. Default/no-cap
    diagnostics retain prior behavior but are not an ABI-qualified hard cap.
    """
    def __init__(self, bank, view=None):
        self.bank=bank;self.view=view
        self.modules={name:importlib.import_module(name) for name in _PINS}
        self.codes={}
        self.objects={}
        for name,mod in self.modules.items():
            source,path=_source(mod,_PINS[name])
            expected=_expected(source,path)
            for attr in _FUNCTIONS[name]:
                f=_function(mod,attr)
                if f.__code__!=expected.get(attr) or f.__globals__ is not vars(mod):
                    raise ValueError('hard native inventory cap unsupported stock executable ABI')
                self.codes[name,attr]=(f,f.__code__)
        core=self.modules[_CORE];coord=self.modules[_COORD];port=self.modules[_PORT]
        for module, name, obj in (
                (core,'NativeKnowledgeCore',core.NativeKnowledgeCore),
                (core,'Layout',core.Layout),(core,'Page',core.Page),
                (core,'HarmonicCode',core.HarmonicCode),(core,'Activation',core.Activation),
                (coord,'CoordinateView',coord.CoordinateView),(coord,'HarmonicCode',core.HarmonicCode),
                (coord,'Activation',core.Activation),(coord,'Lane',port.Lane),
                (coord,'number',core.number),(coord,'digest',core.digest),
                (port,'HarmonicCode',core.HarmonicCode),
                (port,'number',core.number),(port,'Lane',port.Lane)):
            if vars(module).get(name) is not obj:
                raise ValueError('hard native inventory cap foreign stock executable ABI')
            self.objects[module,name]=obj
        self.check()

    def check_source(self):
        for name,mod in self.modules.items():
            _source(mod,_PINS[name])
        self.check()

    def check(self):
        core=self.modules[_CORE];coord=self.modules[_COORD]
        if (type(self.bank) is not core.NativeKnowledgeCore or
                type(self.bank.capacity) is not int or self.bank.capacity<1 or
                type(self.bank._pages) is not dict or len(self.bank._pages)>self.bank.capacity or
                type(self.bank.layout) is not core.Layout):
            raise ValueError('hard native inventory cap unsupported stock inventory ABI')
        if self.view is not None and (type(self.view) is not coord.CoordinateView or
                self.view._bank is not self.bank or any(n in vars(self.view) for n in _VIEW_NAMES)):
            raise ValueError('hard native inventory cap unsupported stock coordinate ABI')
        if any(sys.modules.get(name) is not mod for name,mod in self.modules.items()):
            raise ValueError('hard native inventory cap changed stock module ABI')
        for (name,attr),(fn,code) in self.codes.items():
            f=_function(self.modules[name],attr)
            if f is not fn or f.__code__ is not code:
                raise ValueError('hard native inventory cap changed stock executable ABI')
        for (module,attr),obj in self.objects.items():
            if vars(module).get(attr) is not obj:
                raise ValueError('hard native inventory cap changed stock executable ABI')
