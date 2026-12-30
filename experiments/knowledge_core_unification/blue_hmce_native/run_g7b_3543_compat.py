#!/usr/bin/env python3
"""One pre-training harness arity repair for frozen G7b v2 runner.

The first invocation produced 16 pristine pre reads then failed before
`ar.train` entered: actual pinned function takes 7 positional arguments,
v2 supplied the extra already independently obtained native verifier `nr`.
Fresh same declared seed/source/arms; original v2 source untouched. Forward
only the seven actual pinned arguments and restore function afterwards.
"""
import inspect,hashlib
from pathlib import Path
import run_provenance_native_v2 as runner

if __name__=='__main__':
    expected='e0311d69c9fcbd84e4b17835dc90e3905fe2bc2dcc9f3424a52ac20ba40d0256'
    assert hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest()==expected,'exact frozen G7b v2 runner'
    ar=runner.rn.ar;original=ar.train
    assert list(inspect.signature(original).parameters)==['core','TokenizedDialogPair','rows','wave','scope','emit','guard'],'exact pinned actual train signature'
    def compatible(core,Pair,rows,wave,scope,emit,nr,guard):
        return original(core,Pair,rows,wave,scope,emit,guard)
    ar.train=compatible
    try:runner.main()
    finally:ar.train=original
