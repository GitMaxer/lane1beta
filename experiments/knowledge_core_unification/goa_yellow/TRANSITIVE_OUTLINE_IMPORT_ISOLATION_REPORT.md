# Test-only native-import isolation correction

Whole-suite prior assertion falsely rejected legitimate preexisting
torch/ziwago imports from unrelated stock tests. Change captures exact
preexisting native-prefixed module name set **before** outline test setup
imports and rejects any new names in teardown. Original test source SHA
d6bc494581bd278bd527a38aca9d257e8093b5fe8d91d77939d28c80b86af597
preserved as historical frozen copy. Corrected test SHA
18c2ec1ae7c060821a567c17158a473c0ee3a5d0fbe81bc8f52bc8cf19652801.

This is not a relaxation of independently isolated proof: new separate
test SHA d6a2f82f485d26633d26a625b37b6c7c43b00b8591abff6930a3c84022ead9ab
invokes fresh CPython -I -B qualified package process, asserts zero
native-prefixed modules before qualified test import, immediately after
test import and after all five actual pinned HKB tests pass without skips.
Exact parent-imported pytest distribution origin passed explicitly for
nonstandard CPU dependency installations, plus only declared eligible
dependency paths; qualified package root takes precedence, no package-local
top-level alias. Verified separate source-only parent 6/6 incl fresh test,
and parent using only stock_runtime_deps 1/1 strict fresh child.
Initial dependency path omission in draft isolated test correctly failed
and was fixed before freeze. No production module change.

Additional real preexisting torch2.14.1+cpu diagnostic imported actual
torch before the patched tests, observed 786 torch/native-prefixed names
before and after (0 new), 5/5 actual HKB tests passed. Temporarily inserting
one explicitly synthetic new module name after setup caused teardown to
reject; remove it restored guard. This is a guard test, no physical ticks.
