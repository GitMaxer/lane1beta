# V477 exact tensor history shared-storage guard

A distinct transpose view can share backing storage even with zero offset. Version V474 preserved strides and object identity but did not preserve distinct shared-storage aliases. Refuse such nonempty shared backing before mutation, instead of making an approximate restoration; exact repeated same-object aliases remain supported. Four focused tests pass, including atomic append refusal with old archive hash unchanged. No native clock in this unit phase. [Focused tests](tests.txt).
