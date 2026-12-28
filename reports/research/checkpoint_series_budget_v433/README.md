# V433 authenticated checkpoint series total budget

Bound total serialized metadata and payload before append, commit only after check. Individual frame decode bounded and keyframe depth limited. Unit [tests](tests.txt) verify exact random access, corrupted archive and decoded size refusal, total budget rejection leaves original series unchanged. No new native clock evidence; actual source depth experiments V431/V432 include this check.
