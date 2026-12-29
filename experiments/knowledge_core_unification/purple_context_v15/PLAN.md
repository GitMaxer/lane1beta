# P15 — isolate the context × speech-phase interaction
P09 three contexts: full centering improved source and native read
distinguishability, and content margin, yet complete answers 2/12 vs
raw 7/12. Seed4113 center first token correct 4/6, no learned EOS,
no eventful true-prefix stop. Hypothesize strong context contrast
helps onset selection but conflicts with continuation events and
learned stop. Paired follow-up on SAME exposed P09 seeds 4111/4113,
same source declarations, fixed six lessons×4 rounds and physical
window, no target/teacher signal to geometry. Two new arms:
center only at actual onset (position==0), raw at continuation;
reverse control raw at onset, center only at continuation.
Both retain original joint phase .65 angular transport, same role and
operation and actual query residual, original native prefix-dependent x;
not a new stop feature, no EOS bias/mask or teacher conditioned phase.
Actual position determined by native _language_token_components with
committed prefix (training actual teacher-forcing separate). Compare
to completed exact P09 raw and both-centered arms on identical fixtures.
Report content selection, eventful reached continuation, actual learned
EOS, exact, physical context/read and credit. Since these one-token
fact answers all need EOS after one token, a positive result only
supports phase-specific source routing on this fixture, not general
semantic stopping or longer sequences. A prospective mixed-length
corpus is required before any default candidate.
