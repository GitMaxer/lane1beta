# A40 · Multiple contextual modes per lexical type

Real EWT FIT occurrence context vectors in learned local chart; top160
types selected by FIT frequency, no POS in fitting. Source sentence
halves fit/CAL disjoint; choose K1..4 via fixed .03 reconstruction
penalty. Actual held occurrence POS only evaluation; scope types with
multiple held POS categories each≥2, ≥6 occurrences. Three new
chart seeds10301..3, 513 repeated type/corpus panels, 36726 occurrence
evaluations (same corpora & repeated seeds, not distinct population).
Mean geometry same-vs-different POS pair cosine AUC .6324.
Single centroid NMI/ARI0; fixed2 NMI .2081 ARI .1786;
fixed4 .2334/.1348; adaptive mean1.93 centers .1918/.1688.
Context-specific geometry can separate some supplied syntactic roles,
but adaptive K did not beat fixed2. POS is not a semantic sense label.
