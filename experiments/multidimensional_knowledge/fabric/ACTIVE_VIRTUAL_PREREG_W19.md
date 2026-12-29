# W19 active acquisition of multidimensional relations
Fresh six seeds 9203,9209,9221,9227,9239,9241; 12 axes×16 known values;
six relation families p=5: sparse three axes, single axis rare value
(only one value changes), dense all axes, piecewise interaction, constant,
opposed hidden context. Random output relabeling per family; actual source
reveals two observed endpoint receipts per selected coordinate only.
Fit budgets 64,96,128,181,256, qualification128 separate combos,
512 final unseen test combos. Distinct test and qualification source
coordinates; every arm same observation budget (per relation separately,
not a shared acquisition stream). Compare random general row-span model,
anchored one-axis rank sweep (guaranteed full incidence rank181), and
adaptive observed-dependency sweep with sparse hypothesis:
- fixed anchor plus 2 predeclared distinct alternatives for every axis
  (25 receipts); identify an observed varying axis if any actual response
  differs from anchor under same other coordinates. No role oracle.
- fill all unobserved values of observed varying axes, round-robin;
  then other axes, updating varying status when actual response changes.
- fit exact modular source constraints restricted to observed varying axes,
  treating unobserved axes as irrelevant only as an explicit *hypothesis*.
  Require independent qualification >=32 accepted distinct combos and
  no accepted errors, preserve multiple surviving symbol permutations,
  query consensus. Qualification does not influence acquisition order.
- compare adaptive same acquired data full general hypothesis separately.
- after 181 anchored combos, fill fixed random independent compounds.
Strong constraint: no claim sparse model is generally identified if an
unobserved context changes the law; rare-dependence and piecewise controls
must show failures or refusal. Hidden contradictory input always refuse.
Independent qualification may filter hypotheses but does not fit RHS.
Adversarial unobserved test-only endpoint change remains fundamentally
undetectable. Report correct/wrong/refusal separately and source rank,
observed support count, candidate selection/hashes, fit/queries.
