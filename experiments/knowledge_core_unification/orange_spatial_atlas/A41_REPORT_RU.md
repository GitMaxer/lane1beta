# A41 · Observed graph topology context vs linear neighbors

UD supplied heads, no deprel/POS label used in learning. Graph source
neighbors head, grandparent, nearest child, nearest sibling (max4),
linear context ±1/±2 (max4); same fixed latent factor chart.
Actual FIT graph has fewer observations 426796 vs linear498934.
Three new seed10401..3, withheld target types, independent external
first/second context halves. Joint evidence gate826 repeated panel
queries, mean same-type top1 linear .2773 vs graph .2079;
held POS macro .3782 vs .3694. No graph advantage under this evidence
budget. Do not reconstruct missing head information from geometry
or claim autonomous syntax; retain structural source as optional channel.
