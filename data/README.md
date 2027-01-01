# WALS subset for HKB-Ultimate 02

[World Atlas of Language Structures Online](https://wals.info/), Dryer, Matthew S. and Haspelmath, Martin (eds.), 2013, Leipzig, Max Planck Institute for Evolutionary Anthropology. CLDF release [v2020.4, DOI 10.5281/zenodo.13950591](https://doi.org/10.5281/zenodo.13950591). Source files and chapter attribution are available in [cldf-datasets/wals](https://github.com/cldf-datasets/wals/tree/v2020.4/cldf). This derived CSV retains the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license of the data. No endorsement is implied.

Changes by HKB-Ultimate contributors. The source tables were joined on language ID and pivoted to one row per language, retaining family and the value numbers for features 83A and 85A–94A by Matthew S. Dryer. Empty fields denote missing observations. See the [codebook](https://github.com/cldf-datasets/wals/blob/v2020.4/cldf/codes.csv) for feature-specific meanings. No inference has been written back to these data.

To reconstruct the subset with byte-level checks on the two upstream files, run `python -m experiments.u02.prepare /path/to/wals/cldf --out /tmp/wals02.csv` against the tagged release.
