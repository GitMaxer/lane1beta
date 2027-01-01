# A36 · Adaptive unlabeled spherical category prototypes

Inspired by [Kulis & Jordan, DP-means](https://arxiv.org/abs/1111.0352)
and [Dhillon & Modha, spherical k-means](https://research.ibm.com/publications/concept-decompositions-for-large-sparse-text-data-using-clustering).
This is bounded online radius growth, not a full DP posterior.
FIT known context type geometry, initial normalized KMeans32/64 with
actual fit cluster mass. Threshold 10th percentile known similarity;
adaptive starts32, max64, create new when outside threshold. Frozen old
anchors vs moving old prototypes, same observed order and actual initial
sufficient mass (corrected preliminary comparison which used unit old
mass and different order). New unseen support contexts first half,
independent probe later half and labels only in evaluation. Nine panels
new seed10001..3, 740 new types (repeated corpora).
| mode | mean clusters | NMI | ARI | purity | same type support/probe | old assignment retention |
|---|---:|---:|---:|---:|---:|---:|
|fixed32|32|.5607|.1367|.7129|.2995|1|
|fixed64|64|.5858|.0965|.7966|.2284|1|
|adaptive frozen|47.78|.5731|.1378|.7412|.2985|.9912|
|adaptive moving|47.67|.5742|.1377|.7406|.3053|.9880|
Frozen old anchors exact, assignment still shifts if a new region
attracts old inputs. No convincing stability or categorization superiority
against fixed alternatives; repeat only ~30%, so do not equate inferred
cluster ID with semantic fact. Source-backed category revision next.
