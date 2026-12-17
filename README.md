# Hypergraph Community Detection in Chromatin Topology and Assembly Systems

## Setup

```bash
conda env create -f environment.yml
conda activate bioinf540
```

The main file for chromatin topology analysis is `src/genomics/main.ipynb`. This project also contains a versatile, robust multiway genomics data loader for ChIA-Drop, SPRITE, and Pore-C. 

## Genomics data loaders

`src/genomics/data_loader` turns multi-way chromatin contact files into binned, weighted hypergraphs.

| Loader | Format |
| --- | --- |
| `SPRITELoader` | SPRITE `.clusters` |
| `ChIADropLoader` | ChIA-Drop `.gemline` (fragment midpoints) |
| `PoreCLoader` | Pore-C contact `.csv` (fragment midpoints, rows grouped by `read_idx`) |

```python
from data_loader import SPRITELoader  # with src/genomics on sys.path

loader = SPRITELoader()  # defaults: data/hg38.chrom.sizes.tsv, cache/
data = loader.pre_process("data/GM12878_SPRITE.clusters", bin_size=100_000, range="chr1")
data.incidence  # scipy csc_array, (#bins x #hyperedges), 0/1
data.weights    # scipy 1-D csr_array, (#hyperedges,), hyperedge frequency

data = SPRITELoader.load("cache/GM12878_SPRITE_100000bp_chr1.pickle")
```

`range` accepts `"chr1"`, `"chr1:0-1000"`, `"chr1:0-chr2:1000"`, or `None` for the whole genome. Rows are kept only if all
of their loci lie in the range; row `i` of the incidence matrix is the bin starting at global coordinate
`data.bin_starts()[i]`.
