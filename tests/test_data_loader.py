import random
from collections import Counter

import numpy as np
import pytest

from data_loader import (
    ChIADropLoader,
    ChromosomeSizes,
    GenomicRange,
    IncidenceLoader,
    PoreCLoader,
    SPRITELoader,
)

CHROMS = {"chrA": 1000, "chrB": 500, "chrC": 300}
OFFSETS = {"chrA": 0, "chrB": 1000, "chrC": 1500}
RANGES = [None, "chrA", "chrB", "chrA:100-900", "chrA:500-chrB:250", "chrB:0-chrC:300"]


@pytest.fixture
def chrom_sizes(tmp_path):
    path = tmp_path / "sizes.tsv"
    path.write_text("".join(f"{c}\t{s}\n" for c, s in CHROMS.items()))
    return path


@pytest.fixture
def clusters():
    """Random clusters of (chrom, pos) loci, with duplicates and an unknown chromosome."""
    rng = random.Random(0)
    names = [*CHROMS, "chrUnknown"]
    rows = []
    for _ in range(300):
        size = rng.randint(1, 5)
        rows.append([(c := rng.choice(names), rng.randrange(CHROMS.get(c, 100))) for _ in range(size)])
    return rows + rows[:50]


def expected_hyperedges(clusters, bin_size, range):
    """Brute-force reference: {sorted bin tuple: weight}."""
    sizes = ChromosomeSizes.__new__(ChromosomeSizes)
    sizes.sizes, sizes.offsets = CHROMS, OFFSETS
    region = GenomicRange.parse(range, sizes)
    counts = Counter()
    for loci in clusters:
        xs = [OFFSETS[c] + p if c in OFFSETS else None for c, p in loci]
        if all(x is not None and region.start <= x < region.end for x in xs):
            counts[tuple(sorted({x // bin_size - region.start // bin_size for x in xs}))] += 1
    return dict(counts)


def observed_hyperedges(data):
    h = data.incidence.tocsc()
    edges = [tuple(h.indices[h.indptr[j] : h.indptr[j + 1]]) for j in range(h.shape[1])]
    return dict(zip(edges, data.weights.toarray()))


def write_sprite(path, clusters):
    path.write_text(
        "".join(f"cluster{i}\t" + "\t".join(f"{c}:{p}" for c, p in loci) + "\n" for i, loci in enumerate(clusters))
    )


def write_gemline(path, clusters):
    lines = ["GEM_ID\tGEM_coordinate\tGEM_span\tFragment_number\tList_of_fragment_coordinates"]
    for i, loci in enumerate(clusters):
        fragments = ";".join(f"{c}:{p - 3}-{p + 3}({k})" for k, (c, p) in enumerate(loci))
        lines.append(f"gem{i}\tx\t0\t{len(loci)}\t{fragments}")
    path.write_text("\n".join(lines) + "\n")


def write_porec(path, clusters):
    header = ",".join(f"col{i}" for i in range(34))
    lines = [header]
    for read_idx, loci in enumerate(clusters):
        loci = loci if len(loci) > 1 else loci * 2
        for (c1, p1), (c2, p2) in zip(loci, loci[1:]):
            row = ["0"] * 34
            row[0], row[8], row[19], row[20] = str(read_idx), c1, str(p1 - 2), str(p1 + 2)
            row[22], row[32], row[33] = c2, str(p2 - 2), str(p2 + 2)
            lines.append(",".join(row))
    path.write_text("\n".join(lines) + "\n")


def interior(clusters):
    """Keep fragments away from chromosome ends so start/end padding stays on-chromosome."""
    return [[(c, min(max(p, 5), CHROMS.get(c, 100) - 5)) for c, p in loci] for loci in clusters]


FORMATS = [
    (SPRITELoader, write_sprite, "test.clusters"),
    (ChIADropLoader, write_gemline, "test.gemline"),
    (PoreCLoader, write_porec, "test.csv"),
]


@pytest.mark.parametrize("loader_cls, writer, filename", FORMATS)
@pytest.mark.parametrize("bin_size", [1, 7, 100])
@pytest.mark.parametrize("range", RANGES)
def test_matches_reference(tmp_path, chrom_sizes, clusters, loader_cls, writer, filename, bin_size, range):
    clusters = interior(clusters)
    writer(tmp_path / filename, clusters)
    loader = loader_cls(chrom_sizes=chrom_sizes, cache_dir=tmp_path / "cache")
    loader.block_size = 300

    data = loader.pre_process(tmp_path / filename, bin_size, range)

    assert observed_hyperedges(data) == expected_hyperedges(clusters, bin_size, range)
    region = GenomicRange.parse(range, loader.chrom_sizes)
    assert data.num_bins == len(range_bins := np.arange(region.start // bin_size, (region.end - 1) // bin_size + 1))
    assert np.array_equal(data.bin_starts(), range_bins * bin_size)
    assert set(np.unique(data.incidence.data)) <= {1}


def test_cache_roundtrip(tmp_path, chrom_sizes, clusters):
    path = tmp_path / "GM_SPRITE.clusters"
    write_sprite(path, clusters)
    loader = SPRITELoader(chrom_sizes=chrom_sizes, cache_dir=tmp_path / "cache")

    data = loader.pre_process(path, 10, "chrA:0-chrB:100")
    cached = tmp_path / "cache" / "GM_SPRITE_10bp_chrA_0-chrB_100.pickle"
    loaded = IncidenceLoader.load(cached)

    assert loader.cache_path(path, 10, "chrA:0-chrB:100") == cached
    assert (loaded.incidence != data.incidence).nnz == 0
    assert (loaded.weights != data.weights).nnz == 0
    assert (loaded.bin_size, loaded.range, loaded.source_file) == (10, "chrA:0-chrB:100", str(path))


def test_empty_result(tmp_path, chrom_sizes):
    path = tmp_path / "empty.clusters"
    write_sprite(path, [[("chrA", 10), ("chrB", 10)]])
    data = SPRITELoader(chrom_sizes=chrom_sizes, cache_dir=tmp_path).pre_process(path, 10, "chrA")
    assert data.incidence.shape == (100, 0)
    assert data.weights.shape == (0,)


@pytest.mark.parametrize(
    "range, expected",
    [
        (None, (0, 1800)),
        ("chrB", (1000, 1500)),
        ("chrA:10-20", (10, 20)),
        ("chrA:900-chrC:5", (900, 1505)),
    ],
)
def test_range_parsing(chrom_sizes, range, expected):
    region = GenomicRange.parse(range, ChromosomeSizes(chrom_sizes))
    assert (region.start, region.end) == expected


@pytest.mark.parametrize("range", ["chrZ", "chrA:20-10", "chrA:0-2000", "chrA:5", "chrA-10"])
def test_range_parsing_rejects_invalid(chrom_sizes, range):
    with pytest.raises(ValueError):
        GenomicRange.parse(range, ChromosomeSizes(chrom_sizes))
