"""Shared machinery for turning multi-way chromatin contact files into binned, weighted hypergraphs.

Every loader follows the same pipeline:
    raw rows -> loci (edge, chrom, pos) -> global coordinates -> range filter
             -> binning -> merge identical vertex sets -> sparse incidence + weights
Subclasses only implement the format-specific step of parsing raw lines into loci.
"""

from __future__ import annotations

import pickle
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from tqdm.auto import tqdm

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CHROM_SIZES = _REPO_ROOT / "data" / "hg38.chrom.sizes.tsv"
DEFAULT_CACHE_DIR = _REPO_ROOT / "cache"

_RANGE_PATTERN = re.compile(
    r"^(?P<chrom1>[^:-]+)(?::(?P<start>\d+)-(?:(?P<chrom2>[^:-]+):)?(?P<end>\d+))?$"
)


class ChromosomeSizes:
    """Ordered chromosome lengths, defining the global coordinate system.

    Chromosomes are laid end-to-end in file order, so a locus chrom:pos has
    global coordinate offset(chrom) + pos.
    """

    def __init__(self, path: str | Path = DEFAULT_CHROM_SIZES):
        table = pl.read_csv(
            path,
            separator="\t",
            has_header=False,
            new_columns=["chrom", "size"],
            schema_overrides={"size": pl.Int64},
        )
        self.sizes: dict[str, int] = dict(zip(table["chrom"], table["size"]))
        self.offsets: dict[str, int] = dict(
            zip(table["chrom"], (table["size"].cum_sum() - table["size"]).to_list())
        )

    @property
    def genome_size(self) -> int:
        return sum(self.sizes.values())

    def to_global(self, chrom: str, pos: int) -> int:
        """Convert a chromosome-relative position to a global coordinate, validating bounds."""
        if chrom not in self.sizes:
            raise ValueError(f"Unknown chromosome '{chrom}'")
        if not 0 <= pos <= self.sizes[chrom]:
            raise ValueError(f"Position {pos} outside {chrom} (size {self.sizes[chrom]})")
        return self.offsets[chrom] + pos


@dataclass(frozen=True)
class GenomicRange:
    """Half-open interval [start, end) in global coordinates."""

    start: int
    end: int

    @classmethod
    def parse(cls, range: str | None, chrom_sizes: ChromosomeSizes) -> GenomicRange:
        """Parse a range string into global coordinates.

        Accepted formats: "chr1" (whole chromosome), "chr1:0-1000" (intra-chromosomal),
        "chr1:0-chr2:1000" (spanning chromosomes), or None for the whole genome.
        """
        if range is None:
            return cls(0, chrom_sizes.genome_size)

        match = _RANGE_PATTERN.match(range)
        if match is None:
            raise ValueError(f"Malformed range '{range}'")

        chrom1, chrom2 = match["chrom1"], match["chrom2"] or match["chrom1"]
        if match["start"] is None:
            start = chrom_sizes.to_global(chrom1, 0)
            end = chrom_sizes.to_global(chrom1, chrom_sizes.sizes[chrom1])
        else:
            start = chrom_sizes.to_global(chrom1, int(match["start"]))
            end = chrom_sizes.to_global(chrom2, int(match["end"]))

        if start >= end:
            raise ValueError(f"Range '{range}' is empty")
        return cls(start, end)


@dataclass
class IncidenceData:
    """A binned, weighted hypergraph together with the parameters that produced it.

    incidence: 0/1 matrix of shape (#bins, #hyperedges); row i is the genomic bin
               starting at global coordinate (first_bin + i) * bin_size.
    weights:   1-D sparse array of length #hyperedges holding each hyperedge's frequency.
    """

    incidence: sp.csc_array
    weights: sp.csr_array
    source_file: str
    bin_size: int
    range: str | None
    start: int
    end: int
    chrom_sizes: dict[str, int]

    @property
    def first_bin(self) -> int:
        return self.start // self.bin_size

    @property
    def num_bins(self) -> int:
        return self.incidence.shape[0]

    @property
    def num_hyperedges(self) -> int:
        return self.incidence.shape[1]

    def bin_starts(self) -> np.ndarray:
        """Global start coordinate of every bin (row) of the incidence matrix."""
        return (self.first_bin + np.arange(self.num_bins)) * self.bin_size

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> IncidenceData:
        with open(path, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, cls):
            raise TypeError(f"{path} does not contain {cls.__name__}, got {type(data).__name__}")
        return data
    
    def restrict(self, range : tuple[int, int]) -> None:
        """Restrict the incidence matrix to a sub-range of bins, modifying in place."""
        start_loci, end_loci = range
        start_bin, end_bin = start_loci // self.bin_size, end_loci // self.bin_size
        if not (0 <= start_bin < end_bin <= self.num_bins):
            raise ValueError(f"Invalid bin range {range} for {self.num_bins} bins")
        incidence = self.incidence[start_bin:end_bin, :].tocsc()
        # Keep only hyperedges fully inside the range: all of their vertices survive the slice.
        keep = (incidence.getnnz(axis=0) == self.incidence.getnnz(axis=0)) & (
            incidence.getnnz(axis=0) > 0
        )
        self.incidence = incidence[:, keep]
        self.weights = sp.csr_array(self.weights.toarray()[keep])
        self.start += start_bin * self.bin_size
        self.end = self.start + (end_bin - start_bin) * self.bin_size


class IncidenceLoader(ABC):
    """Base class for loaders producing an `IncidenceData` from a multi-way contact file.

    Subclasses implement `_parse_block`, converting a block of complete text lines into
    a loci frame with columns (edge, chrom, pos): one row per locus, where `edge`
    identifies the hyperedge the locus belongs to within that block.  Files are
    streamed in blocks of `block_size` bytes so memory stays bounded for large inputs.
    """

    has_header: bool = False
    block_size: int = 256 * 2**20

    def __init__(
        self,
        chrom_sizes: str | Path = DEFAULT_CHROM_SIZES,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ):
        self.chrom_sizes = ChromosomeSizes(chrom_sizes)
        self.cache_dir = Path(cache_dir)

    def pre_process(
        self, filepath: str | Path, bin_size: int, range: str | None = None
    ) -> IncidenceData:
        """Build the binned hypergraph for `filepath` restricted to `range`, cache it, and return it.

        A row is kept only if all of its loci fall within `range`; its loci are then binned
        by global_coordinate // bin_size and rows with identical bin sets are merged into a
        single hyperedge whose weight is their count.  The result is pickled to
        `cache_path(filepath, bin_size, range)`.
        """
        if bin_size <= 0:
            raise ValueError("bin_size must be positive")
        filepath = Path(filepath)
        region = GenomicRange.parse(range, self.chrom_sizes)

        counter = _HyperedgeCounter()
        for loci in self._iter_loci(filepath):
            counter.add(self._bin_hyperedges(loci, region, bin_size))
        hyperedges = counter.result()

        num_bins = (region.end - 1) // bin_size - region.start // bin_size + 1
        data = IncidenceData(
            incidence=_incidence_matrix(hyperedges["bins"], num_bins),
            weights=sp.csr_array(hyperedges["weight"].to_numpy()),
            source_file=str(filepath),
            bin_size=bin_size,
            range=range,
            start=region.start,
            end=region.end,
            chrom_sizes=self.chrom_sizes.sizes,
        )
        data.save(self.cache_path(filepath, bin_size, range))
        return data

    @staticmethod
    def load(path: str | Path) -> IncidenceData:
        """Load an `IncidenceData` previously saved by `pre_process`."""
        return IncidenceData.load(path)

    def cache_path(self, filepath: str | Path, bin_size: int, range: str | None) -> Path:
        """Location of the cached result: <cache_dir>/<file stem>_<bin_size>bp_<range>.pickle."""
        range_label = (range or "genome").replace(":", "_")
        return self.cache_dir / f"{Path(filepath).stem}_{bin_size}bp_{range_label}.pickle"

    @abstractmethod
    def _parse_block(self, block: bytes) -> pl.DataFrame:
        """Parse a block of complete lines into a loci frame with columns (edge, chrom, pos)."""

    def _iter_loci(self, filepath: Path) -> Iterator[pl.DataFrame]:
        """Yield loci frames; every hyperedge must be entirely contained in one frame."""
        for block in self._iter_blocks(filepath):
            yield self._parse_block(block)

    def _iter_blocks(self, filepath: Path) -> Iterator[bytes]:
        """Stream the file as blocks of complete lines, skipping the header if present."""
        with (
            open(filepath, "rb") as f,
            tqdm(total=filepath.stat().st_size, unit="B", unit_scale=True, desc=filepath.name) as progress,
        ):
            if self.has_header:
                progress.update(len(f.readline()))

            remainder = b""
            while chunk := f.read(self.block_size):
                progress.update(len(chunk))
                block = remainder + chunk
                cut = block.rfind(b"\n") + 1
                remainder = block[cut:]
                if cut:
                    yield block[:cut]
            if remainder:
                yield remainder

    def _bin_hyperedges(
        self, loci: pl.DataFrame, region: GenomicRange, bin_size: int
    ) -> pl.DataFrame:
        """Filter edges to those fully inside `region`, bin them, and count identical bin sets."""
        position = pl.col("pos") + pl.col("chrom").replace_strict(
            self.chrom_sizes.offsets, default=None, return_dtype=pl.Int64
        )
        inside = position.is_between(region.start, region.end, closed="left").fill_null(False)
        return (
            loci.group_by("edge")
            .agg(
                inside=inside.all(),
                bins=(position // bin_size - region.start // bin_size).unique().sort(),
            )
            .filter("inside")
            .group_by("bins")
            .agg(weight=pl.len().cast(pl.Int64))
        )


class _HyperedgeCounter:
    """Accumulates (bins, weight) frames across blocks, summing weights of identical bin sets."""

    def __init__(self, compact_every: int = 8):
        self._compact_every = compact_every
        self._frames: list[pl.DataFrame] = []

    def add(self, frame: pl.DataFrame) -> None:
        self._frames.append(frame)
        if len(self._frames) >= self._compact_every:
            self._frames = [self._merge()]

    def result(self) -> pl.DataFrame:
        """Merged hyperedges in a deterministic (lexicographic bin set) order."""
        return self._merge().sort("bins")

    def _merge(self) -> pl.DataFrame:
        if not self._frames:
            return pl.DataFrame(schema={"bins": pl.List(pl.Int64), "weight": pl.Int64})
        return pl.concat(self._frames).group_by("bins").agg(pl.col("weight").sum())


def read_columns(block: bytes, separator: str, columns: dict[str, int]) -> pl.DataFrame:
    """Read selected columns of a delimited text block as unquoted strings.

    `columns` maps output names to 0-based column indices.
    """
    by_position = sorted(columns.items(), key=lambda item: item[1])
    frame = pl.read_csv(
        block,
        has_header=False,
        separator=separator,
        columns=[index for _, index in by_position],
        quote_char=None,
        infer_schema=False,
        truncate_ragged_lines=True,
    )
    frame.columns = [name for name, _ in by_position]
    return frame.select(list(columns))


def read_lines(block: bytes) -> pl.Series:
    """Read a text block as a Series of whole lines (via the CSV reader with a separator that never occurs)."""
    return read_columns(block, separator="\x1f", columns={"line": 0}).to_series()


def _incidence_matrix(bins: pl.Series, num_bins: int) -> sp.csc_array:
    """Build a (num_bins x #hyperedges) 0/1 CSC matrix whose column j holds the bins of hyperedge j."""
    indptr = np.zeros(len(bins) + 1, dtype=np.int64)
    np.cumsum(bins.list.len().to_numpy(), out=indptr[1:])
    indices = bins.explode().to_numpy().astype(np.int64)
    data = np.ones(len(indices), dtype=np.int32)
    return sp.csc_array((data, indices, indptr), shape=(num_bins, len(bins)))
