"""Loader for Pore-C pairwise contact tables (.csv)."""

from collections.abc import Iterator
from pathlib import Path

import polars as pl

from .incidence_loader import IncidenceLoader, read_columns

_COLUMNS = {
    "read_idx": 0,
    "align1_chrom": 8,
    "align1_fragment_start": 19,
    "align1_fragment_end": 20,
    "align2_chrom": 22,
    "align2_fragment_start": 32,
    "align2_fragment_end": 33,
}


class PoreCLoader(IncidenceLoader):
    """Pore-C contact format: comma separated with a header row, one pairwise contact per row.

    A read's multi-way contact is spread over several rows sharing `read_idx`; these rows
    must be contiguous in the file.  Every alignment is located at the midpoint of its
    restriction fragment, and each read becomes one candidate hyperedge over the union
    of its fragments.
    """

    has_header = True

    def _iter_loci(self, filepath: Path) -> Iterator[pl.DataFrame]:
        """Like the base implementation, but holds back the block's last read until it is complete."""
        carry = None
        for loci in super()._iter_loci(filepath):
            if carry is not None:
                loci = pl.concat([carry, loci])
            if loci.is_empty():
                continue
            is_last_read = pl.col("edge") == loci["edge"][-1]
            carry = loci.filter(is_last_read)
            yield loci.filter(~is_last_read)
        if carry is not None:
            yield carry

    def _parse_block(self, block: bytes) -> pl.DataFrame:
        """Emit both alignments of every contact as loci of the hyperedge `read_idx`, in file order."""
        contacts = read_columns(block, separator=",", columns=_COLUMNS)
        loci = (
            contacts.select(
                pl.int_range(pl.len()).alias("row"),
                edge=pl.col("read_idx").cast(pl.Int64, strict=False),
                chrom=pl.col(f"{align}_chrom"),
                pos=(
                    pl.col(f"{align}_fragment_start").cast(pl.Int64, strict=False)
                    + pl.col(f"{align}_fragment_end").cast(pl.Int64, strict=False)
                )
                // 2,
            )
            for align in ("align1", "align2")
        )
        return pl.concat(loci).sort("row", maintain_order=True).drop("row")
