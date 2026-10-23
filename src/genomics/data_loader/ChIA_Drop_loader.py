"""Loader for ChIA-Drop GEM files (.gemline)."""

import polars as pl

from .incidence_loader import IncidenceLoader, read_columns

_FRAGMENTS_COLUMN = 4


class ChIADropLoader(IncidenceLoader):
    """ChIA-Drop gemline format: tab separated with a header row.

        GEM_ID  GEM_coordinate  GEM_span  Fragment_number  List_of_fragment_coordinates

    The last column lists fragments as `<chrom>:<start>-<end>(<i>)` separated by ';'.
    Each GEM becomes one candidate hyperedge over its fragment midpoints.
    """

    has_header = True

    def _parse_block(self, block: bytes) -> pl.DataFrame:
        """Split each GEM into fragments located at their midpoints; the line index is the edge id."""
        return (
            read_columns(block, separator="\t", columns={"fragment": _FRAGMENTS_COLUMN})
            .with_row_index("edge")
            .with_columns(pl.col("fragment").str.split(";"))
            .explode("fragment")
            .select(
                "edge",
                pl.col("fragment")
                .str.extract_groups(r"^([^:]+):(\d+)-(\d+)")
                .struct.rename_fields(["chrom", "start", "end"])
                .struct.unnest(),
            )
            .select(
                "edge",
                "chrom",
                pos=(pl.col("start").cast(pl.Int64) + pl.col("end").cast(pl.Int64)) // 2,
            )
        )
