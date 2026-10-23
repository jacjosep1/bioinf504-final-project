"""Loader for SPRITE cluster files."""

import polars as pl

from .incidence_loader import IncidenceLoader, read_lines


class SPRITELoader(IncidenceLoader):
    """SPRITE `.clusters` format: one cluster per line, tab separated.

        <cluster id>  <chrom>:<pos>  <chrom>:<pos>  ...

    Each cluster becomes one candidate hyperedge over its read positions.
    """

    def _parse_block(self, block: bytes) -> pl.DataFrame:
        """Split each cluster into its loci; the line index within the block is the edge id."""
        return (
            read_lines(block)
            .to_frame()
            .with_row_index("edge")
            .select("edge", locus=pl.col("line").str.split("\t").list.slice(1))
            .explode("locus")
            .select(
                "edge",
                pl.col("locus")
                .str.split_exact(":", 1)
                .struct.rename_fields(["chrom", "pos"])
                .struct.unnest(),
            )
            .with_columns(pl.col("pos").cast(pl.Int64, strict=False))
        )
