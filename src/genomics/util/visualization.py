import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable

def heatmap_multi_coloring(As, Qs, titles=None, ncols=2, bp_range=None, bin_size=None):
    """
    Show adjacency matrices (As) with brightness from A and hue from cluster assignment Q.
    Q is discrete (cluster labels), so unique hues are assigned.
    Q is transposed before coloring, so the cluster coloring of node j runs
    down column j. Below each heatmap, a membership track shows one row per
    cluster: red where a node (x position) belongs to that cluster, white otherwise.

    If ``bp_range`` (start_bp, end_bp) and ``bin_size`` (bp per bin) are given, the
    matrices are assumed to span the whole chromosome starting at bin 0, and only
    the k x k sub-matrix for bins [start_bp // bin_size, ceil(end_bp / bin_size))
    is shown. Clusters with no node in that window are omitted from the track.
    """
    if (bp_range is None) != (bin_size is None):
        raise ValueError("bp_range and bin_size must be given together")
    if bp_range is not None:
        start_bp, end_bp = bp_range
        if bin_size <= 0 or end_bp <= start_bp or start_bp < 0:
            raise ValueError(f"invalid bp_range {bp_range} / bin_size {bin_size}")
        win_start = start_bp // bin_size
        win_end = -(-end_bp // bin_size)  # ceil division

    n_heatmaps = len(As)
    nrows = (n_heatmaps + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5*ncols, 5*nrows))
    axes = np.array(axes).reshape(nrows, ncols)

    for i, (A, Q) in enumerate(zip(As, Qs)):
        row, col = divmod(i, ncols)
        ax = axes[row, col]

        A = A.toarray() if hasattr(A, "toarray") else np.asarray(A)
        Q = Q.toarray() if hasattr(Q, "toarray") else np.asarray(Q)

        # per-node cluster label (row-wise; 0 = unassigned), taken before transposing
        node_labels = Q.max(axis=1)

        # restrict to the k x k window (bins s..e-1) if a range was given
        s, e = 0, A.shape[0]
        if bp_range is not None:
            s, e = win_start, min(win_end, A.shape[0])
            if s >= e:
                raise ValueError(
                    f"bp_range {bp_range} lies outside matrix {i} ({A.shape[0]} bins)"
                )
            A = A[s:e, s:e]
            Q = Q[s:e, s:e]
            node_labels = node_labels[s:e]
        # transpose so cluster colorings run vertically (one color per column)
        Q = Q.T

        # normalize A to [0,1] for brightness
        if A.max() > 0:
            A_norm = A / A.max()
        else:
            A_norm = A

        # map Q values (discrete) -> hue
        unique_vals = np.unique(Q)
        unique_vals = unique_vals[unique_vals > 0]  # skip 0
        n_clusters = len(unique_vals)

        # assign evenly spaced hues for clusters
        hue_map = {val: idx / max(1, n_clusters) for idx, val in enumerate(unique_vals)}
        H = np.zeros_like(Q, dtype=float)
        for val, h in hue_map.items():
            H[Q == val] = h

        # build HSV image: hue=H, saturation=1, value=A_norm
        HSV = np.zeros((*A.shape, 3))
        HSV[..., 0] = H              # hue
        HSV[..., 1] = (Q > 0).astype(float)  # saturation (0 if no cluster)
        HSV[..., 2] = A_norm*4         # brightness from adjacency

        RGB = mcolors.hsv_to_rgb(HSV)

        # extent keeps x coordinates in absolute (chromosome) bin indices
        ax.imshow(RGB, origin='upper', interpolation='nearest',
                  extent=(s - 0.5, e - 0.5, e - 0.5, s - 0.5))
        ax.set_title(titles[i] if titles else f"Matrix {i}")
        ax.axis("off")

        # cluster membership track, sharing the heatmap's x axis
        # only show clusters that have at least one node in the window
        track_vals = np.unique(node_labels)
        track_vals = track_vals[track_vals > 0]
        n_track = len(track_vals)
        if n_track > 0:
            divider = make_axes_locatable(ax)
            track_ax = divider.append_axes(
                "bottom", size=f"{4 * n_track}%", pad=0.08, sharex=ax
            )
            membership = (node_labels[None, :] == track_vals[:, None]).astype(float)
            track_ax.imshow(
                membership,
                cmap=mcolors.ListedColormap(["white", "red"]),
                vmin=0, vmax=1,
                aspect="auto",
                interpolation="nearest",
                extent=(s - 0.5, e - 0.5, n_track - 0.5, -0.5),
            )
            # thin separators between cluster rows
            for r in np.arange(1, n_track):
                track_ax.axhline(r - 0.5, color="lightgray", linewidth=0.5)
            track_ax.set_yticks(np.arange(n_track))
            track_ax.set_yticklabels([str(v) for v in track_vals], fontsize=8)
            track_ax.set_ylabel("Cluster", rotation=90, fontsize=9)
            track_ax.set_xlim(s - 0.5, e - 0.5)
            track_ax.set_xlabel("Bin")
            track_ax.tick_params(axis="x", labelsize=8)

    # turn off unused subplots
    for j in range(i+1, nrows*ncols):
        row, col = divmod(j, ncols)
        axes[row, col].axis("off")

    plt.tight_layout()
    