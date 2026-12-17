import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

def heatmap_multi_coloring(
    As, 
    Qs, 
    titles=None, 
    ncols=2, 
    bp_range=None, 
    bin_size=None,
    show_cluster_bar=False,
    fname=None
):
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
    fig = plt.figure(figsize=(5*ncols, 5*nrows))
    outer = fig.add_gridspec(nrows, ncols)

    # Every cell reserves track space for the largest track, so all heatmaps
    # end up the same size regardless of how many cluster rows each has.
    max_track = 0
    if show_cluster_bar:
        for Q in Qs:
            Q = Q.toarray() if hasattr(Q, "toarray") else np.asarray(Q)
            lab = Q.max(axis=1)
            if bp_range is not None:
                lab = lab[win_start:win_end]
            max_track = max(max_track, len(np.unique(lab[lab > 0])))

    for i, (A, Q) in enumerate(zip(As, Qs)):
        row, col = divmod(i, ncols)
        # heatmap on top; one thin grid row per possible cluster below it
        inner = outer[row, col].subgridspec(
            1 + max_track, 1,
            height_ratios=[25] + [1] * max_track,
            hspace=0.0,
        )
        ax = fig.add_subplot(inner[0])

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
        # aspect="auto" so the axes width is fixed and matches the track below
        ax.imshow(RGB, origin='upper', interpolation='nearest', aspect='auto',
                  extent=(s - 0.5, e - 0.5, e - 0.5, s - 0.5))
        ax.set_title(titles[i] if titles else f"Matrix {i}")
        ax.axis("off")

        # cluster membership track, sharing the heatmap's x axis
        # only show clusters that have at least one node in the window
        track_vals = np.unique(node_labels)
        track_vals = track_vals[track_vals > 0]
        n_track = len(track_vals)
        if show_cluster_bar and n_track > 0:
            track_ax = fig.add_subplot(inner[1:1 + n_track], sharex=ax)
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
    plt.tight_layout()

    if fname is not None:
        plt.savefig(fname)
    

def heatmap_multi_coloring_with_U(
    As,
    Qs,
    Us,
    titles=None,
    ncols=2,
    bp_range=None,
    bin_size=None,
    fname=None
):
    """
    Same as ``heatmap_multi_coloring`` (without the cluster bar), but below each
    adjacency heatmap the normalized factor matrix U (n x k) is drawn transposed,
    as a k x n heatmap (inferno colormap) sharing the heatmap's x axis, so
    column j of the U panel is node j's embedding.

    ``Us`` has one entry per heatmap; pass ``None`` for methods without a U
    (the panel is left empty so heatmaps stay the same size).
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
    fig = plt.figure(figsize=(5*ncols, 6.5*nrows))
    outer = fig.add_gridspec(nrows, ncols)

    for i, (A, Q, U) in enumerate(zip(As, Qs, Us)):
        row, col = divmod(i, ncols)
        # heatmap on top, U panel below
        inner = outer[row, col].subgridspec(
            2, 1, height_ratios=[25, 8], hspace=0.05,
        )
        ax = fig.add_subplot(inner[0])

        A = A.toarray() if hasattr(A, "toarray") else np.asarray(A)
        Q = Q.toarray() if hasattr(Q, "toarray") else np.asarray(Q)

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

        ax.imshow(RGB, origin='upper', interpolation='nearest', aspect='auto',
                  extent=(s - 0.5, e - 0.5, e - 0.5, s - 0.5))
        ax.set_title(titles[i] if titles else f"Matrix {i}")
        ax.axis("off")

        u_ax = fig.add_subplot(inner[1], sharex=ax)
        if U is None:
            u_ax.axis("off")
            continue

        U = U.toarray() if hasattr(U, "toarray") else np.asarray(U)
        U_win = U[s:e].T  # k rows x n columns
        k = U_win.shape[0]
        u_ax.imshow(
            U_win,
            cmap="inferno",
            aspect="auto",
            interpolation="nearest",
            extent=(s - 0.5, e - 0.5, k - 0.5, -0.5),
        )
        u_ax.set_yticks(np.arange(k))
        u_ax.set_yticklabels([str(r) for r in range(k)], fontsize=6)
        u_ax.set_ylabel("U component", fontsize=9)
        u_ax.set_xlim(s - 0.5, e - 0.5)
        u_ax.set_xlabel("Bin")
        u_ax.tick_params(axis="x", labelsize=8)

    plt.tight_layout()

    if fname is not None:
        plt.savefig(fname)
