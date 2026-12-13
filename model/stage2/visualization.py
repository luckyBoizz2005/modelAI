"""Three orthogonal views; all arrays use the same XYZ-to-display mapping."""

import numpy as np


def save_comparison(path, raw, probability, prediction, target=None, grid=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    anchor = target if target is not None and target.any() else prediction
    if anchor.any():
        centre = np.rint(np.argwhere(anchor).mean(axis=0)).astype(int)
    else:
        centre = np.asarray(np.unravel_index(np.abs(raw).argmax(), raw.shape)) if np.any(raw) else np.asarray(raw.shape)//2
    arrays = [raw, probability, prediction]
    titles = ["JAC (raw)", "Foreground probability", "Prediction (argmax)"]
    if target is not None:
        arrays.append(target)
        titles.append("Ground truth (FEM)")
    fig, axes = plt.subplots(3, len(arrays), figsize=(3.7*len(arrays), 10), squeeze=False)
    # Each tuple is (fixed axis, horizontal axis, vertical axis).
    views = [(2, 0, 1), (1, 0, 2), (0, 1, 2)]
    names = "xyz"
    limit = max(float(np.max(np.abs(raw))), 1e-12)
    for row, (fixed, horizontal, vertical) in enumerate(views):
        for col, a in enumerate(arrays):
            # Identical transpose for input, probability, prediction and truth.
            image = np.take(a, int(centre[fixed]), axis=fixed).T
            options = {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit} if col == 0 else {
                "cmap": "viridis", "vmin": 0, "vmax": 1}
            if grid:
                options["extent"] = [*grid["bounds"][horizontal], *grid["bounds"][vertical]]
            im = axes[row, col].imshow(image, origin="lower", aspect="equal", **options)
            axes[row, col].set(xlabel=names[horizontal], ylabel=names[vertical],
                               title=f"{titles[col]}\n{names[fixed]} index={centre[fixed]}")
            fig.colorbar(im, ax=axes[row, col], fraction=0.045)
    fig.suptitle("XYZ arrays; shared slice positions and orientation; no postprocessing", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
