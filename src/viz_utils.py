from typing import Any

__all__ = [
    "extract_last_layer_attention",
    "plot_nli_simplex",
    "plot_cross_attention",
]

_SIMPLEX_LABELS = ("entailment", "contradiction", "neutral")


def extract_last_layer_attention(model: Any, hidden_states: tuple):
    """Computes head-averaged last-layer self-attention weights for BERT/BioAtlasBERT.

    Computes exact scaled dot-product attention directly from the last encoder
    layer's ``query`` and ``key`` projections (applying ``attention_rmsnorm`` when
    present, as in Pre-RMSNorm ``BioAtlasBERT``). This avoids ``attn_implementation="eager"``
    and works with SDPA/FlexAttention models whose ``output_attentions=True`` returns
    ``None``. Falls back to normalized cosine attention on non-BERT architectures.

    Args:
        model (Any): Sequence-classification encoder model (e.g., BioAtlasBERT or BERT).
        hidden_states (tuple): Tuple of hidden-state tensors returned by the model
            when invoked with ``output_hidden_states=True``.

    Returns:
        torch.Tensor: 2D attention weight matrix of shape ``(seq_len, seq_len)``
        averaged across attention heads.
    """
    import torch
    import torch.nn.functional as F

    layers = getattr(getattr(getattr(model, "bert", None), "encoder", None), "layer", None)
    attn = getattr(getattr(layers[-1], "attention", None), "self", None) if layers else None
    if attn is not None and hasattr(attn, "query") and hasattr(attn, "key"):
        h = (
            layers[-1].attention_rmsnorm(hidden_states[-2])
            if hasattr(layers[-1], "attention_rmsnorm")
            else hidden_states[-2]
        )
        bsz, seq_len, _ = h.shape
        nh, hd = attn.num_attention_heads, attn.attention_head_size
        q = attn.query(h).view(bsz, seq_len, nh, hd).transpose(1, 2).float()
        k = attn.key(h).view(bsz, seq_len, nh, hd).transpose(1, 2).float()
        scale = getattr(attn, "scaling", hd ** -0.5)
        return torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)[0].mean(dim=0)

    h_last = F.normalize(hidden_states[-1][0].float(), dim=-1)
    return torch.softmax(torch.matmul(h_last, h_last.T), dim=-1)


def plot_nli_simplex(probabilities: dict[str, float], ax=None):
    """Plots a 3-class NLI probability simplex triangle with decision regions.

    Projects the predicted ``(entailment, contradiction, neutral)`` distribution
    onto an equilateral barycentric triangle shaded by class confidence, with
    dashed decision boundaries and an annotated prediction marker.

    Args:
        probabilities (dict[str, float]): Mapping containing ``"entailment"``,
            ``"contradiction"``, and ``"neutral"`` probabilities summing to ~1.0.
        ax (matplotlib.axes.Axes | None): Optional existing Axes to draw on;
            creates a new figure when ``None``.

    Returns:
        matplotlib.axes.Axes: Axes containing the rendered simplex plot.

    Raises:
        ValueError: If any of the three NLI label keys is missing.
    """
    missing = [label for label in _SIMPLEX_LABELS if label not in probabilities]
    if missing:
        raise ValueError(f"probabilities missing required NLI labels: {missing}")

    import matplotlib.pyplot as plt
    import numpy as np

    h = np.sqrt(3) / 2
    verts = np.array([[0.5, h], [0.0, 0.0], [1.0, 0.0]])
    colors = np.array([[0.11, 0.62, 0.47], [0.85, 0.37, 0.15], [0.23, 0.49, 0.85]])

    xs, ys = np.meshgrid(np.linspace(0, 1, 250), np.linspace(0, h, 250))
    w = np.stack([ys / h, 1 - xs - 0.5 * ys / h, xs - 0.5 * ys / h], axis=-1)
    inside = (w >= -1e-4).all(axis=-1)
    w = w.clip(0, 1)
    conf = (w.max(axis=-1, keepdims=True) - 1 / 3) / (2 / 3)
    rgb = 1 - (0.18 + 0.72 * conf) * (1 - np.tensordot(w, colors, axes=([-1], [0])))

    if ax is None:
        _, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.imshow(
        np.dstack([rgb, inside.astype(float)]),
        origin="lower",
        extent=[0, 1, 0, h],
        aspect="equal",
    )
    ax.plot(*np.vstack([verts, verts[0]]).T, color="#222", lw=1.8)

    center = verts.mean(axis=0)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        ax.plot(
            *np.vstack([center, 0.5 * (verts[i] + verts[j])]).T,
            color="#333",
            ls="--",
            lw=0.9,
            alpha=0.6,
        )

    p = np.array([probabilities[name] for name in _SIMPLEX_LABELS], dtype=float)
    pt = p @ verts
    ax.scatter(*pt, s=240, marker="*", color="#111", edgecolor="white", lw=1.2, zorder=5)
    ax.annotate(
        f"{_SIMPLEX_LABELS[p.argmax()].title()} ({p.max():.1%})",
        xy=pt,
        xytext=(0, 14 if pt[1] < 0.72 * h else -20),
        textcoords="offset points",
        ha="center",
        fontsize=10,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#333", alpha=0.9),
    )
    offsets = [
        (0, 0.04, "center", "bottom"),
        (-0.02, -0.04, "left", "top"),
        (0.02, -0.04, "right", "top"),
    ]
    for idx, (dx, dy, ha, va) in enumerate(offsets):
        ax.text(
            verts[idx, 0] + dx,
            verts[idx, 1] + dy,
            f"{_SIMPLEX_LABELS[idx].title()}\n{p[idx]:.1%}",
            ha=ha,
            va=va,
            fontsize=10.5,
            fontweight="bold",
            color=colors[idx] * 0.75,
        )

    ax.set(xlim=(-0.12, 1.12), ylim=(-0.14, h + 0.14), title="NLI Probability Simplex")
    ax.axis("off")
    return ax


def plot_cross_attention(result: dict, figsize: tuple[float, float] = (13, 4.5)):
    """Plots side-by-side Premise→Hypothesis and Hypothesis→Premise attention heatmaps.

    Args:
        result (dict): Prediction dictionary containing ``"premise_tokens"``,
            ``"hypothesis_tokens"``, ``"attn_p2h"``, and ``"attn_h2p"``.
        figsize (tuple[float, float]): Matplotlib figure size ``(width, height)``
            in inches.

    Returns:
        matplotlib.figure.Figure: Figure containing both labeled heatmap panels.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    panels = [
        (result["attn_p2h"], result["hypothesis_tokens"], result["premise_tokens"], "Premise → Hypothesis", "viridis"),
        (result["attn_h2p"], result["premise_tokens"], result["hypothesis_tokens"], "Hypothesis → Premise", "magma"),
    ]
    for ax, (mat, xl, yl, title, cmap) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0.0)
        ax.set(xticks=range(len(xl)), yticks=range(len(yl)), title=title)
        ax.set_xticklabels(xl, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(yl, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Attention")
    fig.tight_layout()
    return fig
