"""Shared matplotlib style so every figure in the report/slides looks the same.

Colours follow a validated reference palette: the three (ordered) tiers use
an ordinal blue ramp (light -> dark = cheaper -> more expensive); single-series
charts use one blue; a second, contrasting series uses orange.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BLUE = "#2a78d6"       # series 1
DEEP = "#104281"       # darker step of the same blue ramp
ORANGE = "#eb6834"     # series 2
AQUA = "#1baf7a"       # series 3
RED = "#d03b3b"        # status: critical (errors)
TIER_COLORS = ["#86b6ef", "#2a78d6", "#104281"]   # Budget, Mid-range, Premium
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def apply():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK2,
        "lines.linewidth": 2, "lines.solid_capstyle": "round",
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)


def log_axis(ax, axis: str, ticks, fmt="{:g}"):
    """Log scale with plain-number major ticks and no minor tick labels."""
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    a.set_major_locator(FixedLocator(ticks))
    a.set_ticklabels([fmt.format(t) for t in ticks])
    a.set_minor_locator(NullLocator())
    a.set_minor_formatter(NullFormatter())
