"""Common style of the figures."""

import matplotlib as mpl
import matplotlib.pyplot as plt

from common import FIGURES

COLOR = dict(
    blue="#1F4E9E",
    red="#C8281E",
    green="#1E7F3C",
    orange="#D9730D",
    purple="#5B3A9E",
    teal="#0B7A75",
    gold="#B8860B",
    pink="#C2408F",
    brown="#7A4A2B",
)
BEST = "#1E8E3E"
SIZE = 10
_SERIF = "Liberation Serif"

mpl.rcParams.update(
    {
        "font.family": [_SERIF, "DejaVu Sans"],
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "mathtext.fontset": "custom",
        "mathtext.rm": f"{_SERIF}:bold",
        "mathtext.it": f"{_SERIF}:bold:italic",
        "mathtext.bf": f"{_SERIF}:bold",
        "font.size": SIZE,
        "axes.labelsize": SIZE,
        "axes.titlesize": SIZE,
        "xtick.labelsize": SIZE,
        "ytick.labelsize": SIZE,
        "legend.fontsize": SIZE,
        "axes.linewidth": 1.1,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 1,
        "ytick.major.width": 1,
        "legend.edgecolor": "black",
        "legend.fancybox": False,
        "legend.framealpha": 1,
        "legend.handlelength": 1.6,
        "legend.columnspacing": 1.1,
        "legend.handletextpad": 0.5,
        "legend.borderpad": 0.35,
        "pdf.fonttype": 42,
        "savefig.pad_inches": 0.02,
    }
)


def title(ax, text, pad=4, **kwargs):
    ax.set_title(text, loc="left", fontweight="bold", fontsize=SIZE, pad=pad, **kwargs)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", dpi=350)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", dpi=170)
    plt.close(fig)
    print("saved", name, flush=True)


def colorbar(fig, image, ax, ticks, label, bottom=None):
    """Narrow color bar at the right edge of the figure, as high as ax (or from the bottom axes to ax)."""
    p, q = ax.get_position(), (bottom or ax).get_position()
    cax = fig.add_axes([0.915, q.y0, 0.013, p.y1 - q.y0])
    bar = fig.colorbar(image, cax=cax, ticks=ticks)
    bar.ax.minorticks_off()
    bar.ax.set_title(label, fontsize=SIZE, pad=5)
