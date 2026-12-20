"""Fonts and plot style shared by all figures.

Labels, titles and legends are set in STIX, like the mathematics, and the
tick numbers in DejaVu Sans.

Usage::

    plt.rcParams.update({**FONT_RC, "font.size": 8, ...})
    ...
    set_tick_label_font(fig)   # after all axes, insets and colorbars exist
    fig.savefig(...)

Tick labels must be plain text to be set in the tick font: write multiples
of pi with the character "π" and powers of ten with ``power_of_ten``.
"""

import matplotlib as mpl

FONT_RC = {"font.family": "STIXGeneral", "mathtext.fontset": "stix"}
TICK_FONT = "DejaVu Sans"
_SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def power_of_ten(exponent: int) -> str:
    """Plain-text tick label of 10**exponent, e.g. 10⁻⁴."""
    return "10" + str(int(exponent)).translate(_SUPERSCRIPTS)


def set_tick_label_font(fig) -> None:
    """Set the tick labels of every axes of ``fig`` in ``TICK_FONT``.

    Tick labels written as mathtext are not affected and stay in STIX.
    """
    pending = list(fig.axes)
    while pending:
        ax = pending.pop()
        ax.tick_params(which="both", labelfontfamily=TICK_FONT)
        pending.extend(ax.child_axes)


def configure_plot_style() -> None:
    """Set portable fonts and compact labels for exported figures."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 110,
            "savefig.dpi": 220,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
