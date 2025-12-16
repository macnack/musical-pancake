import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from maploc.osm.viz import map_colors
from maploc.osm.parser import Groups


def _rgb01(c):
    return tuple(v / 255.0 for v in c)


def plot_osm_legend(save_path="osm_legend.png"):
    sections = [
        ("AREAS", ["void"] + Groups.areas),
        ("WAYS",  ["void"] + Groups.ways),
        ("NODES", Groups.nodes),
    ]

    fig, ax = plt.subplots(figsize=(6, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, sum(len(s[1]) + 1 for s in sections))
    ax.axis("off")

    y = ax.get_ylim()[1] - 1

    for title, labels in sections:
        # Section title
        ax.text(0.5, y + 0.3, title, fontsize=14, weight="bold")
        y -= 1

        for label in labels:
            if label in Groups.nodes:
                color = (0, 0, 0)   # nodes are drawn as black points
            else:
                color = map_colors.get(label, (128, 128, 128))

            rect = Rectangle(
                (0.5, y + 0.2),
                0.6,
                0.6,
                facecolor=_rgb01(color),
                edgecolor="black",
                linewidth=1.0,
            )
            ax.add_patch(rect)

            ax.text(1.4, y + 0.25, label, fontsize=12, va="bottom")
            y -= 1

        y -= 0.5  # space between sections

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    plot_osm_legend()
