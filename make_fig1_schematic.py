import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch


def make_fig1(out_pdf: str, out_png: str):
    """Generate a schematic for an N=5 transfer-printed TMD multijunction stack.

    Notes
    -----
    - The color palette is chosen to reflect the photon-energy ordering:
      high-energy (top) in blue hues and low-energy (bottom) in red hues.
    - The layout is tuned for journal embedding (avoid overlaps after tight bounding-box crop).
    """

    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.10)  # extra headroom for the "Sunlight" label/arrows
    ax.axis('off')

    # Stack region
    x0, x1 = 0.06, 0.44

    # Vertical layout (top -> bottom)
    y_top_e0, y_top_e1 = 0.86, 0.96
    y_stack_top = 0.84
    y_stack_bot = 0.22
    y_back0, y_back1 = 0.06, 0.16

    # Colors (blue-to-red for bandgap gradient)
    cell_colors = [
        '#6a7ad5',
        '#47ded7',
        '#b6fd63',
        '#feb65a',
        '#cf5035',
    ]
    inter_color = '#d9d9d9'
    electrode_color = '#f2f2f2'

    # --- Sunlight arrows ---
    ax.text((x0 + x1) / 2, 1.095, 'Sunlight', ha='center', va='top', fontsize=20)
    for dx in [0.12, 0.25, 0.38]:
        ax.annotate(
            '',
            xy=(dx, y_top_e1 - 0.005),
            xytext=(dx, 1.055),
            arrowprops=dict(arrowstyle='-|>', lw=2, color='#f4a742'),
        )

    # --- Top electrode ---
    ax.add_patch(
        Rectangle(
            (x0, y_top_e0),
            x1 - x0,
            y_top_e1 - y_top_e0,
            facecolor=electrode_color,
            edgecolor='black',
            lw=1.5,
        )
    )
    ax.text(
        (x0 + x1) / 2,
        (y_top_e0 + y_top_e1) / 2,
        'Transparent electrode\n(ITO / graphene)',
        ha='center',
        va='center',
        fontsize=14,
    )

    # --- Subcells + interlayers ---
    Eg = [2.10, 1.78, 1.50, 1.24, 1.00]

    # 5 cells + 4 interlayers (chosen for visual clarity)
    h_cell = 0.115
    h_inter = 0.022
    y_start = y_stack_top

    for i in range(5):
        y1 = y_start - i * (h_cell + h_inter)
        y0 = y1 - h_cell

        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                h_cell,
                facecolor=cell_colors[i],
                edgecolor='black',
                lw=1.2,
            )
        )
        ax.text(
            (x0 + x1) / 2,
            y0 + 0.67 * h_cell,
            f'TMD subcell {i+1}',
            ha='center',
            va='center',
            fontsize=15,
            fontweight='bold',
        )
        ax.text(
            (x0 + x1) / 2,
            y0 + 0.33 * h_cell,
            rf'$E_g\approx {Eg[i]:.2f}\ \mathrm{{eV}}$',
            ha='center',
            va='center',
            fontsize=15,
        )

        if i < 4:
            yi0 = y0 - h_inter
            ax.add_patch(
                Rectangle(
                    (x0, yi0),
                    x1 - x0,
                    h_inter,
                    facecolor=inter_color,
                    edgecolor='black',
                    lw=1.0,
                )
            )

    # --- Back reflector ---
    ax.add_patch(
        Rectangle(
            (x0, y_back0),
            x1 - x0,
            y_back1 - y_back0,
            facecolor=inter_color,
            edgecolor='black',
            lw=1.5,
        )
    )
    ax.text(
        (x0 + x1) / 2,
        (y_back0 + y_back1) / 2,
        'Back reflector / metal electrode',
        ha='center',
        va='center',
        fontsize=14,
    )

    # --- Emission channels and notes (right side) ---
    ax_x = 0.55
    y_up0, y_up1 = 0.30, 0.82

    # Upward arrow
    ax.add_patch(
        FancyArrowPatch(
            (ax_x, y_up0),
            (ax_x, y_up1),
            arrowstyle='-|>',
            mutation_scale=18,
            lw=2.0,
            linestyle='--',
            color='black',
        )
    )
    # Downward arrow
    ax.add_patch(
        FancyArrowPatch(
            (ax_x, y_up1 - 0.02),
            (ax_x, y_up0 + 0.02),
            arrowstyle='-|>',
            mutation_scale=18,
            lw=2.0,
            linestyle='--',
            color='black',
        )
    )

    ax.text(
        ax_x + 0.015,
        y_up1 - 0.03,
        r'$\Phi^{\uparrow}_{\mathrm{ext}}$',
        ha='left',
        va='center',
        fontsize=14,
    )
    ax.text(
        ax_x + 0.015,
        y_up0 + 0.03,
        r'$\Phi^{\downarrow}_{\mathrm{ext}}$',
        ha='left',
        va='center',
        fontsize=14,
    )

    ax.text(
        0.63,
        0.70,
        'Reciprocal stack:\nBidirectional luminescence\n$\\Rightarrow$ luminescent coupling\nand emission-channel entropy',
        ha='left',
        va='center',
        fontsize=16,
    )

    ax.text(
        0.63,
        0.38,
        'Optional mitigation:\nintermediate mirrors / angular filters\n(or nonreciprocal optical layer)\n$\\Rightarrow$ suppress downward emission',
        ha='left',
        va='center',
        fontsize=15,
    )

    fig.tight_layout(pad=0.2)
    fig.savefig(out_pdf, dpi=300, bbox_inches='tight')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    make_fig1(
        out_pdf='../figures/Fig1_stack_schematic_N5.pdf',
        out_png='../figures/Fig1_stack_schematic_N5.png',
    )
