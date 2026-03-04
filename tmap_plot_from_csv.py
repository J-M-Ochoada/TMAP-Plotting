import numpy as np
import pandas as pd
import tmap as tm
from faerun import Faerun
from rdkit.Chem import AllChem, Descriptors
from mhfp.encoder import MHFPEncoder
import matplotlib.pyplot as plt

def main():
    """ Main function """

    # Load the CSV file
    df = pd.read_csv("TestedCompounds_scaffolds.csv").dropna(subset=["SMILES"]).reset_index(drop=True)
    print(df.head())

    # Initialize the MHFP encoder and LSH Forest
    enc = MHFPEncoder()
    lf = tm.LSHForest(2048, 128)

    # Prepare containers for fingerprints, labels, targets, sources, and ratios
    fps = []
    labels = []
    targets = []
    sources = []
    ratios = []

    # Iterate through the dataset and process molecules
    total = len(df)
    for i, row in df.iterrows():
        if i % 1000 == 0 and i > 0:
            print(f"{round(100 * (i / total))}% done ...")

        smiles = row["SMILES"]
        mol = AllChem.MolFromSmiles(smiles)

        # Validate the molecule and generate fingerprints
        if mol and mol.GetNumAtoms() > 5 and smiles.count(".") < 2:
            fps.append(tm.VectorUint(enc.encode_mol(mol, min_radius=0)))
            # Add Target information to the tooltip
            labels.append(f'{smiles}__{row["ID"]}__Target: {row["Target"]}')
            targets.append(str(row["Target"]))  # Ensure all targets are strings
            sources.append(str(row["Source"]))  # Ensure all sources are strings
            ratios.append(float(row["Ratio"]))  # Ensure ratios are floats

    # Add fingerprints to the LSH Forest and index them
    lf.batch_add(fps)
    lf.index()

    # Compute the layout using tmap
    cfg = tm.LayoutConfiguration()
    cfg.k = 100
    cfg.sl_repeats = 2
    cfg.mmm_repeats = 2
    cfg.node_size = 2
    x, y, s, t, _ = tm.layout_from_lsh_forest(lf, config=cfg)

    # Create colormaps for visualization
    unique_targets = sorted(set(targets))
    target_map = {target: idx for idx, target in enumerate(unique_targets)}
    target_colors = [target_map[target] for target in targets]

    unique_sources = sorted(set(sources))
    source_map = {source: idx for idx, source in enumerate(unique_sources)}
    source_colors = [source_map[source] for source in sources]

    ratio_colors = [ratio / max(ratios) for ratio in ratios]  # Normalize ratios to [0, 1]

    custom_cmap_targets = plt.cm.get_cmap("viridis", len(unique_targets))
    custom_cmap_sources = plt.cm.get_cmap("plasma", len(unique_sources))
    custom_cmap_ratios = plt.cm.get_cmap("coolwarm")

    # --- Faerun interactive plot (unchanged) ---
    f = Faerun(
        clear_color="#222222",
        coords=False,
        view="front",
        impress='made with <a href="http://tmap.gdb.tools" target="_blank">tmap</a><br />and <a href="https://github.com/reymond-group/faerun-python" target="_blank">faerun</a>',
    )

    f.add_scatter(
        "MoleculePlot",
        {
            "x": x,
            "y": y,
            "c": [target_colors, source_colors, ratio_colors],  # Multiple color options
            "labels": labels,  # Tooltip content
        },
        shader="smoothCircle",
        colormap=[custom_cmap_targets, custom_cmap_sources, custom_cmap_ratios],
        point_scale=2.5,
        categorical=[True, True, False],  # Target and Source are categorical, Ratio is continuous
        has_legend=True,
        legend_labels=[
            [(idx, str(target)) for idx, target in enumerate(unique_targets)],
            [(idx, str(source)) for idx, source in enumerate(unique_sources)],
            None,  # Continuous data doesn't need explicit labels
        ],
        series_title=["Target", "Source", "Ratio"],  # Titles for each legend
        max_legend_label=[None, None, str(round(max(ratios), 2))],
        min_legend_label=[None, None, str(round(min(ratios), 2))],
    )

    f.add_tree("MoleculeTree", {"from": s, "to": t}, point_helper="MoleculePlot")

    # Save the interactive plot
    f.plot("molecule_plot", template="smiles")

    # --- Static SVG plot with matplotlib (updated to plot valid sources on top) ---
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=(14, 12))

    # Convert to numpy arrays for masking
    x_np = np.array(x)
    y_np = np.array(y)
    sources_np = np.array(sources, dtype=object)
    source_colors_np = np.array(source_colors)

    # Mask for real NaN and string 'nan'
    is_nan = (sources_np == 'nan') | pd.isna(sources_np)
    is_valid = ~is_nan

    # Draw tree edges first (light gray lines)
    for src, dst in zip(s, t):
        ax.plot([x[src], x[dst]], [y[src], y[dst]], color="black", linewidth=0.5, zorder=1)

    # Plot NaN sources first (background, gray)
    if np.any(is_nan):
        ax.scatter(
            x_np[is_nan], y_np[is_nan],
            c="lightgray",
            s=20,
            alpha=0.5,
            edgecolors="none",
            zorder=2,
            label="NaN"
        )

    # Plot valid sources on top (colored)
    if np.any(is_valid):
        sc = ax.scatter(
            x_np[is_valid], y_np[is_valid],
            c="red",
            #c=source_colors_np[is_valid].astype(float),
            #cmap=custom_cmap_sources,
            s=40,
            alpha=1,
            edgecolors="none",
            zorder=3
        )

    plt.xlabel("tmap X")
    plt.ylabel("tmap Y")
    plt.title("Molecule Plot with Tree (Source colored)")

    # Legend for valid sources and NaN
    patches = [
        mpatches.Patch(
            color=custom_cmap_sources(source_map[source]),
            label=source
        )
        for source in unique_sources if source != 'nan' and not pd.isna(source)
    ]
    if np.any(is_nan):
        patches.append(mpatches.Patch(color="lightgray", label="NaN"))
    ax.legend(handles=patches, title="Source", loc="best", fontsize="small")

    plt.tight_layout()
    plt.savefig("molecule_plot_by_source.svg", format="svg", dpi=900)
    plt.close()

if __name__ == "__main__":
    main()
