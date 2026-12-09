# # FNG-HCPB Tritirum Production
# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from jade.config.atlas_config import PlotConfig, PlotType

# JADE selects Agg on import; restore the notebook's display backend.
_backend = plt.get_backend()
from jade.post.plotter import CEPlot, COLORS as JADE_COLORS
plt.switch_backend(_backend)

# %%
OpenMC_version = "0.16.0"
TALLY = "FNG-HCPB_H3 Tritium activity Pellet"
LIBRARY_CODE = {
    "Experiment": "ROOT/_exp_-_exp_",
    "MCNP": "ROOT/_mcnp_-_FENDL 3.2c_",
    "OpenMC": "openmc_archive/"+OpenMC_version+"/_openmc_-_FENDL 3.2c_",
}

COMPARISONS = {
    "OpenMC-EXP": ("OpenMC", "Experiment"),
    "MCNP-EXP": ("MCNP", "Experiment"),
    "OpenMC-MCNP": ("OpenMC", "MCNP"),
}
T_LIMIT = 1.95

COLORS = {"Experiment": "black", "MCNP": "tab:blue", "OpenMC": "tab:red"}

JADE_RAW_RESULTS_URL = "https://raw.githubusercontent.com/JADE-V-V/JADE-RAW-RESULTS/main/"

# %%
def align_results(results):
    """Align datasets by distance and pellet, not CSV row order."""
    aligned = {}
    for label in LIBRARY_CODE:
        frame = results[label][["Distance", "Pellet", "Value", "Error"]].copy()
        aligned[label] = frame.set_index(
            ["Distance", "Pellet"]
        ).sort_index()
    return aligned

# %%
def load_results(cache_dir=".cache"):
    """Download files for each library and tally if not already present."""
    results = {}
    for label, library in LIBRARY_CODE.items():
        relative_path = f"{library}/FNG-HCPB/{TALLY}.csv"
        path = Path(cache_dir) / relative_path
        if not path.exists():
            url = (
                JADE_RAW_RESULTS_URL + quote(relative_path, safe="/")
            )
            print(f"Downloading {label}: {TALLY}")
            with urlopen(url) as response:
                content = response.read()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        results[label] = pd.read_csv(path)
    return align_results(results)

# %%
def plot_tallies(results):
    """Plot responses with JADE's calculation/experiment comparisons."""
    figures = []
    for distance in results["Experiment"].index.unique("Distance"):
        data = [
            (label, results[label].loc[distance].reset_index())
            for label in LIBRARY_CODE
        ]
        config = PlotConfig(
            name=TALLY, results=[TALLY], plot_type=PlotType.CE,
            title=f"{TALLY} - Distance: {distance:g} cm",
            x_label="Pellet number", y_labels=["Activity [Bq/g]"],
            x="Pellet", y="Value", plot_args={"style": "point"},
        )
        fig, (ratio_ax,) = CEPlot(config, data).plot()[0]
        fig.set_size_inches(8, 6)
        grid = fig.add_gridspec(2, 1, height_ratios=[3, 1])
        ratio_ax.set_subplotspec(grid[1])
        response_ax = fig.add_subplot(grid[0], sharex=ratio_ax)
        for label, frame in data:
            response_ax.errorbar(
                frame["Pellet"], frame["Value"],
                yerr=frame["Value"] * frame["Error"],
                marker="o", capsize=3, color=COLORS[label], label=label,
            )
        response_ax.set_ylabel("Activity [Bq/g]")
        response_ax.grid(True, which="both", alpha=0.3)
        response_ax.legend()
        response_ax.tick_params(labelbottom=False)
        ratio_ax.set_xticks(data[0][1]["Pellet"])
        fig.subplots_adjust(hspace=0.1, top=0.87, bottom=0.12)
        fig.savefig(f"72122_{TALLY}_distance_{distance:g}.png".replace(" ", "_"))
        figures.append(fig)
    return figures

# %%
def t_test_calc(results):
    """Compare pellets and append the mean absolute pellet t at each distance."""
    tables = []
    for distance in results["Experiment"].index.unique("Distance"):
        values = pd.DataFrame({
            label: frame.loc[distance, "Value"]
            for label, frame in results.items()
        })
        errors = pd.DataFrame({
            label: frame.loc[distance, "Value"] * frame.loc[distance, "Error"]
            for label, frame in results.items()
        })
        values.index = values.index.map(str)
        errors.index = errors.index.map(str)

        table = pd.DataFrame({
            "Distance [cm]": distance,
            "Pellet": [*values.index, "Average"],
        })
        for comparison, (left, right) in COMPARISONS.items():
            combined_error = np.sqrt(errors[left] ** 2 + errors[right] ** 2)
            if (combined_error == 0).any():
                raise ValueError(
                    f"{comparison} has zero combined uncertainty at {distance:g} cm"
                )
            t = ((values[left] - values[right]) / combined_error).to_numpy()
            t = np.append(t, np.abs(t).mean())
            table[f"{comparison} t"] = t
            table[f"{comparison} pass"] = np.abs(t) < T_LIMIT
        tables.append(table)
    return pd.concat(tables, ignore_index=True)

# %%
def plot_t_heatmap(details, comparison="OpenMC-EXP t", pass_fail=False):
    """Plot absolute pellet t statistics and their descriptive mean."""
    pellets = details["Pellet"].drop_duplicates().tolist()
    heatmap = details.pivot(
        index="Distance [cm]", columns="Pellet", values=comparison,
    ).reindex(columns=pellets).abs()
    fig, ax = plt.subplots(figsize=(12, max(6, len(heatmap) * 0.4)))
    image = ax.imshow(
        heatmap.to_numpy(), cmap="RdYlGn_r", vmin=0, vmax=4, aspect="auto",
    )
    for row in range(len(heatmap)):
        for column in range(len(heatmap.columns)):
            value = heatmap.iat[row, column]
            text = ("PASS" if value < T_LIMIT else "FAIL") if pass_fail else f"{value:.1f}"
            ax.text(column, row, text, ha="center", va="center")
    ax.set_xticks(range(len(heatmap.columns)), labels=heatmap.columns)
    ax.set_yticks(range(len(heatmap)), labels=[f"{d:g}" for d in heatmap.index])
    ax.set(
        xlabel="Pellet", ylabel="Distance [cm]",
        title=(
            f"{comparison}-test{' PASS/FAIL' if pass_fail else ''}"
        ),
    )
    fig.colorbar(image, ax=ax, label=r"$|t|$")
    fig.tight_layout()
    plt.savefig(f"72122_{comparison}_heatmap.png".replace(" ", "_"))
    return fig

# %%
results = load_results(cache_dir=Path.cwd())

# %%
plot_tallies(results)

# %%
details = t_test_calc(results)

for pass_fail in (False, True):
    for comparison in COMPARISONS:
        plot_t_heatmap(details, f"{comparison} t", pass_fail=pass_fail)

# %%
# PASS only when every distance's OpenMC-MCNP t is below T_LIMIT.
average_t = details.loc[details["Pellet"] == "Average", "OpenMC-MCNP t"]
overall_pass = bool(
    (average_t.abs() < T_LIMIT).all()
)
result = 'PASS' if overall_pass else 'FAIL'
with open('results.txt', 'w') as results_file:
    results_file.write(result + '\n')
print(result)

if not overall_pass:
    raise SystemExit(1)


