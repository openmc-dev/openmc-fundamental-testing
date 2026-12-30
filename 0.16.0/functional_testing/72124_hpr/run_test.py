# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from jade.config.atlas_config import PlotConfig, PlotType
from jade.post.plotter import CEPlot, COLORS as JADE_COLORS


OpenMC_version = "0.16.0"
TALLY = "FNG-SS_Al Reaction rate"
RATE_LABEL = "Reaction rate [10$^{24}$ reactions/source]"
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

COLORS = {"Experiment": "black", "MCNP": JADE_COLORS[0], "OpenMC": JADE_COLORS[1]}

JADE_RAW_RESULTS_URL = "https://raw.githubusercontent.com/JADE-V-V/JADE-RAW-RESULTS/main/"

def plot_tallies(results):
    """Plot reaction rates by cell with JADE's C/E ratio panel."""
    data = [(label, results[label].reset_index()) for label in LIBRARY_CODE]
    config = PlotConfig(
        name=TALLY, results=[TALLY], plot_type=PlotType.CE,
        title=TALLY,
        x_label="Cell", y_labels=[RATE_LABEL],
        x="Cell", y="Value", plot_args={"style": "point"},
    )
    fig, (ratio_ax,) = CEPlot(config, data).plot()[0]
    ratio_ax.legend(loc="best")
    fig.set_size_inches(8, 6)
    grid = fig.add_gridspec(2, 1, height_ratios=[3, 1])
    ratio_ax.set_subplotspec(grid[1])
    response_ax = fig.add_subplot(grid[0], sharex=ratio_ax)
    for label, frame in data:
        response_ax.errorbar(
            frame["Cell"], frame["Value"],
            yerr=frame["Value"] * frame["Error"],
            marker="o", capsize=3, color=COLORS[label], label=label,
        )
    response_ax.set_yscale("log")
    response_ax.set_ylabel(RATE_LABEL)
    response_ax.grid(True, which="both", alpha=0.3)
    response_ax.legend()
    response_ax.tick_params(labelbottom=False)
    ratio_ax.set_xticks(data[0][1]["Cell"])
    fig.subplots_adjust(hspace=0.1, top=0.87, bottom=0.12)
    fig.savefig(f"72124_{TALLY}.png".replace(" ", "_"), bbox_inches="tight")
    return fig

def load_results(cache_dir=".cache"):
    """Download files for each library and tally if not already present."""
    results = {}
    for label, library in LIBRARY_CODE.items():
        relative_path = f"{library}/FNG-SS/{TALLY}.csv"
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
        results[label] = pd.read_csv(path).rename(columns={"Cells": "Cell"}).set_index("Cell")
    return results

def t_test_calc(results):
    """Compare cells and append the mean absolute t as the Average row."""
    values = pd.DataFrame({label: frame["Value"] for label, frame in results.items()})
    errors = pd.DataFrame({
        label: frame["Value"] * frame["Error"]
        for label, frame in results.items()
    })
    values.index = values.index.map(str)
    errors.index = errors.index.map(str)

    table = pd.DataFrame({
        "Cell": [*values.index, "Average"],
    })
    for comparison, (left, right) in COMPARISONS.items():
        combined_error = np.sqrt(errors[left] ** 2 + errors[right] ** 2)
        if (combined_error == 0).any():
            raise ValueError(f"{comparison} has zero combined uncertainty")
        t = ((values[left] - values[right]) / combined_error).to_numpy()
        t = np.append(t, np.abs(t).mean())
        table[f"{comparison} t"] = t
        table[f"{comparison} pass"] = np.abs(t) < T_LIMIT
    return table

def plot_t_heatmap(details, pass_fail=False):
    """Plot |t| for each comparison (rows) at each cell and the mean (columns)."""
    columns = details["Cell"].drop_duplicates().tolist()
    heatmap = details.set_index("Cell")[[f"{c} t" for c in COMPARISONS]].abs().T
    heatmap.index = list(COMPARISONS)
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(columns)), 3.5))
    image = ax.imshow(
        heatmap.to_numpy(), cmap="RdYlGn_r", vmin=0, vmax=4, aspect="auto",
    )
    for row in range(len(heatmap)):
        for column in range(len(heatmap.columns)):
            value = heatmap.iat[row, column]
            text = ("PASS" if value < T_LIMIT else "FAIL") if pass_fail else f"{value:.1f}"
            ax.text(column, row, text, ha="center", va="center")
    ax.set_xticks(range(len(heatmap.columns)), labels=heatmap.columns)
    ax.set_yticks(range(len(heatmap)), labels=heatmap.index)
    ax.set(
        xlabel="Cell", ylabel="Comparison",
        title=f"{TALLY} t-test{' PASS/FAIL' if pass_fail else ''}",
    )
    fig.colorbar(image, ax=ax, label=r"$|t|$")
    fig.tight_layout()
    suffix = "_pass_fail" if pass_fail else ""
    fig.savefig(f"72124_{TALLY}_t_heatmap{suffix}.png".replace(" ", "_"))
    return fig

results = load_results(cache_dir=Path.cwd())
plot_tallies(results);


details = t_test_calc(results)

for pass_fail in (False, True):
    plot_t_heatmap(details, pass_fail=pass_fail)

# PASS only when the mean absolute OpenMC-MCNP t across cells is below T_LIMIT.
average_t = details.loc[details["Cell"] == "Average", "OpenMC-MCNP t"]
overall_pass = bool(
    (average_t.abs() < T_LIMIT).all()
)
result = 'PASS' if overall_pass else 'FAIL'
with open('results.txt', 'w') as results_file:
    results_file.write(result + '\n')
print(result)

if not overall_pass:
    raise SystemExit(1)

