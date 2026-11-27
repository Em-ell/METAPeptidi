
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Putanje do mapa projekta
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "amp_dataset.csv"
PLOTS_DIR = PROJECT_DIR / "results" / "plots"

# Stvaranje mape za grafove ako već ne postoji
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    # 1. Učitavanje dataseta
    df = pd.read_csv(DATA_PATH)

    print("DATASET INFORMATION")
    print("-------------------")

    # 2. Osnovne informacije
    print(f"Number of peptides: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")

    print("\nFirst five rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate peptide sequences:")
    print(df["peptide"].duplicated().sum())

    # 3. Raspodjela AMP oznaka
    print("\nAMP distribution:")
    print(df["AMP"].value_counts().sort_index())

    # 4. Izračun duljine peptidnih sekvenci
    df["length"] = df["peptide"].str.len()

    print("\nPeptide length statistics:")
    print(df["length"].describe())

    # 5. Graf raspodjele AMP oznaka
    amp_counts = df["AMP"].value_counts().sort_index()
    amp_percentages = amp_counts / len(df) * 100

    fig, ax = plt.subplots(figsize=(8, 5))

    # Stupčasti graf
    bars = ax.bar(
        ["Inactive (0)", "Active (1)"],
        amp_counts.values,
        color="#8174A8",
        edgecolor="white",
        linewidth=1.5,
        width=0.55
    )

    # Broj peptida i postotak iznad stupaca
    for bar, count, percentage in zip(
        bars, amp_counts.values, amp_percentages.values
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 100,
            f"{count:,}\n({percentage:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold"
        )

    # Naslov i oznake osi
    ax.set_title(
        "Distribution of AMP Classes",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("AMP Class", fontsize=12)
    ax.set_ylabel("Number of Peptides", fontsize=12)

    # Uređenje grafa
    ax.set_ylim(0, max(amp_counts.values) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    # Spremanje grafa
    fig.savefig(
        PLOTS_DIR / "amp_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


    # 6. Graf duljine peptida
    fig, ax = plt.subplots(figsize=(10, 6))

    # Prosječna duljina peptida
    mean_length = df["length"].mean()

    # Histogram
    ax.hist(
        df["length"],
        bins=range(1, 52, 2),
        color="#8174A8",
        edgecolor="white",
        linewidth=1.2,
        alpha=0.9
    )

    # Linija prosječne duljine
    ax.axvline(
        mean_length,
        color="#C65F70",
        linestyle="--",
        linewidth=2,
        label=f"Mean length: {mean_length:.2f}"
    )

    # Naslov i oznake osi
    ax.set_title(
        "Distribution of Peptide Lengths",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    ax.set_xlabel("Peptide Length (amino acids)", fontsize=12)
    ax.set_ylabel("Number of Peptides", fontsize=12)

    # Uređenje grafa
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(frameon=False, fontsize=10)

    fig.tight_layout()

    # Spremanje grafa
    fig.savefig(
        PLOTS_DIR / "peptide_lengths.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
