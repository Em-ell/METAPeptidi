
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "results" / "amp_descriptors.csv"
CLEANED_FILE = PROJECT_ROOT / "results" / "amp_descriptors_cleaned.csv"

PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def analyze_descriptors():

    # Load original dataset
    df = pd.read_csv(INPUT_FILE)

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Number of peptides: {len(df)}")
    print(f"Number of descriptor columns: {len(df.columns) - 2}")
    print(f"Total number of columns: {len(df.columns)}")

    # Keep a copy for cleaning
    cleaned_df = df.copy()

    descriptor_columns = [
        col for col in cleaned_df.columns
        if col not in ["peptide", "AMP"]
    ]

    changes_made = False

    # ==========================================
    # 1. MISSING VALUES
    # ==========================================

    print("\n========== MISSING VALUES ==========")

    missing_values = cleaned_df.isnull().sum()
    missing_columns = missing_values[missing_values > 0]

    print(f"Total missing values: {missing_values.sum()}")
    print(f"Columns with missing values: {len(missing_columns)}")

    if len(missing_columns) > 0:
        print("\nColumns containing missing values:")
        print(missing_columns)

        # Rows without peptide sequence or AMP label cannot be used
        before = len(cleaned_df)

        cleaned_df = cleaned_df.dropna(subset=["peptide", "AMP"])

        removed_rows = before - len(cleaned_df)

        if removed_rows > 0:
            print(f"Removed {removed_rows} rows with missing peptide or AMP.")
            changes_made = True

    # ==========================================
    # 2. INFINITE AND NON-NUMERIC VALUES
    # ==========================================

    print("\n========== INVALID VALUES ==========")

    for col in descriptor_columns:

        # Convert descriptor values to numeric
        converted = pd.to_numeric(cleaned_df[col], errors="coerce")

        if converted.isna().sum() > cleaned_df[col].isna().sum():
            print(f"Non-numeric values found in: {col}")
            changes_made = True

        cleaned_df[col] = converted

    # Replace positive and negative infinity with NaN
    infinite_count = np.isinf(
        cleaned_df[descriptor_columns].to_numpy(dtype=float)
    ).sum()

    print(f"Infinite values: {infinite_count}")

    if infinite_count > 0:
        cleaned_df[descriptor_columns] = (
            cleaned_df[descriptor_columns].replace([np.inf, -np.inf], np.nan)
        )
        changes_made = True

    # ==========================================
    # 3. HANDLE MISSING DESCRIPTOR VALUES
    # ==========================================

    print("\n========== HANDLING MISSING VALUES ==========")

    missing_descriptors = cleaned_df[descriptor_columns].isnull().sum()
    missing_descriptors = missing_descriptors[missing_descriptors > 0]

    if len(missing_descriptors) > 0:

        print("Missing descriptor values:")
        print(missing_descriptors)

        # Remove descriptors that contain no usable values
        all_missing = cleaned_df[descriptor_columns].columns[
            cleaned_df[descriptor_columns].isnull().all()
        ]

        if len(all_missing) > 0:
            print(f"Removed descriptors with no valid values: {list(all_missing)}")
            cleaned_df = cleaned_df.drop(columns=all_missing)
            changes_made = True

        # Fill remaining missing values with the median
        remaining_descriptors = [
            col for col in cleaned_df.columns
            if col not in ["peptide", "AMP"]
        ]

        for col in remaining_descriptors:
            if cleaned_df[col].isnull().any():
                median_value = cleaned_df[col].median()
                cleaned_df[col] = cleaned_df[col].fillna(median_value)

                print(f"Filled missing values in {col} with median: {median_value}")
                changes_made = True

    # ==========================================
    # 4. DUPLICATE ROWS
    # ==========================================

    print("\n========== DUPLICATE ROWS ==========")

    duplicate_rows = cleaned_df.duplicated().sum()
    print(f"Duplicate rows: {duplicate_rows}")

    if duplicate_rows > 0:
        cleaned_df = cleaned_df.drop_duplicates()
        print(f"Removed {duplicate_rows} duplicate rows.")
        changes_made = True

    # ==========================================
    # 5. DUPLICATE DESCRIPTORS
    # ==========================================

    print("\n========== DUPLICATE DESCRIPTORS ==========")

    descriptor_columns = [
        col for col in cleaned_df.columns
        if col not in ["peptide", "AMP"]
    ]

    duplicate_descriptors = cleaned_df[descriptor_columns].T.duplicated()

    duplicate_count = duplicate_descriptors.sum()

    print(f"Duplicate descriptor columns: {duplicate_count}")

    if duplicate_count > 0:

        columns_to_remove = duplicate_descriptors[
            duplicate_descriptors
        ].index.tolist()

        print(f"Removed descriptors: {columns_to_remove}")

        cleaned_df = cleaned_df.drop(columns=columns_to_remove)
        changes_made = True

    # ==========================================
    # 6. CONSTANT DESCRIPTORS
    # ==========================================

    print("\n========== CONSTANT DESCRIPTORS ==========")

    descriptor_columns = [
        col for col in cleaned_df.columns
        if col not in ["peptide", "AMP"]
    ]

    constant_descriptors = [
        col for col in descriptor_columns
        if cleaned_df[col].nunique(dropna=False) <= 1
    ]

    print(f"Constant descriptors: {len(constant_descriptors)}")

    if len(constant_descriptors) > 0:

        print(f"Removed descriptors: {constant_descriptors}")

        cleaned_df = cleaned_df.drop(columns=constant_descriptors)
        changes_made = True

    # ==========================================
    # 7. SELECT DATASET FOR FURTHER ANALYSIS
    # ==========================================

    print("\n========== FINAL DATASET ==========")

    if changes_made:

        cleaned_df.to_csv(CLEANED_FILE, index=False)

        print("Changes were necessary.")
        print(f"Cleaned dataset saved to: {CLEANED_FILE}")

        analysis_df = cleaned_df

    else:

        print("No problems found. Original dataset will be used.")

        analysis_df = df

    print(f"Number of peptides: {len(analysis_df)}")
    print(f"Number of descriptors: {len(analysis_df.columns) - 2}")
    print(f"Total number of columns: {len(analysis_df.columns)}")

    # ==========================================
    # 8. DESCRIPTIVE STATISTICS
    # ==========================================

    print("\n========== DESCRIPTIVE STATISTICS ==========")

    analysis_descriptors = analysis_df.drop(
        columns=["peptide", "AMP"]
    )

    
    print(analysis_descriptors.describe().T)

    # ==========================================
    # 9. BOXPLOT - ALL DESCRIPTORS
    # ==========================================

    print("\n========== DESCRIPTOR BOXPLOT ==========")

    # Standardize descriptors only for visualization
    standardized_df = (
        analysis_descriptors - analysis_descriptors.mean()
    ) / analysis_descriptors.std()

    # Create figure
    plt.figure(figsize=(20, 8))

    # Create boxplot
    plt.boxplot(
        standardized_df.values,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#C65F70", linewidth=1.5),
        boxprops=dict(facecolor="#8174A8", alpha=0.8),
        whiskerprops=dict(color="#8174A8"),
        capprops=dict(color="#8174A8")
    )

    # Labels and title
    plt.title(
        "Distribution of Peptide Descriptors",
        fontsize=16,
        fontweight="bold",
        pad=15
    )

    plt.xlabel("Descriptors", fontsize=12)
    plt.ylabel("Standardized Values", fontsize=12)

    # X-axis labels
    plt.xticks(
        range(1, len(analysis_descriptors.columns) + 1),
        analysis_descriptors.columns,
        rotation=90,
        fontsize=8
    )

    # Grid and appearance
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)

    plt.tight_layout()

    # Save plot
    plot_path = PLOTS_DIR / "descriptor_boxplot.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()

    print(f"Boxplot saved to: {plot_path}")


    return analysis_df


if __name__ == "__main__":
    analysis_df = analyze_descriptors()
