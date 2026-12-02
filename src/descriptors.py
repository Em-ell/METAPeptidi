
from pathlib import Path
import pandas as pd
from peptides import Peptide


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "amp_dataset.csv"
RESULTS_DIR = PROJECT_ROOT / "results"

OUTPUT_PATH = RESULTS_DIR / "amp_descriptors.csv"


def calculate_descriptors():

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    print(f"Loaded {len(df)} peptide sequences.")

    # Calculate all descriptors for each peptide
    descriptor_rows = []
    errors = []

    for index, sequence in enumerate(df["peptide"]):

        try:
            descriptors = Peptide(sequence).descriptors()
            descriptor_rows.append(descriptors)

        except Exception as error:
            print(f"Error in row {index}: {error}")
            descriptor_rows.append({})
            errors.append(index)

    # Convert descriptors into a DataFrame
    descriptors_df = pd.DataFrame(descriptor_rows)

    # Combine original data with calculated descriptors
    final_df = pd.concat(
        [
            df[["peptide", "AMP"]].reset_index(drop=True),
            descriptors_df
        ],
        axis=1
    )

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_PATH, index=False)

    # Display results
    print("\nDescriptor calculation completed!")
    print(f"Number of peptides: {len(final_df)}")
    print(f"Number of descriptors: {len(descriptors_df.columns)}")
    print(f"Number of failed sequences: {len(errors)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    calculate_descriptors()
