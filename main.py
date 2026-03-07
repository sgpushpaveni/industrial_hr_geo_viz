"""
main.py
-------
Entry-point script that runs the full pipeline:
  1. Load & merge state CSVs
  2. Clean the dataframe
  3. NLP categorization
  4. EDA (generates charts to outputs/)
  5. Print summary statistics

Run:
    python main.py

Follows PEP-8 coding standards.
"""

import os
import sys

# Ensure src/ is on the path
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from data_loader import load_all_states, clean_dataframe
from nlp_categorizer import add_industry_category
from eda import run_eda, compute_summary_stats


def main() -> None:
    """Execute the end-to-end data pipeline."""
    data_dir = os.path.join(ROOT, "data")
    output_dir = os.path.join(ROOT, "outputs")

    print("=" * 60)
    print("Industrial HR Geo-Visualization — Data Pipeline")
    print("=" * 60)

    # Step 1: Load
    print("\n[Step 1] Loading state CSV files …")
    raw_df = load_all_states(data_dir)

    # Step 2: Clean
    print("\n[Step 2] Cleaning dataframe …")
    clean_df = clean_dataframe(raw_df)

    # Step 3: NLP categorization
    print("\n[Step 3] Applying NLP industry categorization …")
    categorized_df = add_industry_category(clean_df)

    # Step 4: EDA
    print("\n[Step 4] Running EDA and generating charts …")
    charts = run_eda(categorized_df, output_dir)

    # Step 5: Summary
    print("\n[Step 5] Summary statistics")
    stats = compute_summary_stats(categorized_df)
    print("-" * 40)
    for key, value in stats.items():
        print(f"  {key:<35} : {value:,}" if isinstance(value, int) else f"  {key:<35} : {value}")

    print("\n" + "=" * 60)
    print(f"✅ Pipeline complete. Charts saved to: {output_dir}")
    print("  To launch the dashboard:  streamlit run app.py")
    print("=" * 60)

    # Save merged CSV for reference
    out_csv = os.path.join(output_dir, "merged_industrial_data.csv")
    os.makedirs(output_dir, exist_ok=True)
    categorized_df.to_csv(out_csv, index=False)
    print(f"  Merged dataset saved to : {out_csv}")


if __name__ == "__main__":
    main()
