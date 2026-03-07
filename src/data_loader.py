"""
data_loader.py
--------------
Module for loading and merging state-wise industrial workforce CSV files.
Follows PEP-8 coding standards.
"""

import os
import glob
import re
import pandas as pd


def load_state_csv(filepath: str) -> pd.DataFrame:
    """
    Load a single state CSV and add a 'State' column derived from the filename.

    Parameters
    ----------
    filepath : str
        Absolute or relative path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded dataframe with an additional 'State' column.
    """
    df = pd.read_csv(filepath, encoding="latin-1")
    # Extract state name from filename
    basename = os.path.basename(filepath)
    # Pattern: DDW_B18sc_XXXX_NIC_FINAL_STATE_<STATE_NAME>-2011.csv
    match = re.search(r"STATE_(.+?)-2011", basename, re.IGNORECASE)
    state_name = match.group(1).replace("_", " ").title() if match else "Unknown"
    df["State"] = state_name
    return df


def load_all_states(data_dir: str) -> pd.DataFrame:
    """
    Load and merge all state CSV files found in the given directory.

    Parameters
    ----------
    data_dir : str
        Directory containing state CSV files matching the naming convention.

    Returns
    -------
    pd.DataFrame
        Merged dataframe across all states.
    """
    pattern = os.path.join(data_dir, "DDW_B18*.csv")
    files = sorted(glob.glob(pattern)) # Return a list of paths matching a pathname pattern
    if not files:
        raise FileNotFoundError(f"No CSV files found in: {data_dir}")

    frames = [load_state_csv(f) for f in files]
    merged = pd.concat(frames, ignore_index=True)
    print(f"[data_loader] Loaded {len(files)} state file(s) → {len(merged):,} rows")
    return merged


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and standardize the merged dataframe.

    Steps
    -----
    - Strip backtick prefixes from code columns.
    - Rename columns to snake_case friendly names.
    - Cast numeric worker columns to int (fill NaN → 0).
    - Remove aggregate / summary rows (District Code == '000').

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    # Strip backtick prefix from code columns
    for col in ["State Code", "District Code", "Division", "Group", "Class"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lstrip("`").str.strip()

    # Rename columns for usability
    rename_map = {
        "State Code": "state_code",
        "District Code": "district_code",
        "India/States": "india_states",
        "Division": "division",
        "Group": "group",
        "Class": "class",
        "NIC Name": "nic_name",
        "Main Workers - Total -  Persons": "mw_total_persons",
        "Main Workers - Total - Males": "mw_total_males",
        "Main Workers - Total - Females": "mw_total_females",
        "Main Workers - Rural -  Persons": "mw_rural_persons",
        "Main Workers - Rural - Males": "mw_rural_males",
        "Main Workers - Rural - Females": "mw_rural_females",
        "Main Workers - Urban -  Persons": "mw_urban_persons",
        "Main Workers - Urban - Males": "mw_urban_males",
        "Main Workers - Urban - Females": "mw_urban_females",
        "Marginal Workers - Total -  Persons": "mgw_total_persons",
        "Marginal Workers - Total - Males": "mgw_total_males",
        "Marginal Workers - Total - Females": "mgw_total_females",
        "Marginal Workers - Rural -  Persons": "mgw_rural_persons",
        "Marginal Workers - Rural - Males": "mgw_rural_males",
        "Marginal Workers - Rural - Females": "mgw_rural_females",
        "Marginal Workers - Urban -  Persons": "mgw_urban_persons",
        "Marginal Workers - Urban - Males": "mgw_urban_males",
        "Marginal Workers - Urban - Females": "mgw_urban_females",
        "State": "state",
    }
    df = df.rename(columns=rename_map)

    # Numeric columns
    numeric_cols = [c for c in df.columns if c.startswith(("mw_", "mgw_"))]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # Remove total/summary rows (district_code == '000' and division == '00')
    df = df[~((df["district_code"] == "000") & (df["division"] == "00"))]
    df = df.reset_index(drop=True)

    print(f"[data_loader] After cleaning: {len(df):,} rows")
    return df
