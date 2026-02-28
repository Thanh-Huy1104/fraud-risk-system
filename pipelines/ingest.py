import argparse
import os
from pathlib import Path

import duckdb
import pandas as pd
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, "r"))

    raw_csv = cfg["dataset"]["raw_csv"]
    duckdb_path = cfg["paths"]["duckdb_path"]
    processed_dir = cfg["paths"]["data_processed"]

    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    Path(os.path.dirname(duckdb_path)).mkdir(parents=True, exist_ok=True)

    if not os.path.exists(raw_csv):
        raise FileNotFoundError(
            f"Missing dataset CSV at {raw_csv}. Put creditcard.csv there (data/raw/creditcard.csv)."
        )

    df = pd.read_csv(raw_csv)
    # Save Parquet for fast iteration
    parquet_path = os.path.join(processed_dir, "creditcard.parquet")
    df.to_parquet(parquet_path, index=False)

    con = duckdb.connect(duckdb_path)
    con.execute("CREATE OR REPLACE TABLE transactions AS SELECT * FROM read_parquet(?)", [parquet_path])
    con.close()

    print(f"✅ Ingested {len(df):,} rows")
    print(f"   Parquet: {parquet_path}")
    print(f"   DuckDB : {duckdb_path} (table: transactions)")


if __name__ == "__main__":
    main()