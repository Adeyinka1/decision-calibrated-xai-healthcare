import os
import duckdb

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(PROJECT_ROOT, "mimiciv.duckdb")
SQL_DIR = os.path.join(PROJECT_ROOT, "sql")
OUT_TABLE = os.path.join(PROJECT_ROOT, "outputs", "tables", "model_table.parquet")


MIMIC_ROOT = r"C:\Users\adeyi\decision-calibrated-xai\data\mimiciv"

def run_sql(con, filename: str):
    path = os.path.join(SQL_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        sql = f.read().replace("{MIMIC_ROOT}", MIMIC_ROOT.replace("\\", "/"))
    con.execute(sql)

def main():
    con = duckdb.connect(DB_PATH)

    print("1) Creating source views...")
    run_sql(con, "01_create_sources.sql")

    print("2) Building cohort + labels...")
    run_sql(con, "02_cohort_labels.sql")

    print("3) Building 24h feature table...")
    run_sql(con, "03_features_24h.sql")

    print("4) Exporting modelling table to Parquet...")
    con.execute(f"COPY (SELECT * FROM features_24h) TO '{OUT_TABLE}' (FORMAT PARQUET);")

    n = con.execute("SELECT COUNT(*) FROM features_24h;").fetchone()[0]
    pos = con.execute("SELECT SUM(label_mortality) FROM features_24h;").fetchone()[0]
    print(f"✅ Done. Rows: {n:,} | Positive (mortality=1): {pos:,}")

if __name__ == "__main__":
    main()


