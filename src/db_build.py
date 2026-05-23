import os
import duckdb

#pointing to local MIMIC-IV folder
MIMIC_ROOT = r"C:\Users\adeyi\decision-calibrated-xai\data\mimiciv"

# building patients path
patients_path = os.path.join(MIMIC_ROOT, "hosp", "patients.csv.gz")
print("Trying:", patients_path)

#checking if patients.csv.gz exists
if not os.path.exists(patients_path):
    print("❌ File not found. Update MIMIC_ROOT to the correct folder.")
    raise SystemExit(1)

# connecting to database
con = duckdb.connect("mimiciv.duckdb")

query = "SELECT * FROM read_csv_auto(?) LIMIT 5;"
df = con.execute(query, [patients_path]).df()

print(df)
print("✅ DuckDB read patients.csv.gz successfully.")
