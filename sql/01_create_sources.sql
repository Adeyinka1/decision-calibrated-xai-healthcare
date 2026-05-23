-- Source views over MIMIC-IV CSV.GZ files
CREATE OR REPLACE VIEW patients AS
SELECT * FROM read_csv_auto('{MIMIC_ROOT}/hosp/patients.csv.gz');

CREATE OR REPLACE VIEW admissions AS
SELECT * FROM read_csv_auto('{MIMIC_ROOT}/hosp/admissions.csv.gz');

CREATE OR REPLACE VIEW icustays AS
SELECT * FROM read_csv_auto('{MIMIC_ROOT}/icu/icustays.csv.gz');

-- To be used later for features)
CREATE OR REPLACE VIEW labevents AS
SELECT * FROM read_csv_auto('{MIMIC_ROOT}/hosp/labevents.csv.gz');

-- chartevents is huge; I’ll only query a 24h window later
CREATE OR REPLACE VIEW chartevents AS
SELECT * FROM read_csv_auto('{MIMIC_ROOT}/icu/chartevents.csv.gz');
