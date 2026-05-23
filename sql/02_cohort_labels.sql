-- Cohort: Adults, first ICU stay per patient, join with admissions
-- Label: in-hospital mortality (hospital_expire_flag)

CREATE OR REPLACE TABLE cohort AS
WITH adult_patients AS (
  SELECT subject_id
  FROM patients
  WHERE anchor_age >= 18
),
stays AS (
  SELECT
    i.subject_id,
    i.hadm_id,
    i.stay_id,
    i.intime,
    i.outtime,
    ROW_NUMBER() OVER (PARTITION BY i.subject_id ORDER BY i.intime) AS rn
  FROM icustays i
  INNER JOIN adult_patients a USING (subject_id)
  WHERE i.hadm_id IS NOT NULL
),
first_stay AS (
  SELECT * FROM stays WHERE rn = 1
)
SELECT
  f.subject_id,
  f.hadm_id,
  f.stay_id,
  f.intime,
  f.outtime,
  a.admittime,
  a.dischtime,
  a.hospital_expire_flag AS label_mortality
FROM first_stay f
INNER JOIN admissions a
  ON f.hadm_id = a.hadm_id;
