-- Features from first 24h of ICU stay.
-- Start with demographics + admission attributes + core labs.

CREATE OR REPLACE TABLE features_24h AS
WITH base AS (
  SELECT
    c.subject_id,
    c.hadm_id,
    c.stay_id,
    c.intime,
    c.intime + INTERVAL '24 hours' AS t_end,
    p.gender,
    p.anchor_age,
    a.admission_type,
    a.insurance,
    a.language,
    a.marital_status,
    a.race,
    c.label_mortality
  FROM cohort c
  INNER JOIN patients p USING (subject_id)
  INNER JOIN admissions a USING (hadm_id)
),
labs_24h AS (
  SELECT
    c.hadm_id,
    -- simple aggregates (I’ll expand to itemid-specific labs next)
    COUNT(*) AS lab_count_24h
  FROM cohort c
  INNER JOIN labevents l
    ON c.hadm_id = l.hadm_id
   AND l.charttime >= c.intime
   AND l.charttime <  c.intime + INTERVAL '24 hours'
  GROUP BY c.hadm_id
)
SELECT
  b.*,
  COALESCE(l.lab_count_24h, 0) AS lab_count_24h
FROM base b
LEFT JOIN labs_24h l
  ON b.hadm_id = l.hadm_id;
