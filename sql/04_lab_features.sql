-- Lab feature extraction: mean, min, max in first 24h of ICU stay

CREATE OR REPLACE TABLE lab_features_24h AS
WITH labs_filtered AS (
  SELECT
    c.stay_id,
    l.itemid,
    l.valuenum
  FROM cohort c
  INNER JOIN labevents l
    ON c.hadm_id = l.hadm_id
   AND l.charttime >= c.intime
   AND l.charttime <  c.intime + INTERVAL '24 hours'
  WHERE l.itemid IN (
    50912, -- Creatinine
    51006, -- Urea Nitrogen (BUN)
    51301, -- WBC
    51222, -- Haemoglobin
    51265, -- Platelet Count
    51221  -- Haematocrit
  )
    AND l.valuenum IS NOT NULL
),

lab_aggregates AS (
  SELECT
    stay_id,

    AVG(CASE WHEN itemid = 50912 THEN valuenum END) AS creatinine_mean_24h,
    MIN(CASE WHEN itemid = 50912 THEN valuenum END) AS creatinine_min_24h,
    MAX(CASE WHEN itemid = 50912 THEN valuenum END) AS creatinine_max_24h,

    AVG(CASE WHEN itemid = 51006 THEN valuenum END) AS bun_mean_24h,
    MIN(CASE WHEN itemid = 51006 THEN valuenum END) AS bun_min_24h,
    MAX(CASE WHEN itemid = 51006 THEN valuenum END) AS bun_max_24h,

    AVG(CASE WHEN itemid = 51301 THEN valuenum END) AS wbc_mean_24h,
    MIN(CASE WHEN itemid = 51301 THEN valuenum END) AS wbc_min_24h,
    MAX(CASE WHEN itemid = 51301 THEN valuenum END) AS wbc_max_24h,

    AVG(CASE WHEN itemid = 51222 THEN valuenum END) AS hgb_mean_24h,
    MIN(CASE WHEN itemid = 51222 THEN valuenum END) AS hgb_min_24h,
    MAX(CASE WHEN itemid = 51222 THEN valuenum END) AS hgb_max_24h,

    AVG(CASE WHEN itemid = 51265 THEN valuenum END) AS platelet_mean_24h,
    MIN(CASE WHEN itemid = 51265 THEN valuenum END) AS platelet_min_24h,
    MAX(CASE WHEN itemid = 51265 THEN valuenum END) AS platelet_max_24h,

    AVG(CASE WHEN itemid = 51221 THEN valuenum END) AS hematocrit_mean_24h,
    MIN(CASE WHEN itemid = 51221 THEN valuenum END) AS hematocrit_min_24h,
    MAX(CASE WHEN itemid = 51221 THEN valuenum END) AS hematocrit_max_24h

  FROM labs_filtered
  GROUP BY stay_id
)

SELECT * FROM lab_aggregates;
