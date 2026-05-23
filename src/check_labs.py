import duckdb

con = duckdb.connect("mimiciv.duckdb")

df = con.execute("""
SELECT itemid, COUNT(*) AS n
FROM labevents
GROUP BY itemid
ORDER BY n DESC
LIMIT 10;
""").df()

print(df)
