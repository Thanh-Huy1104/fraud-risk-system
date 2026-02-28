import duckdb

def main():
    con = duckdb.connect("data/duckdb/fraud.duckdb")
    res1 = con.execute("SELECT COUNT(*) FROM transactions").fetchone()
    count = res1[0] if res1 is not None else 0
    print("ROW COUNT: ",  count)
    res2 = con.execute("DESCRIBE transactions").fetchall()
    print("COLUMNS:", res2)
    res3 = con.execute("SELECT AVG(Class) as fraud_rate FROM transactions").fetchone()
    fraud_rate = res3[0] if res3 is not None else 0
    print("AVG FRAUD RATE:", fraud_rate)
    res4 = con.execute("""
        SELECT 
            MIN(Amount) as min_amount,
            APPROX_QUANTILE(Amount, 0.5) as median_amount,
            APPROX_QUANTILE(Amount, 0.95) as p95_amount,
            MAX(Amount) as max_amount
        FROM transactions
    """).fetchone()
    if res4 is not None:
        print("AMOUNT STATS - MIN:", res4[0], "MEDIAN:", res4[1], "P95:", res4[2], "MAX:", res4[3])
    else:
        print("AMOUNT STATS - No data available")
    res5 = con.execute("SELECT SUM(CASE WHEN Amount IS NULL THEN 1 ELSE 0 END) AS null_amount, SUM(CASE WHEN Class  IS NULL THEN 1 ELSE 0 END) AS null_class FROM transactions").fetchone()
    if res5 is not None:
        print("NULL AMOUNT", res5[0], "NULL CLASS COUNT", res5[1])
    else:
        print("No nulls detected!")
    con.close()

if __name__ == "__main__":
    main()