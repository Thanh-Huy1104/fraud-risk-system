import duckdb

DB_PATH = "data/duckdb/fraud.duckdb"

TRAIN_Q = 0.7
VAL_Q = 0.85

def main():
    con = duckdb.connect(DB_PATH)

    res1 = con.execute("SELECT quantile_cont(Time, ?) FROM transactions", [TRAIN_Q]).fetchone()
    t70 = res1[0] if res1 is not None else None
    
    res2 = con.execute("SELECT quantile_cont(Time, ?) FROM transactions", [VAL_Q]).fetchone()
    t85 = res2[0] if res2 is not None else None

    print(f"Time cutoffs: t70={t70:.3f}, t85={t85:3f}")

    con.execute("DROP TABLE IF EXISTS train_transactions")
    con.execute("DROP TABLE IF EXISTS val_transactions")
    con.execute("DROP TABLE IF EXISTS test_transactions")

    con.execute("""
        CREATE TABLE train_transactions AS
        SELECT * FROM transactions
        WHERE Time <= ?
        ORDER BY Time 
    """, [t70])

    con.execute("""
        CREATE TABLE val_transactions AS
        SELECT * FROM transactions
        WHERE Time > ? and Time <= ?
        ORDER BY Time 
    """, [t70, t85])

    con.execute("""
        CREATE TABLE test_transactions AS
        SELECT * FROM transactions
        WHERE Time > ?
        ORDER BY Time 
    """, [t85])

    for name in ["train_transactions", "val_transactions", "test_transactions"]:
        result = con.execute(f"""
           SELECT
              COUNT(*) AS rows,
              SUM(Class) AS frauds,
              AVG(Class)::DOUBLE AS fraud_rate,
              MIN(Time) AS tmin,
              MAX(Time) AS tmax
            FROM {name}
        """).fetchone()

        if result is not None:
            rows, frauds, fraud_rate, tmin, tmax = result
            print(
            f"{name:18s} rows={rows:,} frauds={frauds:,} "
            f"fraud_rate={fraud_rate:.6f} time=[{tmin:.1f}, {tmax:.1f}]"
            )
        
    con.close()
    print("Split tables in created in DuckDB")

if __name__ == "__main__":
    main()




    
    

    