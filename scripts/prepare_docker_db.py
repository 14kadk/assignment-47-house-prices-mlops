
import sqlite3
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DB_PATH = ROOT_DIR / "mlflow.docker.db"
OLD_PATH = (ROOT_DIR / "mlruns").as_uri()
NEW_PATH = "file:///app/mlruns"

TARGETS = {
    "experiments": ["artifact_location"],
    "logged_models": ["artifact_location"],
    "model_versions": ["storage_location"],
    "runs": ["artifact_uri"],
}


def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database tidak ditemukan: {DB_PATH}")

    connection = sqlite3.connect(DB_PATH)

    try:
        connection.execute("BEGIN")
        print("Updating Docker database references...")

        for table, columns in TARGETS.items():
            existing_columns = {
                row[1]
                for row in connection.execute(
                    f'PRAGMA table_info("{table}")'
                )
            }

            for column in columns:
                if column not in existing_columns:
                    continue

                cursor = connection.execute(
                    f"""
                    UPDATE "{table}"
                    SET "{column}" = REPLACE(
                        "{column}", ?, ?
                    )
                    WHERE instr(COALESCE("{column}", ''), ?) > 0
                    """,
                    (OLD_PATH, NEW_PATH, OLD_PATH),
                )

                print(f"{table}.{column}: {cursor.rowcount} updated")

        connection.commit()
        print("\nDatabase migration completed.")

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


if __name__ == "__main__":
    main()
