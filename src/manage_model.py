
import argparse

import mlflow
from mlflow import MlflowClient


TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME = "HousePricePredictor"
ALIAS = "champion"

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()


def get_model_version(version):
    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    for item in versions:
        if int(item.version) == int(version):
            return item

    raise ValueError(
        f"Model version {version} tidak ditemukan."
    )


def validate_model(version):
    model = get_model_version(version)
    run = client.get_run(model.run_id)

    quality_gate = run.data.tags.get("quality_gate")

    if quality_gate != "PASSED":
        raise ValueError(
            f"Version {version} tidak lolos quality gate."
        )

    return model


def promote_model(version):
    model = validate_model(version)

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=ALIAS,
        version=version,
    )

    print("MODEL PROMOTION")
    print(f"Model   : {MODEL_NAME}")
    print(f"Version : {model.version}")
    print(f"Run ID  : {model.run_id}")
    print(f"Alias   : {ALIAS}")
    print("Status  : Promotion successful")


def rollback_model(version):
    model = validate_model(version)

    current = None

    try:
        current = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias=ALIAS,
        )
    except Exception:
        pass

    if current and int(current.version) == int(version):
        print(
            f"Version {version} sudah menjadi champion. "
            "Tidak ada perubahan."
        )
        return

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=ALIAS,
        version=version,
    )

    print("MODEL ROLLBACK")
    print(f"Previous Version : {current.version if current else 'None'}")
    print(f"Restored Version : {model.version}")
    print(f"Run ID           : {model.run_id}")
    print(f"Alias            : {ALIAS}")
    print("Status           : Rollback successful")


def show_status():
    print("MODEL REGISTRY STATUS")
    print(f"Model: {MODEL_NAME}")

    versions = client.search_model_versions(
        f"name='{MODEL_NAME}'"
    )

    for version in sorted(
        versions,
        key=lambda item: int(item.version),
    ):
        run = client.get_run(version.run_id)
        gate = run.data.tags.get("quality_gate", "UNKNOWN")

        print(
            f"Version {version.version} | "
            f"Quality Gate: {gate}"
        )

    try:
        champion = client.get_model_version_by_alias(
            name=MODEL_NAME,
            alias=ALIAS,
        )

        print("\nCHAMPION")
        print(f"Version : {champion.version}")
        print(f"Run ID  : {champion.run_id}")

    except Exception:
        print("\nChampion alias belum ditetapkan.")


def main():
    parser = argparse.ArgumentParser(
        description="Manage HousePricePredictor model lifecycle."
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    subparsers.add_parser("status")

    promote_parser = subparsers.add_parser("promote")
    promote_parser.add_argument(
        "--version",
        type=int,
        required=True,
    )

    rollback_parser = subparsers.add_parser("rollback")
    rollback_parser.add_argument(
        "--to-version",
        type=int,
        required=True,
    )

    args = parser.parse_args()

    if args.command == "status":
        show_status()

    elif args.command == "promote":
        promote_model(args.version)

    elif args.command == "rollback":
        rollback_model(args.to_version)


if __name__ == "__main__":
    main()
