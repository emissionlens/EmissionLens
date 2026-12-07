"""Replay controlled prediction traffic against the local monitoring API."""

import argparse
import json
import time
import uuid
from collections import Counter

import httpx
import pandas as pd

from common.config import FEATURES

# Restrict demonstration traffic to the isolated local application.
API_URL = "http://127.0.0.1:8002/predict"


def main():
    parser = argparse.ArgumentParser(
        description="Replay EmissionLens monitoring traffic"
    )

    parser.add_argument("--file", required=True)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--rate", type=float, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--shift-at", action="store_true")
    parser.add_argument("--broken", action="store_true")
    parser.add_argument("--expect-version", default="1")

    args = parser.parse_args()

    if not 1 <= args.limit <= 10000:
        parser.error("Limit must be between 1 and 10000")

    if not 0 < args.rate <= 50:
        parser.error("Rate must be greater than 0 and at most 50")

    if args.shift_at and args.broken:
        parser.error("Select only one controlled traffic mode")

    frame = pd.read_csv(
        args.file,
        usecols=list(FEATURES),
    )[list(FEATURES)]

    if args.limit > len(frame):
        parser.error("Requested observations exceed dataset size")

    if args.shuffle:
        frame = frame.sample(
            n=args.limit,
            random_state=args.seed,
        )
    else:
        frame = frame.head(args.limit)

    frame = frame.copy()

    # Introduce a controlled temperature distribution shift.
    if args.shift_at:
        frame["AT"] = 45.0

    # Demonstrate validation failures without changing the API.
    if args.broken:
        frame = frame.drop(columns=["AT"])

    statuses = Counter()
    expected_status = 422 if args.broken else 200

    with httpx.Client(
        timeout=10,
        trust_env=False,
        follow_redirects=False,
    ) as client:

        for index, row in enumerate(
            frame.to_dict(orient="records"), start=1
        ):
            started = time.monotonic()

            try:
                response = client.post(
                    API_URL,
                    json=row,
                    headers={
                        "X-Request-ID": uuid.uuid4().hex,
                    },
                )

            except httpx.HTTPError:
                print("FAIL: Local monitoring API unreachable")
                return 1

            statuses[response.status_code] += 1

            if response.status_code == 200:
                result = response.json()

                if result.get("model_version") != args.expect_version:
                    print("FAIL: Unexpected loaded model version")
                    return 1

            if index % 100 == 0:
                print(f"Sent {index}/{len(frame)} requests")

            elapsed = time.monotonic() - started

            time.sleep(max(0, 1 / args.rate - elapsed))

    print("Responses by status:", json.dumps(dict(statuses)))

    if statuses[expected_status] != len(frame):
        print("FAIL: Unexpected response statuses")
        return 1

    print("PASS: Controlled traffic replay completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
