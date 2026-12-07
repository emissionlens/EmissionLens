"""HTTP smoke test for a running service with a known model version."""
import argparse
import json
import math
import time
import urllib.request

from common.config import SMOKE_INPUT


def call(url: str, method: str = "GET", body: dict | None = None, timeout: float = 10):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.load(response)
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")
        return response.status, payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--expect-version", required=True)
    parser.add_argument("--timeout", type=int, default=90, help="Readiness timeout in seconds")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    expected = args.expect_version

    deadline = time.monotonic() + args.timeout
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            status, ready = call(f"{base}/ready", timeout=min(remaining, 5))
            if status == 200 and ready.get("status") == "ready":
                break
        except (OSError, ValueError) as error:
            print(f"Waiting for readiness: {error}")
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    else:
        print("FAIL: service never became ready")
        return 1

    if ready.get("model_version") != expected:
        print(f"FAIL: /ready reported {ready.get('model_version')!r}, expected {expected!r}")
        return 1

    try:
        status, info = call(f"{base}/model-info")
        if status != 200 or info.get("model_version") != expected:
            print(f"FAIL: /model-info status={status}, loaded={info.get('model_version')!r}, expected {expected!r}")
            return 1

        status, prediction = call(f"{base}/predict", "POST", SMOKE_INPUT)
        estimate = prediction.get("co_mg_m3")
        prediction_id = prediction.get("prediction_id")
        if (
            status != 200
            or prediction.get("model_version") != expected
            or prediction.get("unit") != "mg/m³"
            or not isinstance(prediction_id, str)
            or not prediction_id
            or not isinstance(estimate, (int, float))
            or isinstance(estimate, bool)
            or not math.isfinite(estimate)
            or estimate < 0
        ):
            print(f"FAIL: invalid prediction response, status={status}, body={prediction}")
            return 1
    except (OSError, ValueError) as error:
        print(f"FAIL: HTTP smoke check failed: {error}")
        return 1

    print(f"OK: version {expected} reported a CO estimate of {estimate} mg/m3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
