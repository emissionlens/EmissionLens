
"""
Shared Render deployment helper.

Automates the deployment of our application on Render
instead of manually deploying it through the dashboard.

Main tasks:
- Identifies the Docker image currently running on Render.
- Triggers the deployment of a specific Docker image.
- Monitors the deployment until it succeeds or fails.
- Confirms that Render is running the correct image.
- Runs a smoke test to verify the prediction and model version.

Used by:
- CD: Deploy new application code.
- CT: Deploy a newly promoted model.
- Rollback: Restore a previously approved model.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

REPOSITORY = "docker.io/zahraatar/emissionlens"
API_BASE = "https://api.render.com/v1"

FAILED_STATES = {
    "build_failed",
    "update_failed",
    "pre_deploy_failed",
    "canceled",
    "deactivated",
}


def request_json(url, headers=None):
    """Send requests only to Render's trusted HTTPS API."""
    parsed = urlsplit(url)

    if parsed.scheme != "https" or parsed.netloc != "api.render.com":
        raise RuntimeError("Untrusted Render API URL")

    request = Request(url, headers=headers or {})

    try:
        # The HTTPS scheme and trusted host are validated above.
        with urlopen(request, timeout=30) as response:  # nosec B310
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(
            f"Render HTTP error: {error.code}"
        ) from None
    except (URLError, TimeoutError, ValueError):
        raise RuntimeError("Render request failed") from None


def render_api(path):
    """Read deployment information using the Render API key."""
    return request_json(
        f"{API_BASE}{path}",
        headers={
            "Authorization": f"Bearer {os.environ['RENDER_API_KEY']}",
            "Accept": "application/json",
        },
    )


def image_digest(deployment):
    """Extract and validate the deployment's immutable image identity."""
    image = deployment["image"]
    digest = image["sha"]

    if not digest.startswith("sha256:"):
        digest = f"sha256:{digest}"

    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise RuntimeError("Invalid Render image digest")

    ref = image["ref"].removeprefix("docker.io/")
    repository = REPOSITORY.removeprefix("docker.io/")

    if not (
        ref.startswith(f"{repository}:")
        or ref.startswith(f"{repository}@")
    ):
        raise RuntimeError("Unexpected Docker repository")

    return f"{REPOSITORY}@{digest}"


def get_live_image():
    """Return the exact currently deployed image for CT and rollback."""
    service = os.environ["RENDER_SERVICE_ID"]

    deployments = render_api(
        f"/services/{service}/deploys?limit=20"
    )

    live = [
        item["deploy"]
        for item in deployments
        if item["deploy"]["status"] == "live"
    ]

    if len(live) != 1:
        raise RuntimeError("Could not identify one live deployment")

    return image_digest(live[0])


def deploy_and_verify(image, expected_version, timeout=900):
    """Deploy an immutable image and verify the expected model."""
    if not re.fullmatch(
        re.escape(REPOSITORY) + r"@sha256:[0-9a-f]{64}",
        image,
    ):
        raise RuntimeError("An exact image digest is required")

    service = os.environ["RENDER_SERVICE_ID"]
    hook = os.environ["RENDER_DEPLOY_HOOK"]
    app_url = os.environ["APP_URL"]

    parsed = urlsplit(hook)

    if (
        parsed.scheme != "https"
        or parsed.netloc != "api.render.com"
        or parsed.path != f"/deploy/{service}"
    ):
        raise RuntimeError("Deploy hook does not match the service")

    # Trigger the specific image, not the service's default image.
    separator = "&" if parsed.query else "?"
    result = request_json(
        hook + separator + urlencode({"imgURL": image})
    )

    deploy_id = result.get("deploy", {}).get("id")

    if not deploy_id:
        raise RuntimeError("Render returned no deployment ID")

    print(f"Deployment triggered: {deploy_id}", flush=True)

    # Poll only the deployment we just triggered.
    path = f"/services/{service}/deploys/{deploy_id}"
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        deployment = render_api(path)
        status = deployment["status"]

        print(f"{deploy_id}: {status}", flush=True)

        if status in FAILED_STATES:
            raise RuntimeError(f"Render deployment failed: {status}")

        if status == "live":
            if image_digest(deployment) != image:
                raise RuntimeError("Deployed image digest mismatch")
            break

        time.sleep(10)
    else:
        raise RuntimeError("Render deployment timed out")

    # Reuse the existing HTTP readiness and prediction verification.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.verify_deploy",
            "--url",
            app_url,
            "--expect-version",
            str(expected_version),
            "--timeout",
            "180",
        ],
        check=True,
    )

    # Ensure the same deployment remains live after verification.
    deployment = render_api(path)

    if (
        deployment["status"] != "live"
        or image_digest(deployment) != image
    ):
        raise RuntimeError("Deployment changed during verification")

    return {
        "deployment_id": deploy_id,
        "service_id": service,
        "image": image,
        "model_version": str(expected_version),
        "app_url": app_url,
        "status": "verified",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Deploy and verify EmissionLens on Render"
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--current-image", action="store_true")
    mode.add_argument("--image")

    parser.add_argument("--expect-version")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.current_image:
        print(get_live_image())
        return 0

    if not args.expect_version:
        parser.error("--expect-version is required for deployment")

    result = deploy_and_verify(
        args.image,
        args.expect_version,
    )

    report = json.dumps(result, indent=2)
    print(report)

    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
