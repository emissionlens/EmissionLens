"""Connect model release operations to the shared Render helper."""

import os
import subprocess
import sys

from scripts.deploy_render import (
    deploy_and_verify,
    get_live_image,
)


REQUIRED_ENVIRONMENT = (
    "RENDER_API_KEY",
    "RENDER_DEPLOY_HOOK",
    "RENDER_SERVICE_ID",
    "APP_URL",
)


class RenderRelease:
    """Reuse one immutable application image for model releases."""

    def __init__(self):
        missing = [
            name
            for name in REQUIRED_ENVIRONMENT
            if not os.environ.get(name, "").strip()
        ]

        if missing:
            raise RuntimeError(
                "Missing deployment configuration: "
                + ", ".join(missing)
            )

        self.app_url = os.environ["APP_URL"]

        # Capture the existing image before changing the champion.
        self.image = get_live_image()

    def redeploy(self, version):
        """Redeploy the original image with the expected model."""

        return deploy_and_verify(
            self.image,
            str(version),
        )

    def verify_live(self, version):
        """Verify the actual live image and model prediction."""

        if get_live_image() != self.image:
            raise RuntimeError(
                "Unexpected live image before verification"
            )

        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.verify_deploy",
                "--url",
                self.app_url,
                "--expect-version",
                str(version),
                "--timeout",
                "180",
            ],
            check=True,
            timeout=240,
        )

        if get_live_image() != self.image:
            raise RuntimeError(
                "Live image changed during verification"
            )

        return True