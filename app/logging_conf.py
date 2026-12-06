"""Send service logs to stdout for collection by the runtime."""
#Sets up how the application records activities and errors.
import logging
import sys


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        format="%(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
    )
