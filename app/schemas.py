"""Validation schema for incoming prediction requests."""
#Defines which user inputs to accept or reject.
from pydantic import BaseModel, ConfigDict, Field

from common.config import RANGES


class PredictionInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    AT: float = Field(ge=RANGES["AT"][0], le=RANGES["AT"][1])
    AP: float = Field(ge=RANGES["AP"][0], le=RANGES["AP"][1])
    AH: float = Field(ge=RANGES["AH"][0], le=RANGES["AH"][1])
    AFDP: float = Field(ge=RANGES["AFDP"][0], le=RANGES["AFDP"][1])
    GTEP: float = Field(ge=RANGES["GTEP"][0], le=RANGES["GTEP"][1])
    TIT: float = Field(ge=RANGES["TIT"][0], le=RANGES["TIT"][1])
    TAT: float = Field(ge=RANGES["TAT"][0], le=RANGES["TAT"][1])
    TEY: float = Field(ge=RANGES["TEY"][0], le=RANGES["TEY"][1])
    CDP: float = Field(ge=RANGES["CDP"][0], le=RANGES["CDP"][1])
