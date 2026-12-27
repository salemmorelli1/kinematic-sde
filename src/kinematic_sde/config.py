"""Units are seconds and millimetres."""

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent


class Profile(StrEnum):
    OUTAGE = "outage"
    DELAY = "delay"
    LOAD = "load"
    NORMAL = "normal"


class Bench(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    omega: float = Field(gt=0)
    damping: float = Field(gt=0)
    relaxation: float = Field(gt=0)
    diffusion: float = Field(gt=0)
    probe_sd: float = Field(gt=0)
    accelerometer_sd: float = Field(gt=0)
    contamination: float = Field(ge=0, lt=1)
    particles: int = Field(ge=64, le=4096, strict=True)
    resample_fraction: float = Field(gt=0, le=1)
    history_seconds: float = Field(ge=0)
    feedback_delay: float = Field(gt=0)
    aci_rate: float = Field(gt=0, le=0.05)
    regime_duration: float = Field(gt=0)


DEFAULT = Bench.model_validate(
    yaml.safe_load((ROOT / "configs/bench.yaml").read_text(encoding="utf-8"))
)
STEPS = 160
GAP = (100, 190)
LOAD_AT = 150
CAL_SEEDS = range(2000, 2039)
TEST_SEEDS = range(5000, 5050)
DEMO_SEED = 27
