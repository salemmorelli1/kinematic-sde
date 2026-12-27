"""Compare all held-out metrics and standard errors with the published report."""

import json
import math
import sys
from pathlib import Path

from kinematic_sde.api import results


def check(actual: object, expected: object, where: str = "study") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected), where
        for name, value in expected.items():
            check(actual[name], value, where + "." + name)
    elif isinstance(expected, float):
        assert isinstance(actual, float) and math.isclose(actual, expected, abs_tol=0.000002), (
            where,
            actual,
            expected,
        )
    else:
        assert actual == expected, where


if __name__ == "__main__":
    check(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), results())
    print("Reproduced four profiles, outage subset, paired differences and standard errors.")
