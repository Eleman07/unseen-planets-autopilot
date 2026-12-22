"""Phase 6: add IMU bias and wind, one at a time, and repeat the Monte Carlo.

Usage: python phase6_extensions.py [dev|final] [number of planets]
"""
import sys

from monte_carlo import (DEVELOPMENT_SEEDS, FINAL_SEEDS, RESULTS, Campaign,
                         print_summary, run_campaign, save)

ORACLE = ("oracle", {})
BASIC = ("adaptive", {})
CAMPAIGNS = {
    "phase6_bias": Campaign(
        "IMU bias", {"basic filter": BASIC,
                     "extended filter": ("adaptive", {"estimate_bias": True}),
                     "oracle": ORACLE}, bias_sigma=0.05),
    "phase6_wind": Campaign(
        "Wind", {"basic filter": BASIC,
                 "extended filter": ("adaptive", {"estimate_wind": True}),
                 "oracle": ORACLE}, max_wind=25.0),
    "phase6_both": Campaign(
        "Bias and wind", {"basic filter": BASIC,
                          "extended filter": ("adaptive", {"estimate_bias": True,
                                                           "estimate_wind": True}),
                          "oracle": ORACLE}, bias_sigma=0.05, max_wind=25.0),
}

if __name__ == "__main__":
    final = len(sys.argv) > 1 and sys.argv[1] == "final"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else (1000 if final else 100)
    offsets = {"phase6_bias": 200_000, "phase6_wind": 300_000, "phase6_both": 400_000}
    for key, campaign in CAMPAIGNS.items():
        if final and (RESULTS / f"{key}.json").exists():
            sys.exit(f"{key}.json exists: the final planets are used only once.")
        first = (FINAL_SEEDS if final else DEVELOPMENT_SEEDS) + offsets[key]
        rows = run_campaign(campaign, first, n)
        print_summary(campaign, rows)
        save(key if final else key + "_dev", rows)
