"""Show the real Kaggle GPU/TPU quota for this week (used, reserved by running sessions, allowed).

  python ml/tools/kaggle_quota.py

To free a queued or running job's session: `kaggle kernels delete chandan294/<slug>` (the API's cancel call needs a
session id that the public endpoints do not return).

Run with the Kaggle CLI's Python (G:/chandan/.tools/trainenv/Scripts/python.exe). Never prints the token.
"""
import sys

from kaggle.api.kaggle_api_extended import KaggleApi


def hours(td) -> float:
    return round(td.total_seconds() / 3600, 2) if td else 0.0


def main() -> int:
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        svc = k.kernels.kernels_api_client
        q = svc.get_accelerator_quota_statistics()
        for name in ("gpu_quota", "tpu_quota"):
            a = getattr(q, name)
            if a:
                print(f"{name}: used {hours(a.time_used)} h, reserved by running {hours(a.time_reserved)} h, "
                      f"allowed {hours(a.total_time_allowed)} h this week")
    return 0


if __name__ == "__main__":
    sys.exit(main())
