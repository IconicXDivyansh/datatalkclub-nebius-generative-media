"""Homework 1: ten images in one Sana Endpoint run, then the lesson 05 cost split.

Create a preemptible Sana Endpoint, put its URL and token in code/.env, then:

    uv run python homework1.py --startup-s SECONDS

--startup-s is the console time from Create until the Endpoint is RUNNING.
This script times the wait until /v1/models answers (model load) and each of
the ten generations. Stop the Endpoint in the console when the script finishes.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

from common import (  # noqa: E402
    asset_record,
    calculate_cost,
    metrics,
    output_dir,
    setup_endpoint,
    wait_ready,
    write_json,
)
from image import ImageGenerator, image_comparison  # noqa: E402
from models import SANA  # noqa: E402

# Preemptible L40S (gpu-l40s-a, 1gpu-8vcpu-32gb), from the Endpoint form on this run, 2026-12-08.
DEFAULT_PRICE_PER_HOUR = 0.81

# One collection look. Only the car changes. No brand names: Sana invents logos, and lesson 02
# asks prompts to stay free of brands and known characters.
SETUP = (
    "A single 1:64 scale die-cast toy car, glossy enamel paint, chrome five-spoke wheels, "
    "clear windows, studio product photograph, front three-quarter view, "
    "centered on a seamless light-grey sweep, softbox lighting, subtle contact shadow, "
    "no logo, no text, no people, no packaging, no other objects"
)

CARS = [
    "candy-apple red classic muscle coupe with a wide black stripe down the hood",
    "electric-blue low sports car with a tall rear wing and black side skirts",
    "pearl-white pickup truck with a chrome roll bar over the bed",
    "matte olive off-road buggy with oversized knobby tires and round headlights",
    "metallic gold open-top roadster with a long hood and wire-style wheels",
    "deep purple two-door panel van with a split windshield and chrome bumpers",
    "lime-green wedge-shaped concept car with a closed canopy",
    "midnight-black four-door sedan with tinted glass and silver wheels",
    "bright orange dune buggy with an open cockpit and a rear engine",
    "teal station wagon with a long roof and wood-tone side panels",
]


def prompts() -> list[str]:
    return [f"{SETUP}. The car is a {car}." for car in CARS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--startup-s",
        type=float,
        required=True,
        help="Seconds from Create until the Endpoint status is RUNNING",
    )
    parser.add_argument("--price-per-hour", type=float, default=DEFAULT_PRICE_PER_HOUR)
    parser.add_argument("--gpu", default="L40S")
    args = parser.parse_args()
    if args.startup_s < 0:
        raise SystemExit("--startup-s must be >= 0")

    base, token = setup_endpoint()
    ready_start = time.perf_counter()
    served = wait_ready(base, token, deadline_s=1200)
    ready_s = time.perf_counter() - ready_start
    model_ids = [item.get("id") for item in served.get("data", [])]
    print(f"Served models: {model_ids}")
    print(f"Model load / readiness wait: {ready_s:.1f} s")
    if ready_s < 5:
        print(
            "Readiness returned almost immediately. The weights were already loaded, "
            "so this number is not a cold model load. For the homework split, start "
            "this script while the Endpoint is RUNNING and still returning 502."
        )

    folder = output_dir(CODE / "runs" / "homework1" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    generator = ImageGenerator(base, token)
    lines = prompts()
    paths: list[Path] = []
    latencies: list[float] = []
    for index, prompt in enumerate(lines):
        path = generator.generate_image(
            prompt,
            out=folder / f"asset-{index:02d}.png",
            seed=SANA.seed + index,
            size=SANA.size,
        )
        latency = round(generator.last_s, 4)
        paths.append(path)
        latencies.append(latency)
        print(f"asset-{index:02d}: {latency:.2f} s -> {path.name}")

    sheet = folder / "comparison.jpg"
    sheet.write_bytes(image_comparison(paths, height=256))

    record = metrics(
        {
            "model": generator.model,
            "prompts": lines,
            "seed0": SANA.seed,
            "params": SANA.params,
            "price_per_hour_usd": args.price_per_hour,
            "gpu": args.gpu,
            "modality": "image",
            "run": "endpoint",
        },
        mode="endpoint",
    )
    record["startup_s"] = round(args.startup_s, 3)
    record["ready_wait_s"] = round(ready_s, 3)
    record["load_s"] = round(ready_s, 3)
    record["latency_s"] = latencies
    record["env"]["gpu"] = args.gpu
    record["assets"] = [asset_record(path) for path in paths]
    record["status"] = "completed"

    cost = calculate_cost(
        startup_s=args.startup_s,
        ready_s=ready_s,
        latency_s=latencies,
        price_per_hour=args.price_per_hour,
        counts=(1, 10, 100, 1000),
    )
    record["cost"] = cost
    write_json(folder / "metrics.json", record)

    median_s = statistics.median(latencies)
    per_1000 = cost["projected_compute_usd_per_asset"]["1000"]
    print()
    print(f"Run folder: {folder}")
    print(f"Comparison: {sheet}")
    print(f"Median generation time: {median_s:.3f} s")
    print(f"Fixed cost F: ${cost['fixed_run_usd']:.6f}")
    print(f"Marginal cost c: ${cost['marginal_compute_usd']:.6f}")
    for n, value in cost["projected_compute_usd_per_asset"].items():
        print(f"Projected cost at N={n}: ${value:.6f}")
    print()
    print("Homework answers")
    print("Q2 model: Efficient-Large-Model/Sana_1600M_1024px_diffusers")
    print("Q3 modality: Image")
    print("Q4 run: Endpoint")
    print(f"Q5 GPU: {args.gpu}")
    print(f"Q6 median generation time, seconds: {median_s:.3f}")
    print(f"Q7 projected cost per asset at N=1000, USD: {per_1000:.6f}")
    print()
    print("Stop the Endpoint in the Nebius console now. It bills while RUNNING, even when idle.")


if __name__ == "__main__":
    main()
