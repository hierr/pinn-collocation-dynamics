"""Check, run, or summarize the six-seed screen and ten-seed alpha finalists."""

import hashlib
import json
import math
import statistics

import yaml

from scripts.run_experiments import run_burgers_campaign as campaign
from src.train import ROOT

# Select execution here; complete scientific settings remain in the YAMLs.
ACTION = "check"
NU_TAG = "0p0031830989"
STAGE = "screen"  # "finalists" requires the complete six-seed screen.
ALPHA_GRIDS = {
    "0p0031830989": (0.1, 0.5, 1, 3, 10, 100),
    "0p01": (0.1, 1, 10, 20, 50, 100),
    "0p001": (0.1, 1, 5, 10, 20, 100),
}
BASE_SIGMAS = {"0p0031830989": 1e-4, "0p01": 1e-3, "0p001": 1e-6}
METHOD = "pacmann_sharpness_diffusion"
ORIGINAL_ALPHAS = (0.1, 1, 10, 100)
ORIGINAL_SEEDS = list(range(3000, 3003))
SCREEN_SEEDS = list(range(3000, 3006))
FINALIST_SEEDS = list(range(3000, 3010))


def load_configurations(nu_tag):
    """Return this viscosity's six finite-alpha configurations in ascending order."""
    directory = ROOT / "config/burgers" / f"nu_{nu_tag}"
    configs = []
    for alpha in ALPHA_GRIDS[nu_tag]:
        alpha_tag = f"{alpha:g}".replace(".", "p")
        path = directory / f"burgers_nu_{nu_tag}_alpha_{alpha_tag}.yaml"
        configs.append(yaml.safe_load(path.read_text()))
    return configs


def check_tuning_configs(configs):
    """Reject an altered grid, unmatched scientific controls, or invalid seed roster."""
    baseline = configs[0]
    nu_tag = f"{baseline['problem']['viscosity']:.8g}".replace(".", "p")
    alphas = [config["methods"].get(METHOD, {}).get("alpha") for config in configs]
    if alphas != list(ALPHA_GRIDS[nu_tag]):
        raise ValueError("Configurations must retain the approved finite-alpha grid")
    campaigns = set()
    for config in configs:
        if config["campaign"] in campaigns:
            raise ValueError("Candidate campaigns must have distinct names")
        campaigns.add(config["campaign"])
        for field in ("problem", "network", "training", "evaluation"):
            if config[field] != baseline[field]:
                raise ValueError(f"Unmatched tuning control: {field}")
        if config["seeds"] not in (SCREEN_SEEDS, FINALIST_SEEDS):
            raise ValueError(
                "Candidates require the six- or ten-seed development roster"
            )
        if list(config["methods"]) != [METHOD]:
            raise ValueError(
                "Only finite adaptive-diffusion candidates belong in selection"
            )
        sampling = dict(config["methods"][METHOD])
        sampling.pop("alpha")
        if sampling.pop("sigma") != BASE_SIGMAS[nu_tag]:
            raise ValueError("Alpha tuning must retain the frozen base sigma")
        if not math.isclose(sampling.pop("g_base"), math.pi, rel_tol=1e-12, abs_tol=0):
            raise ValueError("Burgers g_base must equal the initial maximum pi")
        drift = {
            key: value
            for key, value in baseline["methods"][METHOD].items()
            if key not in ("alpha", "sigma", "g_base")
        }
        if sampling != drift:
            raise ValueError("Coordinate-Adam settings must match across candidates")


def read_results(configs, seeds):
    """Read the requested seed block, verifying saved science and provenance."""
    reference = ROOT / configs[0]["problem"]["reference_path"]
    fingerprint = hashlib.sha256(reference.read_bytes()).hexdigest()
    rows: list[dict] = []
    provenance = None
    for config in configs:
        if any(seed not in config["seeds"] for seed in seeds):
            raise ValueError("Requested seeds must belong to the configured roster")
        alpha = config["methods"][METHOD]["alpha"]
        row: dict = {
            "alpha": alpha,
            "errors": {},
            "residuals": {},
            "failed": [],
            "pending": [],
        }
        nu_tag = f"{config['problem']['viscosity']:.8g}".replace(".", "p")
        for seed in seeds:
            run = (
                ROOT
                / "output/burgers"
                / f"nu_{nu_tag}"
                / config["campaign"]
                / METHOD
                / f"seed_{seed}"
            )
            status_path = run / "status.json"
            status = (
                json.loads(status_path.read_text())["status"]
                if status_path.exists()
                else "pending"
            )
            if status == "failed":
                row["failed"].append(seed)
                continue
            required = (
                "config.yaml",
                "metadata.json",
                "metrics.json",
                "diagnostics.json",
                "diagnostics.png",
            )
            if status != "complete" or not all(
                (run / name).is_file() for name in required
            ):
                row["pending"].append(seed)
                continue

            # Only the documented seed-roster extensions and historical directory labels vary.
            saved = yaml.safe_load((run / "config.yaml").read_text())
            saved_seeds = saved["seeds"]
            if (
                saved_seeds not in (ORIGINAL_SEEDS, SCREEN_SEEDS, FINALIST_SEEDS)
                or seed not in saved_seeds
                or any(value not in config["seeds"] for value in saved_seeds)
            ):
                raise ValueError(f"Archived seed roster differs: {run}")
            saved["campaign"], saved["seeds"] = config["campaign"], config["seeds"]
            if saved != dict(config, selected_method=METHOD, selected_seed=seed):
                raise ValueError(f"Archived configuration differs: {run}")
            metadata = json.loads((run / "metadata.json").read_text())
            if metadata["dataset_sha256"] != fingerprint:
                raise ValueError(f"Reference fingerprint differs: {run}")
            identity = {
                key: metadata[key] for key in ("versions", "dataset_sha256", "device")
            }
            if provenance is None:
                provenance = identity
            elif identity != provenance:
                raise ValueError(f"Environment, dataset, or device differs: {run}")
            metrics = json.loads((run / "metrics.json").read_text())
            error, residual = (
                metrics["final_relative_l2"],
                metrics["final_residual_rms"],
            )
            if not all(
                math.isfinite(value) and value >= 0 for value in (error, residual)
            ):
                raise ValueError(f"Non-finite or negative final metric: {run}")
            row["errors"][seed], row["residuals"][seed] = error, residual
        rows.append(row)
    return rows


def summarize_tuning(rows, seeds):
    """Print every outcome and return complete candidates ranked by mean solution error."""
    print("Alpha | Seed: solution L2 (%), residual RMS | Failed | Pending")
    for row in rows:
        values = "; ".join(
            f"{seed}: {100 * row['errors'][seed]:.6g}, {row['residuals'][seed]:.6g}"
            if seed in row["errors"]
            else f"{seed}: unavailable"
            for seed in seeds
        )
        print(f"{row['alpha']:g} | {values} | {row['failed']} | {row['pending']}")
    if any(len(row["errors"]) != len(seeds) for row in rows):
        print("No selection: all planned candidate outcomes must be available.")
        return None

    # Keep every seed, including large errors; residuals never determine the ranking.
    print("Alpha | Mean L2 (%) ± SD | Median L2 (%) | Mean residual ± SD")
    for row in rows:
        errors, residuals = (
            list(row["errors"].values()),
            list(row["residuals"].values()),
        )
        print(
            f"{row['alpha']:g} | {100 * statistics.mean(errors):.6g} ± {100 * statistics.stdev(errors):.6g} | "
            f"{100 * statistics.median(errors):.6g} | {statistics.mean(residuals):.6g} ± {statistics.stdev(residuals):.6g}"
        )
    return sorted(
        rows, key=lambda row: (statistics.mean(row["errors"].values()), -row["alpha"])
    )


def main():
    """Check readiness, execute explicit seed extensions, or summarize one stage."""
    if ACTION not in ("check", "run", "summarize") or STAGE not in (
        "screen",
        "finalists",
    ):
        raise ValueError("Select check/run/summarize and screen/finalists")
    configs = load_configurations(NU_TAG)
    check_tuning_configs(configs)
    screen_rows = read_results(configs, SCREEN_SEEDS)
    if STAGE == "finalists":
        ranked = summarize_tuning(screen_rows, SCREEN_SEEDS)
        if ranked is None:
            raise ValueError("Complete the six-seed screen before preparing finalists")
        finalists = [row["alpha"] for row in ranked[:2]]
        configs = [
            config
            for config in configs
            if config["methods"][METHOD]["alpha"] in finalists
        ]
        if any(config["seeds"] != FINALIST_SEEDS for config in configs):
            raise ValueError("Extend the two finalist YAML seed rosters to 3000–3009")
        seeds = FINALIST_SEEDS
        launches = [(config, FINALIST_SEEDS[len(SCREEN_SEEDS) :]) for config in configs]
        rows = read_results(configs, seeds)
    else:
        seeds, rows = SCREEN_SEEDS, screen_rows
        launches = [
            (
                config,
                SCREEN_SEEDS[len(ORIGINAL_SEEDS) :]
                if config["methods"][METHOD]["alpha"] in ORIGINAL_ALPHAS
                else SCREEN_SEEDS,
            )
            for config in configs
        ]

    if ACTION in ("check", "run"):
        if STAGE == "screen":
            if any(config["seeds"] != SCREEN_SEEDS for config in configs):
                raise ValueError("Screening YAMLs must retain seeds 3000–3005")
            originals = [
                config
                for config in configs
                if config["methods"][METHOD]["alpha"] in ORIGINAL_ALPHAS
            ]
            if any(
                len(row["errors"]) != len(ORIGINAL_SEEDS)
                for row in read_results(originals, ORIGINAL_SEEDS)
            ):
                raise ValueError(
                    "Original three-seed candidate outcomes must be complete"
                )
        # Reject all occupied destinations before launching the first alpha batch.
        for config, execution_seeds in launches:
            campaign.check_campaign(dict(config, seeds=execution_seeds), METHOD)
            print(
                f"Alpha {config['methods'][METHOD]['alpha']:g}: launch seeds {execution_seeds}"
            )
        print(
            f"Ready: nu_{NU_TAG}, {STAGE}, {sum(len(block) for _, block in launches)} new runs"
        )
    if ACTION == "run":
        for config, execution_seeds in launches:
            campaign.run_campaign(config, METHOD, seeds=execution_seeds)
        rows = read_results(configs, seeds)
    if ACTION != "check":
        ranked = summarize_tuning(rows, seeds)
        if ranked is not None:
            selected = ranked[:2] if STAGE == "screen" else ranked[:1]
            label = "Screen finalists" if STAGE == "screen" else "Selected alpha"
            values = ", ".join(f"{row['alpha']:g}" for row in selected)
            print(f"{label}: [{values}]; no automatic expansion")


if __name__ == "__main__":
    main()
