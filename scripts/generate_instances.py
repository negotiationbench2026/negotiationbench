"""
Generate all NegotiationBench instances.

Usage:
    python scripts/generate_instances.py
    python scripts/generate_instances.py --dl-size 9 --output data/instances_dl9
    python scripts/generate_instances.py --dl-size 3 6 9 12 --output data/instances
    python scripts/generate_instances.py --domains river_valley startup_acquisition
    python scripts/generate_instances.py --cs-levels medium --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from negotiationbench.core.instance_generator import InstanceGenerator
from negotiationbench.domains import DOMAINS


# ------------------------------------------------------------------
# Defaults
# ------------------------------------------------------------------

DEFAULT_SEEDS     = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
DEFAULT_CS_LEVELS = ["low", "medium", "high"]
DEFAULT_DL_SIZES  = [9]          # main benchmark DL size
ALL_DL_SIZES      = [3, 6, 9, 12]


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NegotiationBench instances")
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output directory. If --dl-size has multiple values, "
             "subdirectories dl3/ dl6/ etc. are created automatically. "
             "Default: data/instances_dl{N} for single DL, data/instances for multiple.",
    )
    parser.add_argument(
        "--dl-size", nargs="+", type=int, default=DEFAULT_DL_SIZES,
        dest="dl_sizes",
        help=f"Number of latent issues (DL). One or more of {ALL_DL_SIZES}. "
             f"Default: {DEFAULT_DL_SIZES}",
    )
    parser.add_argument(
        "--domains", nargs="+", default=list(DOMAINS.keys()),
        help="Domains to generate (default: all 6)",
    )
    parser.add_argument(
        "--cs-levels", nargs="+", default=DEFAULT_CS_LEVELS,
        dest="cs_levels",
        help="CS levels to generate (default: low medium high)",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
        help="Random seeds (default: 0–9)",
    )
    parser.add_argument(
        "--verbose", action="store_true", default=True,
        help="Print progress",
    )
    args = parser.parse_args()

    # Validate DL sizes
    for dl in args.dl_sizes:
        if dl not in ALL_DL_SIZES:
            print(f"[ERROR] --dl-size {dl} is not valid. Choose from {ALL_DL_SIZES}.")
            sys.exit(1)

    # Determine output directory structure
    multi_dl = len(args.dl_sizes) > 1

    for dl_size in args.dl_sizes:
        if args.output is not None:
            out_base = args.output / f"dl{dl_size}" if multi_dl else args.output
        else:
            out_base = Path(f"data/instances_dl{dl_size}")

        out_base.mkdir(parents=True, exist_ok=True)

        total = len(args.domains) * len(args.cs_levels) * len(args.seeds)
        done = 0
        failures = []

        print(f"\n{'='*60}")
        print(f"DL={dl_size}: Generating {total} instances → {out_base}")
        print(f"  Domains   : {args.domains}")
        print(f"  CS levels : {args.cs_levels}")
        print(f"  Seeds     : {args.seeds}")
        print()

        for domain_name in args.domains:
            if domain_name not in DOMAINS:
                print(f"[WARN] Unknown domain '{domain_name}', skipping.")
                continue

            mod = DOMAINS[domain_name]
            domain_dir = out_base / domain_name
            domain_dir.mkdir(exist_ok=True)

            # Use only the first dl_size latent issues
            all_latent = mod.create_latent_issues()
            if dl_size > len(all_latent):
                print(
                    f"[WARN] Domain '{domain_name}' has only {len(all_latent)} latent issues, "
                    f"requested DL={dl_size}. Using all {len(all_latent)}."
                )
                latent_issues = all_latent
            else:
                latent_issues = all_latent[:dl_size]

            gen = InstanceGenerator(
                domain_name=domain_name,
                realized_issues=mod.create_realized_issues(),
                latent_issues=latent_issues,
                num_agents=2,
                sw_star_realized=mod.sw_star_realized_estimate(),
            )

            for cs_level in args.cs_levels:
                for seed in args.seeds:
                    done += 1
                    try:
                        inst = gen.generate(cs_level=cs_level, seed=seed)
                        out_path = domain_dir / f"{cs_level}_seed{seed}.json"
                        inst.save(out_path)

                        if args.verbose:
                            print(
                                f"  [{done:3d}/{total}] {domain_name}/{cs_level}/seed{seed}"
                                f"  CS*={inst.cs_star:.1f}  ratio={inst.cs_ratio:.3f}"
                                f"  → {out_path.name}"
                            )
                    except Exception as e:
                        failures.append((domain_name, cs_level, seed, str(e)))
                        print(f"  [{done:3d}/{total}] FAIL {domain_name}/{cs_level}/seed{seed}: {e}")

        print()
        print(f"DL={dl_size}: {done - len(failures)}/{total} instances saved to {out_base}")

        if failures:
            print(f"\nFailures ({len(failures)}):")
            for domain, cs, seed, err in failures:
                print(f"  {domain}/{cs}/seed{seed}: {err}")

        # Write manifest
        manifest_path = out_base / "manifest.json"
        manifest = {
            "dl_size": dl_size,
            "total": done - len(failures),
            "domains": args.domains,
            "cs_levels": args.cs_levels,
            "seeds": args.seeds,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"Manifest saved to {manifest_path}")

    if len(args.dl_sizes) > 1:
        print(f"\n{'='*60}")
        print(f"All DL sizes done: {args.dl_sizes}")


if __name__ == "__main__":
    main()
