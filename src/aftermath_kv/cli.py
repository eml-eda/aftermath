"""Command-line interface for AfterMath and matched-budget baselines."""

from __future__ import annotations

import argparse

from aftermath_kv import methods as _methods  # noqa: F401
from aftermath_kv.branding import legacy_method_id
from aftermath_kv.config import SUPPORTED_STAGES, ExperimentConfig
from aftermath_kv.pipeline import run_pipeline, run_plots
from aftermath_kv.registry import get_method, list_methods


def _add_config_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="Path to an experiment TOML file")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aftermath-kv")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("methods", help="List registered methods")

    run_parser = subparsers.add_parser("run", help="Run the configured experiment pipeline")
    _add_config_argument(run_parser)
    run_parser.add_argument("--dry-run", action="store_true")

    for stage in SUPPORTED_STAGES[:-1]:
        stage_parser = subparsers.add_parser(stage, help=f"Run only the {stage} stage")
        _add_config_argument(stage_parser)
        stage_parser.add_argument("--method", help="Run the stage for one configured method")
        stage_parser.add_argument("--dry-run", action="store_true")

    plot_parser = subparsers.add_parser("plot", help="Plot results from an experiment")
    _add_config_argument(plot_parser)
    plot_parser.add_argument("--dry-run", action="store_true")

    campaign_parser = subparsers.add_parser(
        "campaign", help="Run or inspect an autonomous experiment campaign"
    )
    campaign_parser.add_argument(
        "action",
        choices=(
            "run",
            "compare",
            "hybrid",
            "overview",
            "sota",
            "ruler",
            "longbench",
            "refinement-length",
            "phi-diagnostic",
            "matched",
            "status",
            "report",
        ),
    )
    _add_config_argument(campaign_parser)
    campaign_parser.add_argument("--dry-run", action="store_true")
    campaign_parser.add_argument(
        "--resume-after-code-change",
        action="store_true",
        help="Resume existing state after an intentional code update",
    )
    campaign_parser.add_argument(
        "--matched-partition",
        type=legacy_method_id,
        choices=(
            "all",
            "baseline_eigen",
            "stief_pair",
            "palu_pair",
            "palu_pair_no_baseline",
            "sota_pair",
            "baseline_palu",
            "recalkv",
            "matryoshka_kv",
            "palu_plus_plus",
        ),
        help="Independent GPU partition for the ReCalKV-budget matched campaign",
    )
    campaign_parser.add_argument(
        "--sota-method",
        choices=("matryoshka_kv", "recalkv"),
        help="For a SOTA campaign, run only this method and omit the baseline",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "methods":
        for method in list_methods():
            capabilities = ", ".join(method.capabilities)
            print(f"{method.method_id:10} {method.display_name:18} [{capabilities}]")
        return

    if args.command == "campaign":
        from aftermath_kv.campaign import CampaignConfig, CampaignRunner

        campaign = CampaignRunner(CampaignConfig.from_toml(args.config))
        if args.action == "run":
            campaign.run(
                dry_run=args.dry_run,
                resume_after_code_change=args.resume_after_code_change,
            )
        elif args.action == "compare":
            from aftermath_kv.campaign.focused import run_focused_comparison

            run_focused_comparison(
                campaign,
                dry_run=args.dry_run,
                resume_after_code_change=args.resume_after_code_change,
            )
        elif args.action == "hybrid":
            from aftermath_kv.campaign.hybrid import run_hybrid_comparison

            run_hybrid_comparison(
                campaign,
                dry_run=args.dry_run,
                resume_after_code_change=args.resume_after_code_change,
            )
        elif args.action == "overview":
            from aftermath_kv.campaign.overview import run_method_overview

            run_method_overview(
                campaign,
                dry_run=args.dry_run,
                resume_after_code_change=args.resume_after_code_change,
            )
        elif args.action == "sota":
            from aftermath_kv.campaign.sota import run_sota_comparison

            run_sota_comparison(
                campaign,
                dry_run=args.dry_run,
                resume_after_code_change=args.resume_after_code_change,
                method=args.sota_method,
            )
        elif args.action == "ruler":
            from aftermath_kv.campaign.ruler import run_ruler_campaign

            run_ruler_campaign(
                campaign,
                dry_run=args.dry_run,
                resume_after_code_change=args.resume_after_code_change,
            )
        elif args.action == "longbench":
            from aftermath_kv.campaign.longbench import run_longbench_campaign

            run_longbench_campaign(
                campaign,
                dry_run=args.dry_run,
                resume_after_code_change=args.resume_after_code_change,
            )
        elif args.action == "refinement-length":
            from aftermath_kv.campaign.refinement_length import run_refinement_length_campaign

            run_refinement_length_campaign(
                campaign,
                dry_run=args.dry_run,
                resume_after_code_change=args.resume_after_code_change,
            )
        elif args.action == "phi-diagnostic":
            from aftermath_kv.campaign.phi_diagnostic import run_phi_diagnostic_campaign

            run_phi_diagnostic_campaign(
                campaign,
                dry_run=args.dry_run,
                resume_after_code_change=args.resume_after_code_change,
            )
        elif args.action == "matched":
            if args.matched_partition is None:
                raise ValueError("--matched-partition is required for campaign matched")
            from aftermath_kv.campaign.matched_budget import run_matched_budget

            run_matched_budget(
                campaign,
                partition=args.matched_partition,
                dry_run=args.dry_run,
                resume_after_code_change=args.resume_after_code_change,
            )
        elif args.action == "status":
            import json

            print(json.dumps(campaign.status(), indent=2, sort_keys=True))
        else:
            print(campaign.report())
        return

    config = ExperimentConfig.from_toml(args.config)
    if args.command == "plot":
        run_plots(config, dry_run=args.dry_run)
        return

    selected_method = getattr(args, "method", None)
    if selected_method:
        get_method(selected_method)
        if selected_method not in config.methods:
            raise ValueError(f"Method '{selected_method}' is not enabled in [pipeline].methods")

    run_pipeline(
        config,
        selected_stage=None if args.command == "run" else args.command,
        selected_method=selected_method,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
