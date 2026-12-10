"""Command line entry points for the closed-set identification study."""

from __future__ import annotations

import argparse
import json
import sys

from speaker_id.config import FinalEvaluationLocked, load_config, paths_of, project_root, protocol_config, resolve_path
from speaker_id.integrity import verify_protocol
from speaker_id.tables import read_table


def _add_config(subparsers: argparse._SubParsersAction, name: str, help_text: str) -> argparse.ArgumentParser:
    command = subparsers.add_parser(name, help=help_text)
    command.add_argument("--config", required=True, help="Path to a YAML config")
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Closed-set speaker identification on frozen embeddings")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_config(subparsers, "audit", "Inventory face tracks and waveforms")
    _add_config(subparsers, "splits", "Write disjoint speaker, video, and enrollment assignments")
    _add_config(subparsers, "embed", "Cache frozen embeddings for the selected development utterances")
    evaluate = _add_config(subparsers, "evaluate", "Fit classifiers and score held-out utterances")
    evaluate.add_argument("--preflight", action="store_true", help="Validate the final run inputs without scoring")
    _add_config(subparsers, "report", "Aggregate development metrics and write plots")
    _add_config(subparsers, "check-encoders", "Record a synthetic checkpoint-interface check")
    _add_config(subparsers, "integrity", "Re-check a saved protocol against its config")
    _add_config(subparsers, "screen", "Recheck scored membership and flag 2-second content candidates")
    _add_config(subparsers, "screen-replacements", "Score-free screen of overlap-correction replacement crops")
    _add_config(subparsers, "screen-final-content", "Score-free final enrollment versus final test content screen")
    close = subparsers.add_parser("close-final-content", help="Apply final listening decisions before scoring")
    close.add_argument("--config", required=True)
    close.add_argument("--decisions", required=True)
    close.add_argument("--next-manifest-dir")
    _add_config(subparsers, "prepare-pools", "Write the DEMAND split and MUSAN availability without scoring")
    _add_config(subparsers, "probe-encoder", "Measure one frozen self-supervised speaker checkpoint")
    _add_config(subparsers, "paper", "Write equivalence, centroid, and timing tables from saved predictions")
    noise = subparsers.add_parser("check-noise", help="Record a synthetic SNR arithmetic check")
    noise.add_argument("--output-dir", default="results/synthetic")
    fetch = subparsers.add_parser("fetch-metadata", help="Download small public VoxCeleb metadata tables")
    fetch.add_argument("--references-dir", default="references")
    return parser


def run_integrity(config_path: str) -> None:
    config = load_config(config_path)
    protocol = protocol_config(config)
    manifest_dir = resolve_path(paths_of(config)["manifest_dir"], project_root())
    speakers = read_table(manifest_dir / "speakers.csv")
    assignments = read_table(manifest_dir / "crop_assignments.csv")
    subsets = read_table(manifest_dir / "enrollment_subsets.csv")
    errors = verify_protocol(speakers, assignments, subsets, protocol)
    if errors:
        raise RuntimeError("Protocol integrity failed:\n" + "\n".join(errors[:30]))
    print(
        f"protocol integrity ok: {(speakers['partition'] == 'dev').sum()} development, "
        f"{(speakers['partition'] == 'final').sum()} final",
        flush=True,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "audit":
            from speaker_id.protocol_io import audit_then_note

            audit_then_note(args.config)
        elif args.command == "splits":
            from speaker_id.protocol_io import run_splits

            run_splits(args.config)
        elif args.command == "embed":
            from speaker_id.evaluate import run_embedding_only

            run_embedding_only(args.config)
        elif args.command == "evaluate":
            from speaker_id.evaluate import run_evaluation

            run_evaluation(args.config, preflight=args.preflight)
        elif args.command == "report":
            from speaker_id.report import run_report

            run_report(args.config)
        elif args.command == "check-encoders":
            from speaker_id.checks import run_encoder_contract

            run_encoder_contract(args.config)
        elif args.command == "check-noise":
            from speaker_id.checks import run_noise_check

            run_noise_check(project_root() / args.output_dir)
        elif args.command == "fetch-metadata":
            from speaker_id.checks import fetch_public_metadata

            fetch_public_metadata(project_root() / args.references_dir)
        elif args.command == "integrity":
            run_integrity(args.config)
        elif args.command == "screen":
            from speaker_id.overlap import run_screen

            run_screen(args.config)
        elif args.command == "screen-replacements":
            from speaker_id.content_checks import run_replacement_screen

            run_replacement_screen(args.config)
        elif args.command == "screen-final-content":
            from speaker_id.content_checks import run_final_content_screen

            run_final_content_screen(args.config)
        elif args.command == "close-final-content":
            from speaker_id.content_checks import close_final_content

            close_final_content(args.config, args.decisions, args.next_manifest_dir)
        elif args.command == "prepare-pools":
            from speaker_id.pools import pool_report

            config = load_config(args.config)
            noise_root = resolve_path(paths_of(config)["noise_root"], project_root())
            musan_value = config.get("musan_root", "")
            musan_root = resolve_path(musan_value, project_root()) if musan_value else None
            from speaker_id.noise import noise_manifest_rows, protocol_noise_rows
            from speaker_id.pools import cache_identity_report

            report = pool_report(noise_root, musan_root)
            report.update(cache_identity_report(protocol_noise_rows(noise_manifest_rows(noise_root))))
            output = resolve_path(config["output_dir"], project_root())
            output.mkdir(parents=True, exist_ok=True)
            (output / "noise_pools.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"pools: {report['n_demand_environments']} DEMAND, MUSAN {report['musan_status']}", flush=True)
        elif args.command == "probe-encoder":
            from speaker_id.probe import run_probe

            run_probe(args.config)
        elif args.command == "paper":
            from speaker_id.paper import run_paper

            run_paper(args.config)
        else:
            raise ValueError(f"Unknown command {args.command}")
    except FinalEvaluationLocked as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
