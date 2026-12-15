"""CLI entry point for running the hybrid marketing campaign agent."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Optional

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent, DailyQuotaExhaustedError
from tools import EvidenceToolkit, load_requests


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def write_output_csv(rows: list[dict], output_path: Path) -> None:
    """Write campaign plans to CSV with UTF-8 encoding, LF line endings, and exact column order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_COLUMNS,
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the HackerRank Orchestrate Dec 2026 marketing campaign agent."
    )
    parser.add_argument(
        "--input",
        default=str(REPO_ROOT / "dataset" / "marketing_requests.csv"),
        help="Path to input marketing requests CSV.",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "output.csv"),
        help="Path to output CSV file.",
    )
    parser.add_argument(
        "--dataset-dir",
        default=str(REPO_ROOT / "dataset"),
        help="Path to dataset directory.",
    )
    parser.add_argument(
        "--run-scope",
        default=None,
        help="Trace subdirectory under code/traces/ (defaults to 'sample' or 'scored').",
    )
    parser.add_argument(
        "--cases",
        default=None,
        help="Optional comma-separated subset of case_ids to process.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of requests to process.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Gemini model identifier (default: GEMINI_MODEL or gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=None,
        help="Global requests-per-minute cap (default: GEMINI_RPM_LIMIT or 10).",
    )
    parser.add_argument(
        "--tpm",
        type=int,
        default=None,
        help="Global tokens-per-minute cap (default: GEMINI_TPM_LIMIT or 200000).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        choices=(1, 2, 3, 5),
        default=5,
        help="Independent cases per Gemini reasoning call (1, 2, 3, or 5).",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Ignore saved checkpoints and re-run selected cases.",
    )
    parser.add_argument(
        "--refresh-cases",
        default="",
        help="Comma-separated case IDs to rerun while reusing other compatible checkpoints.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    dataset_dir = Path(args.dataset_dir).resolve()

    requests = load_requests(input_path)
    if args.cases:
        wanted = {c.strip() for c in args.cases.split(",") if c.strip()}
        requests = [r for r in requests if r.case_id in wanted]
    if args.limit is not None:
        requests = requests[: args.limit]

    if not requests:
        print("No matching requests found.", file=sys.stderr)
        return 1
    requested_ids = [request.case_id for request in requests]
    if len(set(requested_ids)) != len(requested_ids):
        print(
            "Input contains duplicate case_ids; refusing to generate duplicate output.",
            file=sys.stderr,
        )
        return 1
    refresh_case_ids = {
        case_id.strip() for case_id in args.refresh_cases.split(",") if case_id.strip()
    }

    run_scope = args.run_scope
    if not run_scope:
        run_scope = "sample" if "sample" in input_path.name.lower() else "scored"

    agent = CampaignAgent(
        repo_root=REPO_ROOT,
        run_scope=run_scope,
        model_name=args.model,
        rpm_limit=args.rpm,
        tpm_limit=args.tpm,
    )

    t0 = time.perf_counter()
    csv_rows: list[dict] = []
    resumed_count = 0
    total_calls = 0
    total_input_tokens = 0
    total_output_tokens = 0
    total_tokens = 0
    media_api_calls = 0
    media_cache_hits = 0

    try:
        with EvidenceToolkit(dataset_dir) as toolkit:
            for start in range(0, len(requests), args.batch_size):
                group = requests[start : start + args.batch_size]
                if args.batch_size == 1 or len(group) == 1:
                    traces = [
                        agent.process_request(
                            group[0],
                            toolkit=toolkit,
                            use_checkpoint=(
                                not args.no_checkpoint
                                and group[0].case_id not in refresh_case_ids
                            ),
                        )
                    ]
                else:
                    traces = agent.process_batch(
                        group,
                        toolkit=toolkit,
                        use_checkpoint=not args.no_checkpoint,
                        refresh_case_ids=refresh_case_ids,
                    )

                for offset, (req, trace) in enumerate(zip(group, traces), start=1):
                    csv_rows.append(trace["csv_row"])
                    if trace.get("resumed_from_checkpoint"):
                        resumed_count += 1
                    else:
                        for model_call in trace.get("model_calls", []):
                            total_calls += 1
                            total_input_tokens += model_call.get("input_tokens", 0)
                            total_output_tokens += model_call.get("output_tokens", 0)
                            total_tokens += model_call.get("total_tokens", 0)
                        media_stats = trace.get(
                            "retrieved_evidence_summary", {}
                        ).get("media_stats", {})
                        media_api_calls += media_stats.get("api_calls", 0)
                        media_cache_hits += media_stats.get("cache_hits", 0)

                    idx = start + offset
                    if idx % 10 == 0 or idx == len(requests):
                        elapsed = round(time.perf_counter() - t0, 1)
                        print(
                            f"[{idx}/{len(requests)}] last={req.case_id} "
                            f"(resumed={resumed_count}, reasoning_calls={total_calls}, "
                            f"media_calls={media_api_calls}, tokens={total_tokens}, elapsed={elapsed}s)"
                        )
    except DailyQuotaExhaustedError as e:
        print(
            f"\nHALTED SAFELY (Daily Quota Exhausted): {e}\n"
            f"Completed {len(csv_rows)}/{len(requests)} cases. Checkpoints saved under {agent.traces_dir}.",
            file=sys.stderr,
        )
        return 2

    if len(csv_rows) != len(requests):
        raise RuntimeError(
            f"Refusing incomplete output: generated {len(csv_rows)} of {len(requests)} requested rows."
        )
    output_ids = [row["case_id"] for row in csv_rows]
    if len(set(output_ids)) != len(output_ids) or set(output_ids) != set(requested_ids):
        raise RuntimeError(
            "Refusing output with duplicate, missing, or unexpected case IDs."
        )
    write_output_csv(csv_rows, output_path)
    total_elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"\nDone: wrote {len(csv_rows)} rows to {output_path} in {total_elapsed}s "
        f"(reasoning_calls={total_calls}, media_calls={media_api_calls}, media_cache_hits={media_cache_hits}, "
        f"input_tokens={total_input_tokens}, output_tokens={total_output_tokens}, total_tokens={total_tokens})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
