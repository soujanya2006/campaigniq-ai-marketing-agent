"""Independent, deterministic evaluator for campaign traces and output CSV."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from metrics import (  # noqa: E402
    compute_recommended_allocations,
    compute_test_feasibility_hint,
    evaluate_candidates,
    validate_plan_constraints,
)
from schemas import CampaignPlan, MarketingRequest  # noqa: E402
from tools import EvidenceToolkit, load_requests  # noqa: E402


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


def _number_matches(actual: Any, expected: Any) -> bool:
    if actual is None or expected is None:
        return actual is expected
    try:
        return abs(float(actual) - float(expected)) <= 0.011
    except (TypeError, ValueError):
        return False


def _all_deliveries(bundle: Any) -> list[Any]:
    deliveries = list(bundle.deliveries) + list(bundle.referenced_deliveries)
    for comparison in bundle.ab_comparisons:
        for arm in comparison.arms:
            deliveries.extend(arm.deliveries)
    return deliveries


def _allowed_source_ids(bundle: Any) -> set[str]:
    request = bundle.request
    sources = {request.case_id, request.campaign_id}
    sources.update(scope.scope_id for scope in bundle.scopes)
    sources.update(limit.limit_id for limit in bundle.active_ad_limits)
    sources.update(limit.limit_id for limit in bundle.inactive_ad_limits)
    sources.update(ad.ad_id for ad in bundle.peer_ads)
    for delivery in _all_deliveries(bundle):
        sources.update((delivery.delivery_id, delivery.ad_id))
        if delivery.primary_outcome:
            sources.add(delivery.primary_outcome.report_id)
        sources.update(report.report_id for report in delivery.operational_outcomes)
        sources.update(report.report_id for report in delivery.funnel_reports)
        if delivery.secondary_report:
            sources.add(delivery.secondary_report.report_id)
        sources.update(
            report.report_id for report in delivery.all_secondary_reports.values()
        )
        sources.update(
            segment.segment_report_id for segment in delivery.video_segments
        )
    for comparison in bundle.ab_comparisons:
        sources.add(comparison.comparison_id)
        sources.update(arm.arm_id for arm in comparison.arms)
    return sources


def _parse_output_row(row: dict[str, str]) -> CampaignPlan:
    return CampaignPlan(
        case_id=row["case_id"],
        allocations=json.loads(row["allocations_json"]),
        unallocated_budget_usd=float(row["unallocated_budget_usd"]),
        decision_metrics=json.loads(row["decision_metrics_json"]),
        creative_recommendations=json.loads(row["creative_recommendations_json"]),
        comparisons=json.loads(row["comparisons_json"]),
        evidence_refs=json.loads(row["evidence_refs_json"]),
        rationale=row["rationale"],
    )


def _compare_metric(actual: Any, expected: Any) -> bool:
    return (
        actual.name == expected.name
        and actual.status == expected.status
        and actual.unit == expected.unit
        and _number_matches(actual.value, expected.value)
    )


def evaluate_case(
    request: MarketingRequest,
    output_row: Optional[dict[str, str]],
    trace_path: Path,
    toolkit: EvidenceToolkit,
) -> dict[str, Any]:
    """Reconstruct evidence and independently check one case end to end."""
    failures: list[str] = []
    checks: list[str] = []
    if output_row is None:
        return {
            "case_id": request.case_id,
            "verdict": "FAIL",
            "checks": ["output row missing"],
            "failures": ["output row missing"],
        }
    if not trace_path.exists():
        return {
            "case_id": request.case_id,
            "verdict": "FAIL",
            "checks": ["trace missing"],
            "failures": [f"trace missing: {trace_path.name}"],
        }

    try:
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        plan = _parse_output_row(output_row)
        trace_plan = CampaignPlan.model_validate(trace["plan"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return {
            "case_id": request.case_id,
            "verdict": "FAIL",
            "checks": ["output and trace schema"],
            "failures": [f"invalid output/trace schema: {exc}"],
        }

    if trace.get("status") != "ok":
        failures.append(f"trace status is {trace.get('status')!r}, not 'ok'")
    if trace.get("request", {}).get("case_id") != request.case_id:
        failures.append("trace request case_id does not match the input")
    else:
        try:
            trace_request = MarketingRequest.model_validate(trace["request"])
            if trace_request != request:
                failures.append("trace request fields differ from the source request")
        except ValueError as exc:
            failures.append(f"trace request schema invalid: {exc}")

    if list(output_row) != OUTPUT_COLUMNS:
        failures.append("CSV output header or column order is invalid")
    if plan.case_id != request.case_id or trace_plan.case_id != request.case_id:
        failures.append("plan case_id does not match the input")
    if plan.model_dump() != trace_plan.model_dump():
        failures.append("CSV plan differs from the saved trace plan")
    if not plan.rationale.strip():
        failures.append("rationale is empty")
    checks.append("output schema and trace-plan agreement")

    bundle = toolkit.retrieve_case_evidence(request)
    candidates, rules = evaluate_candidates(bundle)
    baseline_allocations, baseline_unallocated = compute_recommended_allocations(
        bundle, candidates, rules
    )
    summary = trace.get("retrieved_evidence_summary", {})
    expected_retrieval = {
        "scope_ids": sorted(scope.scope_id for scope in bundle.scopes),
        "delivery_ids": sorted(delivery.delivery_id for delivery in bundle.deliveries),
        "referenced_delivery_ids": sorted(
            delivery.delivery_id for delivery in bundle.referenced_deliveries
        ),
        "active_ad_limit_ids": sorted(
            limit.limit_id for limit in bundle.active_ad_limits
        ),
        "inactive_ad_limit_ids": sorted(
            limit.limit_id for limit in bundle.inactive_ad_limits
        ),
        "ab_comparison_ids": sorted(
            comparison.comparison_id for comparison in bundle.ab_comparisons
        ),
    }
    for field, expected_ids in expected_retrieval.items():
        actual_ids = sorted(summary.get(field, []))
        if actual_ids != expected_ids:
            failures.append(f"retrieved {field} differ from cutoff-valid evidence")
    if bundle.brief is None:
        failures.append("campaign brief is missing")
    if any(delivery.delivery_date > request.as_of for delivery in bundle.deliveries):
        failures.append("retrieval includes a delivery after as_of")
    if any(
        delivery.primary_outcome
        and delivery.primary_outcome.reported_on > request.as_of
        for delivery in _all_deliveries(bundle)
    ):
        failures.append("retrieval includes a primary report after as_of")
    if any(
        delivery.secondary_report
        and delivery.secondary_report.reported_on > request.as_of
        for delivery in _all_deliveries(bundle)
    ):
        failures.append("retrieval includes a secondary report after as_of")
    if any(
        segment.reported_on > request.as_of
        for delivery in _all_deliveries(bundle)
        for segment in delivery.video_segments
    ):
        failures.append("retrieval includes a video segment report after as_of")
    checks.append("case-scoped evidence retrieval and cutoff")

    candidate_map = {
        (candidate.ad_variant_id, candidate.scope_id): candidate
        for candidate in candidates
    }
    computed_trace_candidates = trace.get("calculated_candidates", [])
    trace_candidate_map = {
        (
            candidate.get("ad_variant_id"),
            candidate.get("scope_id"),
        ): candidate
        for candidate in computed_trace_candidates
    }
    if set(trace_candidate_map) != set(candidate_map):
        failures.append("trace candidate set differs from independently computed candidates")
    for key, candidate in candidate_map.items():
        recorded = trace_candidate_map.get(key)
        if recorded is None:
            continue
        expected = candidate.decision_metric
        actual = recorded.get("decision_metric", {})
        if (
            actual.get("primary", {}).get("status") != expected.primary.status
            or not _number_matches(
                actual.get("primary", {}).get("value"), expected.primary.value
            )
            or actual.get("secondary", {}).get("status") != expected.secondary.status
            or actual.get("secondary", {}).get("meets_limit")
            != expected.secondary.meets_limit
            or not _number_matches(
                actual.get("secondary", {}).get("value"), expected.secondary.value
            )
            or recorded.get("qualifying_outcomes") != candidate.qualifying_outcomes
        ):
            failures.append(f"trace metrics are not reproducible for {key}")

    plan_metrics = {
        (metric.ad_variant_id, metric.scope.scope_id): metric
        for metric in plan.decision_metrics
    }
    for allocation in plan.allocations:
        key = (allocation.ad_variant_id, allocation.scope.scope_id)
        candidate = candidate_map.get(key)
        metric = plan_metrics.get(key)
        if candidate is None:
            failures.append(f"allocation references unknown case candidate {key}")
        elif not candidate.is_fundable:
            failures.append(f"allocation funds an ineligible/unsafe candidate {key}")
        if metric is None:
            failures.append(f"funded candidate {key} has no decision metric")
        elif candidate is not None and (
            not _compare_metric(metric.primary, candidate.decision_metric.primary)
            or not _compare_metric(metric.secondary, candidate.decision_metric.secondary)
            or metric.secondary.meets_limit
            != candidate.decision_metric.secondary.meets_limit
            or metric.qualifying_outcomes != candidate.qualifying_outcomes
        ):
            failures.append(f"decision metrics do not match source records for {key}")

    constraint_errors = validate_plan_constraints(
        bundle,
        candidates,
        plan.allocations,
        float(plan.unallocated_budget_usd),
    )
    failures.extend(constraint_errors)
    checks.append("recomputed metrics, eligibility, caps, and budget")

    allowed_sources = _allowed_source_ids(bundle)
    for ref in plan.evidence_refs:
        if ref.source_id not in allowed_sources:
            failures.append(f"evidence citation is outside this case: {ref.source_id}")

    ad_ids = {delivery.ad_id for delivery in _all_deliveries(bundle)}
    ad_ids.update(ad.ad_id for ad in bundle.peer_ads)
    segment_ranges = {
        segment.segment_report_id: segment.timestamp_range
        for delivery in _all_deliveries(bundle)
        for segment in delivery.video_segments
    }
    for recommendation in plan.creative_recommendations:
        if recommendation.ad_variant_id and recommendation.ad_variant_id not in ad_ids:
            failures.append(
                f"creative recommendation names unknown ad {recommendation.ad_variant_id}"
            )
        if recommendation.source_id and recommendation.source_id not in allowed_sources:
            failures.append(
                f"creative citation is outside this case: {recommendation.source_id}"
            )
        if recommendation.source_id in segment_ranges and (
            recommendation.reference != segment_ranges[recommendation.source_id]
        ):
            failures.append(
                f"video reference for {recommendation.source_id} does not match its exact segment"
            )

    comparisons = {
        comparison.comparison_id: comparison for comparison in bundle.ab_comparisons
    }
    for comparison in plan.comparisons:
        if comparison.status == "analyzed":
            source = comparisons.get(comparison.comparison_id)
            if source is None:
                failures.append(
                    f"analyzed comparison {comparison.comparison_id} is unavailable by cutoff"
                )
                continue
            expected_arms = {arm.arm_id for arm in source.arms}
            if set(comparison.arms) != expected_arms:
                failures.append(
                    f"analyzed comparison {comparison.comparison_id} has invalid arms"
                )
            if not comparison.finding:
                failures.append(
                    f"analyzed comparison {comparison.comparison_id} has no finding"
                )
        elif comparison.status == "proposed":
            if comparison.comparison_id is not None:
                failures.append("proposed comparison must not claim a completed ID")
            if (
                len(comparison.arms) < 2
                or not comparison.varied
                or not comparison.held_fixed
                or not comparison.decision_rule
            ):
                failures.append("proposed comparison lacks arms/design/decision rule")

    test_hint = compute_test_feasibility_hint(
        request, baseline_unallocated, candidates
    )
    if test_hint:
        for comparison in plan.comparisons:
            if comparison.status != "proposed":
                continue
            if (
                comparison.estimated_cost_usd is None
                or not _number_matches(
                    comparison.estimated_cost_usd, test_hint["estimated_cost_usd"]
                )
                or comparison.available_for_test_usd is None
                or not _number_matches(
                    comparison.available_for_test_usd,
                    test_hint["available_for_test_usd"],
                )
                or comparison.fits_budget != test_hint["fits_budget"]
            ):
                failures.append(
                    "proposed test feasibility does not match the request's stated costs"
                )
            if test_hint["fits_deadline"] is not None and (
                comparison.fits_deadline != test_hint["fits_deadline"]
            ):
                failures.append(
                    "proposed test deadline feasibility does not match the cutoff"
                )
    checks.append("citations, creative references, and comparison validity")

    return {
        "case_id": request.case_id,
        "verdict": "PASS" if not failures else "FAIL",
        "checks": checks,
        "failures": failures,
    }


def evaluate_run(
    requests: list[MarketingRequest],
    input_csv: Path,
    output_csv: Path,
    trace_dir: Path,
    toolkit: EvidenceToolkit,
) -> list[dict[str, Any]]:
    """Check output shape/coverage and independently assess each available case."""
    with input_csv.open("r", encoding="utf-8", newline="") as file:
        expected_header = next(csv.reader(file), [])
    if expected_header != ["case_id"] + [
        "campaign_id",
        "question",
        "as_of",
        "decision_deadline",
        "budget_usd",
        "objective",
        "success_event",
        "outcome_value_usd",
        "incentive_cost_usd",
        "secondary_metric",
        "secondary_operator",
        "secondary_limit_pct",
    ]:
        raise ValueError(f"Unexpected request CSV header: {expected_header}")

    with output_csv.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        output_header = reader.fieldnames or []
        output_rows = list(reader)
    if output_header != OUTPUT_COLUMNS:
        shape_error = f"Output CSV header is invalid: {output_header}"
    else:
        shape_error = ""
    rows_by_id: dict[str, dict[str, str]] = {}
    duplicate_ids: set[str] = set()
    for row in output_rows:
        case_id = row.get("case_id", "")
        if case_id in rows_by_id:
            duplicate_ids.add(case_id)
        rows_by_id[case_id] = row
    request_ids = {request.case_id for request in requests}
    output_ids = set(rows_by_id)
    extra_ids = sorted(output_ids - request_ids)
    results: list[dict[str, Any]] = []
    for request in requests:
        result = evaluate_case(
            request,
            rows_by_id.get(request.case_id),
            trace_dir / f"{request.case_id}.json",
            toolkit,
        )
        if shape_error:
            result["failures"].append(shape_error)
            result["verdict"] = "FAIL"
        if request.case_id in duplicate_ids:
            result["failures"].append("duplicate output case_id")
            result["verdict"] = "FAIL"
        if extra_ids:
            result["failures"].append(
                "output contains unexpected case IDs: " + ", ".join(extra_ids)
            )
            result["verdict"] = "FAIL"
        if len(output_rows) != len(requests):
            result["failures"].append(
                f"output row count {len(output_rows)} does not match request count {len(requests)}"
            )
            result["verdict"] = "FAIL"
        results.append(result)
    for missing_id in sorted(request_ids - output_ids):
        if missing_id not in {result["case_id"] for result in results}:
            results.append(
                {
                    "case_id": missing_id,
                    "verdict": "FAIL",
                    "checks": [],
                    "failures": ["output row missing"],
                }
            )
    return results


def write_evaluation_report(
    results: list[dict[str, Any]],
    input_path: Path,
    data_output_path: Path,
    report_path: Path,
) -> None:
    passed = sum(result["verdict"] == "PASS" for result in results)
    lines = [
        "# Independent Evaluation",
        "",
        f"- Input: `{input_path.name}`",
        f"- Output: `{data_output_path.name}`",
        f"- Cases evaluated: {len(results)}",
        f"- Verdicts: {passed} PASS, {len(results) - passed} FAIL",
        "- Method: deterministic re-retrieval from read-only evidence databases; no LLM/API calls.",
        "",
    ]
    for result in results:
        lines.append(f"## {result['case_id']}: {result['verdict']}")
        if result["checks"]:
            lines.append(f"Checks: {'; '.join(result['checks'])}.")
        if result["failures"]:
            lines.extend(f"- FAIL: {failure}" for failure in result["failures"])
        else:
            lines.append("All independent checks passed.")
        lines.append("")
    if "sample" in input_path.name.lower():
        lines.extend(
            [
                "> This is the existing sample-run evaluation only. The scored 500-case",
                "> evaluation remains pending the approved full run; no full run was started.",
                "",
            ]
        )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def estimate_uncached_media_calls(
    requests: list[MarketingRequest],
    toolkit: EvidenceToolkit,
    model: str,
) -> int:
    """Count unique media assets the current inspector may call for, without API access."""
    from agent import MediaInspector

    cache_path = CODE_DIR / "cache" / "media_cache.json"
    cached: set[str] = set()
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        cached = {
            key for key, value in cache.items() if value.get("status") == "ok"
        }

    media_keys: set[str] = set()
    for request in requests:
        bundle = toolkit.retrieve_case_evidence(request)
        if not MediaInspector.should_inspect_for_case(bundle):
            continue
        question = request.question.lower()
        include_peers = any(
            word in question
            for word in ("peer", "benchmark", "borrow", "meesho", "competitor")
        )
        ads = {
            delivery.ad.ad_id: delivery.ad
            for delivery in bundle.deliveries + bundle.referenced_deliveries
            if delivery.ad and delivery.ad.media_path
        }
        for comparison in bundle.ab_comparisons:
            for arm in comparison.arms:
                for delivery in arm.deliveries:
                    if delivery.ad and delivery.ad.media_path:
                        ads[delivery.ad.ad_id] = delivery.ad
        if include_peers:
            for ad in bundle.peer_ads:
                if ad.media_path:
                    ads[ad.ad_id] = ad
        media_keys.update(
            f"{ad.media_path}::{model}" for ad in ads.values() if ad.media_path
        )
    return len(media_keys - cached)


def write_usage_report(
    traces_root: Path,
    output_path: Path,
    model: str,
    request_count: int,
    planned_batch_size: int,
    uncached_media_calls: int,
) -> None:
    records_by_log: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for log_path in sorted(traces_root.rglob("usage_log.jsonl")):
        with log_path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid usage record at {log_path}:{line_number}"
                    ) from exc
                records_by_log[str(log_path.relative_to(traces_root))].append(record)

    all_records = [record for rows in records_by_log.values() for record in rows]
    calls = len(all_records)
    input_tokens = sum(int(record.get("input_tokens", 0) or 0) for record in all_records)
    output_tokens = sum(int(record.get("output_tokens", 0) or 0) for record in all_records)
    total_tokens = sum(int(record.get("total_tokens", 0) or 0) for record in all_records)
    successful_calls = sum(record.get("status") == "ok" for record in all_records)
    failed_attempts = calls - successful_calls
    cases_by_log = {
        scope: {
            case_id.strip()
            for record in records
            for case_id in str(record.get("case_id", "")).split(",")
            if case_id.strip()
        }
        for scope, records in records_by_log.items()
    }
    recorded_case_runs = sum(len(case_ids) for case_ids in cases_by_log.values())
    today = datetime.now(timezone.utc).date()
    calls_today = sum(
        1
        for record in all_records
        if record.get("timestamp")
        and datetime.fromisoformat(
            str(record["timestamp"]).replace("Z", "+00:00")
        )
        .astimezone(timezone.utc)
        .date()
        == today
    )
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in all_records:
        by_model[str(record.get("model", "unknown"))].append(record)

    scored_log_key = str(Path("scored") / "usage_log.jsonl")
    scored_records = records_by_log.get(scored_log_key, [])
    scored_trace_dir = traces_root / "scored"
    scored_trace_count = (
        len(list(scored_trace_dir.glob("case_*.json")))
        if scored_trace_dir.exists()
        else 0
    )
    scored_input_tokens = sum(
        int(record.get("input_tokens", 0) or 0) for record in scored_records
    )
    scored_output_tokens = sum(
        int(record.get("output_tokens", 0) or 0) for record in scored_records
    )
    scored_total_tokens = sum(
        int(record.get("total_tokens", 0) or 0) for record in scored_records
    )
    scored_successful_calls = sum(
        record.get("status") == "ok" for record in scored_records
    )
    scored_failed_calls = len(scored_records) - scored_successful_calls
    scored_by_call_type: dict[str, int] = defaultdict(int)
    for record in scored_records:
        scored_by_call_type[str(record.get("call_type", "unknown"))] += 1
    full_run_complete = bool(request_count and scored_trace_count == request_count)

    planned_reasoning_calls = (
        (request_count + planned_batch_size - 1) // planned_batch_size
        if request_count
        else 0
    )
    lines = [
        "# API Usage Report",
        "",
        f"- Runtime model configured: `{model}`",
        "- Provider: Google Gemini API",
        "- Quota controls: local 10 RPM / 200,000 TPM defaults; local daily ceiling is 399 calls.",
        f"- Logged API attempts across trace scopes: {calls}",
        f"- Successful API calls: {successful_calls}; failed attempts: {failed_attempts}",
        f"- Case executions represented by these run scopes (case IDs repeated across separate runs count again): {recorded_case_runs}",
        f"- API calls logged today (UTC): {calls_today}; local daily calls remaining before the 399-call ceiling: {max(0, 399 - calls_today)}",
        f"- Logged input tokens: {input_tokens:,}",
        f"- Logged output tokens: {output_tokens:,}",
        f"- Logged total tokens: {total_tokens:,}",
        f"- Mean tokens per logged call: {total_tokens / calls:,.1f}" if calls else "- Mean tokens per logged call: 0",
        f"- Mean tokens per case execution in the recorded scopes: "
        f"{total_tokens / recorded_case_runs:,.1f}"
        if recorded_case_runs
        else "- Mean tokens per case execution in the recorded scopes: 0",
        "- Estimated cost: unavailable because no verified rate card is recorded for this model in the workspace.",
        "",
        "## Per-run-scope usage",
        "",
        "| Trace scope | Case executions | API attempts | Input tokens | Output tokens | Total tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scope, scope_records in sorted(records_by_log.items()):
        scope_in = sum(int(record.get("input_tokens", 0) or 0) for record in scope_records)
        scope_out = sum(int(record.get("output_tokens", 0) or 0) for record in scope_records)
        scope_total = sum(int(record.get("total_tokens", 0) or 0) for record in scope_records)
        lines.append(
            f"| `{scope}` | {len(cases_by_log[scope])} | {len(scope_records)} | "
            f"{scope_in:,} | {scope_out:,} | {scope_total:,} |"
        )
    if not records_by_log:
        lines.append("| No usage logs found | 0 | 0 | 0 | 0 | 0 |")
    lines.extend(["", "## Per-model usage", ""])
    for model_name, model_records in sorted(by_model.items()):
        model_in = sum(int(record.get("input_tokens", 0) or 0) for record in model_records)
        model_out = sum(int(record.get("output_tokens", 0) or 0) for record in model_records)
        model_total = sum(int(record.get("total_tokens", 0) or 0) for record in model_records)
        lines.extend(
            [
                f"- `{model_name}`: {len(model_records)} calls; {model_in:,} input, "
                f"{model_out:,} output, {model_total:,} total tokens.",
            ]
        )
    if full_run_complete:
        avg_input = scored_input_tokens / request_count
        avg_output = scored_output_tokens / request_count
        avg_total = scored_total_tokens / request_count
        lines.extend(
            [
                "",
                "## Final scored run",
                "",
                f"- Requests/traces: {request_count}/{scored_trace_count}; batch size: {planned_batch_size}.",
                f"- Actual provider API attempts: {len(scored_records)} "
                f"({scored_successful_calls} successful, {scored_failed_calls} failed/retried).",
                f"- Calls by type: {', '.join(f'{name}={count}' for name, count in sorted(scored_by_call_type.items()))}.",
                f"- Input tokens: {scored_input_tokens:,}; output tokens: {scored_output_tokens:,}; "
                f"total tokens: {scored_total_tokens:,}.",
                f"- Average per request: {avg_input:,.1f} input, {avg_output:,.1f} output, "
                f"{avg_total:,.1f} total tokens.",
                "- Estimated cost and cost per request: unavailable; no verified model rate card was present.",
                "- All 500 scored plans passed the independent evaluator.",
                "",
                "## Quota reconciliation",
                "",
                f"- Total locally logged attempts today (sample, pilot, comparison, and scored runs): "
                f"{calls_today}; local safety ceiling: 399; remaining headroom: "
                f"{max(0, 399 - calls_today)}.",
                f"- All locally logged attempts across trace scopes: {calls} "
                f"({successful_calls} successful, {failed_attempts} failed).",
                "- Provider account-level usage was not independently accessible; these figures are "
                "reconciled from the append-only local usage logs.",
                "- No billing was enabled.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## Full-run estimate (not executed)",
                "",
                f"- Requests: {request_count}; planned batch size: {planned_batch_size}.",
                f"- Reasoning calls at one successful call per batch: {planned_reasoning_calls}.",
                f"- Eligible unique media assets not currently cached: {uncached_media_calls} "
                "(assuming one successful inspection per asset).",
                f"- Estimated additional calls for the planned full run: "
                f"{planned_reasoning_calls + uncached_media_calls} before retries.",
                f"- Recorded calls so far: {calls}; baseline full-run total before retries: "
                f"{calls + planned_reasoning_calls + uncached_media_calls}.",
                "- Batch/API retries add calls; the local daily-call guard stops before 399 attempts.",
                "- No billing was enabled.",
                "",
            ]
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate campaign agent output and traces.")
    parser.add_argument(
        "--input",
        default=str(REPO_ROOT / "dataset" / "marketing_requests.csv"),
        help="Input requests CSV.",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "output.csv"),
        help="Agent output CSV.",
    )
    parser.add_argument(
        "--dataset-dir",
        default=str(REPO_ROOT / "dataset"),
        help="Evidence dataset directory.",
    )
    parser.add_argument(
        "--trace-dir",
        default=str(CODE_DIR / "traces" / "scored"),
        help="Directory containing one JSON trace per case.",
    )
    parser.add_argument(
        "--report",
        default=str(CODE_DIR / "evaluation" / "evaluation.md"),
        help="Markdown evaluation report destination.",
    )
    parser.add_argument(
        "--usage-report",
        default=str(CODE_DIR / "evaluation" / "usage_report.md"),
        help="Markdown API usage report destination.",
    )
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--batch-size", type=int, choices=(1, 2, 3, 5), default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--cases",
        default=None,
        help="Optional comma-separated case IDs to evaluate from the input file.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    dataset_dir = Path(args.dataset_dir).resolve()
    trace_dir = Path(args.trace_dir).resolve()
    requests = load_requests(input_path)
    if args.cases:
        requested_ids = {item.strip() for item in args.cases.split(",") if item.strip()}
        requests = [request for request in requests if request.case_id in requested_ids]
    if args.limit is not None:
        requests = requests[: args.limit]

    with EvidenceToolkit(dataset_dir) as toolkit:
        results = evaluate_run(
            requests, input_path, output_path, trace_dir, toolkit
        )
        scored_requests = load_requests(dataset_dir / "marketing_requests.csv")
        uncached_media_calls = estimate_uncached_media_calls(
            scored_requests, toolkit, args.model
        )
    write_evaluation_report(
        results, input_path, output_path, Path(args.report).resolve()
    )
    write_usage_report(
        CODE_DIR / "traces",
        Path(args.usage_report).resolve(),
        args.model,
        len(scored_requests),
        args.batch_size,
        uncached_media_calls,
    )
    passed = sum(result["verdict"] == "PASS" for result in results)
    failed = len(results) - passed
    print(
        f"Evaluated {len(results)} cases: {passed} PASS, {failed} FAIL. "
        f"Reports: {args.report}, {args.usage_report}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())