"""Stage 3 unit tests for rate limiting, retries, media caching, checkpointing, and generalization."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import (
    CampaignAgent,
    DailyCallBudget,
    DailyQuotaExhaustedError,
    GlobalRateLimiter,
    _is_daily_quota_error,
    _is_transient_error,
)
from metrics import compute_recommended_allocations, compute_test_feasibility_hint, evaluate_candidates
from schemas import (
    AgentReasoningOutput,
    BatchedCaseReasoningOutput,
    BatchReasoningResponse,
    GeminiAllocation,
    GeminiEvidenceRef,
    GeminiScopeRef,
    MarketingRequest,
)
from tools import EvidenceToolkit, load_requests


def _prompt_payload(prompt: str) -> dict:
    start = prompt.index("{")
    payload, _ = json.JSONDecoder().raw_decode(prompt[start:])
    return payload


class TestStage3SafeguardsAndGeneralization(unittest.TestCase):
    """Verify rate limiting, retries, caching, checkpointing, and zero hardcoded case logic."""

    def test_synthetic_dataset_generalization(self) -> None:
        """Build an isolated synthetic SQLite dataset to prove zero overfitting to sample IDs."""
        with tempfile.TemporaryDirectory() as tmp:
            ds = Path(tmp) / "dataset"
            (ds / "campaign_briefs").mkdir(parents=True)
            (ds / "campaign_briefs" / "synth.md").write_text(
                "# Synthetic Brand\n\n- **Campaign ID** `campaign_99`\n\nGoal: lower cost per widget.\n",
                encoding="utf-8",
            )

            def init_db(name: str, ddl: str, rows: list[tuple], insert_sql: str) -> None:
                c = sqlite3.connect(ds / name)
                c.execute(ddl)
                if rows:
                    c.executemany(insert_sql, rows)
                c.commit()
                c.close()

            init_db(
                "case_scopes.sqlite",
                "CREATE TABLE case_scopes (scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, age_band TEXT, eligible INTEGER, max_spend_usd REAL)",
                [
                    ("sc_a", "synth_01", "US", "Region A", "builders", "Web", "feed", "desktop", "web", "en-US", "25-44", 1, 80.0),
                    ("sc_b", "synth_01", "US", "Region B", "builders", "Web", "feed", "desktop", "web", "en-US", "25-44", 0, 100.0),
                ],
                "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            )
            init_db(
                "ads.sqlite",
                "CREATE TABLE ads (ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)",
                [
                    ("ad_x", "campaign_99", "Try widget X", "Sign Up", "", "campaign", "Synth"),
                    ("ad_y", "campaign_99", "Try widget Y", "Sign Up", "", "campaign", "Synth"),
                ],
                "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
            )
            init_db(
                "ad_limits.sqlite",
                "CREATE TABLE ad_limits (limit_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT)",
                [
                    ("lim_1", "sc_a", "ad_x", 50.0, None, "2026-05-01", "2026-05-01", "Active cap"),
                    ("lim_2", "sc_a", "ad_x", 99.0, None, "2026-05-10", "2026-05-02", "Future effective cap"),
                ],
                "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
            )
            init_db(
                "delivery_report.sqlite",
                "CREATE TABLE delivery_report (delivery_id TEXT PRIMARY KEY, scope_id TEXT, delivery_date TEXT, impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL, ad_id TEXT)",
                [
                    ("del_1", "sc_a", "2026-04-20", 1000, 50, 60, None, 60.0, "ad_x"),
                    ("del_2", "sc_a", "2026-04-20", 1000, 40, 50, None, 60.0, "ad_y"),
                    ("del_3", "sc_b", "2026-04-20", 1000, 90, 95, None, 30.0, "ad_x"),
                ],
                "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
            )
            init_db(
                "outcome_reports.sqlite",
                "CREATE TABLE outcome_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, event TEXT, stage TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)",
                [
                    ("or_1", "del_1", "widget_signup", "outcome", 20, "2026-04-25", None, None),
                    ("or_2", "del_1", "widget_signup", "outcome", 12, "2026-05-01", None, "Signed review replacing cumulative"),
                    ("or_3", "del_2", "widget_signup", "outcome", 10, "2026-05-01", None, None),
                    ("or_4", "del_3", "widget_signup", "outcome", 15, "2026-05-01", None, None),
                ],
                "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
            )
            init_db(
                "secondary_reports.sqlite",
                "CREATE TABLE secondary_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)",
                [
                    ("sr_1", "del_1", "churn_rate", 1, 20, 7, "2026-05-02", None),
                    ("sr_2", "del_2", "churn_rate", None, 15, 7, "2026-05-02", "2026-05-05"),
                    ("sr_3", "del_3", "churn_rate", 0, 20, 7, "2026-05-02", None),
                ],
                "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
            )
            init_db(
                "ab_tests.sqlite",
                "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)",
                [],
                "INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)",
            )
            init_db(
                "video_segment_metrics.sqlite",
                "CREATE TABLE video_segment_metrics (segment_report_id TEXT PRIMARY KEY, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)",
                [],
                "INSERT INTO video_segment_metrics VALUES (?,?,?,?,?,?,?,?)",
            )

            req = MarketingRequest(
                case_id="synth_01",
                campaign_id="campaign_99",
                question="Allocate $100 with a 7-day churn limit <= 8%. A test requires $20 per arm plus a $5 setup fee.",
                as_of="2026-05-03",
                decision_deadline="2026-05-12",
                budget_usd=100.0,
                objective="cost_per_outcome",
                success_event="widget_signup",
                secondary_metric="churn_rate",
                secondary_operator="<=",
                secondary_limit_pct=8.0,
            )

            with EvidenceToolkit(ds) as tk:
                bundle = tk.retrieve_case_evidence(req)
                cands, rules = evaluate_candidates(bundle)
                allocs, unalloc = compute_recommended_allocations(bundle, cands, rules)
                hint = compute_test_feasibility_hint(req, unalloc, cands)

            # ad_x in sc_a: signed 12 outcomes (not 20), active cap 50 (not future 99), churn 5% <= 8%
            # ad_y in sc_a: pending secondary -> blocked; sc_b: ineligible -> blocked
            self.assertEqual(len(allocs), 1)
            self.assertEqual(allocs[0].ad_variant_id, "ad_x")
            self.assertEqual(allocs[0].scope.scope_id, "sc_a")
            self.assertEqual(allocs[0].allocation_usd, 50)
            self.assertEqual(unalloc, 50)
            self.assertIsNotNone(hint)
            self.assertEqual(hint["estimated_cost_usd"], 45.0)
            self.assertTrue(hint["fits_budget"])
            self.assertIsNone(hint["fits_deadline"])

    def test_error_classifiers_and_rate_limiter(self) -> None:
        """Verify daily quota vs transient error classifiers and RPM/TPM limiter sliding window."""
        self.assertTrue(_is_daily_quota_error("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel"))
        self.assertFalse(_is_daily_quota_error("429 RESOURCE_EXHAUSTED GenerateRequestsPerMinutePerProject"))
        self.assertTrue(_is_transient_error("503 Service Unavailable"))
        self.assertTrue(_is_transient_error("429 Too Many Requests"))

        limiter = GlobalRateLimiter(rpm_limit=2, tpm_limit=5000)
        limiter.acquire(1000)
        limiter.record_actual_tokens(1000, 1200)
        limiter.acquire(1000)
        self.assertEqual(len(limiter._call_times), 2)
        capped_limiter = GlobalRateLimiter(rpm_limit=15, tpm_limit=250_000)
        self.assertEqual(capped_limiter.rpm_limit, 10)
        self.assertEqual(capped_limiter.tpm_limit, 200_000)

    def test_daily_call_budget_counts_prior_usage_and_stops_before_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            traces = Path(tmp)
            traces.mkdir(exist_ok=True)
            timestamp = datetime.now(timezone.utc).isoformat()
            usage = traces / "usage_log.jsonl"
            usage.write_text(
                json.dumps(
                    {
                        "timestamp": timestamp,
                        "provider": "google",
                        "status": "ok",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            budget = DailyCallBudget(traces, limit=2)
            budget.acquire()
            with self.assertRaises(DailyQuotaExhaustedError):
                budget.acquire()

    def test_rate_limiter_reconciles_recent_calls_across_run_scopes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            traces = Path(tmp)
            scope = traces / "previous_run"
            scope.mkdir()
            usage = scope / "usage_log.jsonl"
            usage.write_text(
                json.dumps(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "provider": "google",
                        "total_tokens": 1200,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            limiter = GlobalRateLimiter(
                rpm_limit=10, tpm_limit=200_000, usage_history_dir=traces
            )
            self.assertEqual(len(limiter._call_times), 1)
            self.assertEqual(sum(tokens for _, tokens in limiter._token_events), 1200)

    def test_batch_results_match_individual_results_for_sample_cases(self) -> None:
        """One batched request and two isolated requests preserve deterministic decisions."""
        requests = [
            req
            for req in load_requests(REPO_ROOT / "dataset" / "sample_marketing_requests.csv")
            if req.case_id in {"case_01", "case_13"}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "code").mkdir()
            with patch.dict("os.environ", {"GEMINI_API_KEY": "dummy_test_key"}):
                batched_agent = CampaignAgent(repo_root=tmp_root, run_scope="batch")
                individual_agent = CampaignAgent(repo_root=tmp_root, run_scope="individual")

            def fake_response(**kwargs):
                prompt = kwargs["contents"]
                payload = _prompt_payload(prompt)
                is_batch = isinstance(payload.get("cases"), list)
                case_payloads = payload["cases"] if is_batch else [payload]
                results = []
                for case_payload in case_payloads:
                    case_id = case_payload["request"]["case_id"]
                    allocations = case_payload["deterministic_optimal_rollout"][
                        "allocations"
                    ]
                    parsed_allocations = [
                        GeminiAllocation(
                            ad_variant_id=allocation["ad_variant_id"],
                            scope=GeminiScopeRef(
                                scope_id=allocation["scope"]["scope_id"]
                            ),
                            allocation_usd=allocation["allocation_usd"],
                        )
                        for allocation in allocations
                    ]
                    if is_batch:
                        results.append(
                            BatchedCaseReasoningOutput(
                                case_id=case_id,
                                allocations=parsed_allocations,
                                rationale="Follow the independently computed evidence-based baseline.",
                            )
                        )
                    else:
                        results.append(
                            AgentReasoningOutput(
                                allocations=parsed_allocations,
                                rationale="Follow the independently computed evidence-based baseline.",
                            )
                        )
                parsed = (
                    BatchReasoningResponse(results=results)
                    if is_batch
                    else results[0]
                )
                return SimpleNamespace(
                    parsed=parsed,
                    text=parsed.model_dump_json(),
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=1000,
                        candidates_token_count=150,
                        total_token_count=1150,
                    ),
                )

            with (
                patch.object(
                    batched_agent.client.models,
                    "generate_content",
                    side_effect=fake_response,
                ) as batch_call,
                patch.object(
                    individual_agent.client.models,
                    "generate_content",
                    side_effect=fake_response,
                ) as single_call,
                patch.object(
                    batched_agent.media_inspector,
                    "inspect_case_media",
                    return_value=({}, {"cache_hits": 0, "api_calls": 0}),
                ),
                patch.object(
                    individual_agent.media_inspector,
                    "inspect_case_media",
                    return_value=({}, {"cache_hits": 0, "api_calls": 0}),
                ),
                EvidenceToolkit(REPO_ROOT / "dataset") as toolkit,
            ):
                batch_traces = batched_agent.process_batch(requests, toolkit)
                individual_traces = [
                    individual_agent.process_request(req, toolkit)
                    for req in requests
                ]

            self.assertEqual(batch_call.call_count, 1)
            self.assertEqual(single_call.call_count, 2)
            for batch_trace, individual_trace in zip(batch_traces, individual_traces):
                self.assertEqual(
                    json.loads(batch_trace["csv_row"]["allocations_json"]),
                    json.loads(individual_trace["csv_row"]["allocations_json"]),
                )
                self.assertEqual(
                    batch_trace["csv_row"]["unallocated_budget_usd"],
                    individual_trace["csv_row"]["unallocated_budget_usd"],
                )
                self.assertEqual(
                    json.loads(batch_trace["csv_row"]["decision_metrics_json"]),
                    json.loads(individual_trace["csv_row"]["decision_metrics_json"]),
                )

    def test_batch_retries_only_invalid_case_and_checkpoints_success(self) -> None:
        """A valid peer is checkpointed; a contaminated case alone is retried."""
        requests = [
            req
            for req in load_requests(REPO_ROOT / "dataset" / "sample_marketing_requests.csv")
            if req.case_id in {"case_01", "case_13"}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            (tmp_root / "code").mkdir()
            with patch.dict("os.environ", {"GEMINI_API_KEY": "dummy_test_key"}):
                agent = CampaignAgent(repo_root=tmp_root, run_scope="batch_retry")

            api_calls = {"batch": 0, "individual": 0}

            def fake_response(**kwargs):
                prompt = kwargs["contents"]
                payload = _prompt_payload(prompt)
                is_batch = isinstance(payload.get("cases"), list)
                if is_batch:
                    api_calls["batch"] += 1
                    case_payloads = payload["cases"]
                else:
                    api_calls["individual"] += 1
                    case_payloads = [payload]

                responses = []
                for index, case_payload in enumerate(case_payloads):
                    case_id = case_payload["request"]["case_id"]
                    allocations = case_payload["deterministic_optimal_rollout"][
                        "allocations"
                    ]
                    if is_batch and index == 1:
                        allocations = [
                            {
                                "ad_variant_id": "unrelated_ad",
                                "scope": {"scope_id": "unrelated_scope"},
                                "allocation_usd": 1,
                            }
                        ]
                    parsed_allocations = [
                        GeminiAllocation(
                            ad_variant_id=allocation["ad_variant_id"],
                            scope=GeminiScopeRef(
                                scope_id=allocation["scope"]["scope_id"]
                            ),
                            allocation_usd=allocation["allocation_usd"],
                        )
                        for allocation in allocations
                    ]
                    if is_batch:
                        responses.append(
                            BatchedCaseReasoningOutput(
                                case_id=case_id,
                                allocations=parsed_allocations,
                                evidence_refs=(
                                    [
                                        GeminiEvidenceRef(
                                            source_id="case_01",
                                            detail="Deliberately borrowed from another case.",
                                        )
                                    ]
                                    if is_batch and index == 1
                                    else []
                                ),
                                rationale="Use this case's evidence only.",
                            )
                        )
                    else:
                        responses.append(
                            AgentReasoningOutput(
                                allocations=parsed_allocations,
                                rationale="Use this case's evidence only.",
                            )
                        )
                parsed = (
                    BatchReasoningResponse(results=responses)
                    if is_batch
                    else responses[0]
                )
                return SimpleNamespace(
                    parsed=parsed,
                    text=parsed.model_dump_json(),
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=1000,
                        candidates_token_count=150,
                        total_token_count=1150,
                    ),
                )

            with (
                patch.object(
                    agent.client.models, "generate_content", side_effect=fake_response
                ),
                patch.object(
                    agent.media_inspector,
                    "inspect_case_media",
                    return_value=({}, {"cache_hits": 0, "api_calls": 0}),
                ),
                EvidenceToolkit(REPO_ROOT / "dataset") as toolkit,
            ):
                traces = agent.process_batch(requests, toolkit)
                self.assertEqual(api_calls, {"batch": 1, "individual": 1})
                self.assertTrue((agent.traces_dir / "case_01.json").exists())
                case_13 = next(
                    trace for trace in traces if trace["request"]["case_id"] == "case_13"
                )
                self.assertTrue(
                    any(
                        "Evidence source case_01 is outside case_13" in note
                        for note in case_13["validation_notes"]
                    )
                )
                resumed = agent.process_batch(requests, toolkit)

            self.assertTrue(all(trace["resumed_from_checkpoint"] for trace in resumed))
            self.assertEqual(api_calls, {"batch": 1, "individual": 1})
            self.assertEqual(
                {trace["request"]["case_id"] for trace in traces},
                {req.case_id for req in requests},
            )

    def test_mocked_agent_retries_constraint_regen_and_checkpoint(self) -> None:
        """Verify mocked Gemini retries on 503, regenerates on constraint error, and checkpoints."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # Copy only the needed subset of dataset or point toolkit to real dataset while writing traces to tmp
            (tmp_root / "code").mkdir()
            with patch.dict("os.environ", {"GEMINI_API_KEY": "dummy_test_key"}):
                agent = CampaignAgent(repo_root=tmp_root, run_scope="unit_test", rpm_limit=60)

            # Force media inspector to skip real API calls by pre-populating cache or mocking
            req = MarketingRequest(
                case_id="case_01",
                campaign_id="campaign_03",
                question="Select eligible Boston and Seattle ads.",
                as_of="2026-06-05",
                decision_deadline="2026-06-07",
                budget_usd=180.0,
                objective="cost_per_outcome",
                success_event="first_fulfilled_attributed_app_order",
                secondary_metric="seven_day_uninstall_rate",
                secondary_operator="<=",
                secondary_limit_pct=10.0,
            )

            invalid_out = AgentReasoningOutput(
                allocations=[GeminiAllocation(ad_variant_id="ad_13", scope=GeminiScopeRef(scope_id="scope_110"), allocation_usd=50)],  # fails 12% > 10%
                evidence_refs=[GeminiEvidenceRef(source_id="case_01", detail="Test")],
                rationale="Invalid allocation attempt.",
            )
            valid_out = AgentReasoningOutput(
                allocations=[
                    GeminiAllocation(ad_variant_id="ad_12", scope=GeminiScopeRef(scope_id="scope_110"), allocation_usd=55),
                    GeminiAllocation(ad_variant_id="ad_13", scope=GeminiScopeRef(scope_id="scope_29"), allocation_usd=110),
                ],
                evidence_refs=[GeminiEvidenceRef(source_id="case_01", detail="Test")],
                rationale="Valid allocation after feedback.",
            )

            calls = {"n": 0}

            def fake_generate_content(**kwargs):
                self.assertEqual(kwargs["model"], "gemini-3.5-flash-lite")
                calls["n"] += 1
                if calls["n"] == 1:
                    raise RuntimeError("503 Service Unavailable")
                if calls["n"] == 2:
                    return SimpleNamespace(
                        parsed=invalid_out,
                        text=invalid_out.model_dump_json(),
                        usage_metadata=SimpleNamespace(prompt_token_count=500, candidates_token_count=100, total_token_count=600),
                    )
                return SimpleNamespace(
                    parsed=valid_out,
                    text=valid_out.model_dump_json(),
                    usage_metadata=SimpleNamespace(prompt_token_count=600, candidates_token_count=120, total_token_count=720),
                )

            with (
                patch.object(agent.client.models, "generate_content", side_effect=fake_generate_content),
                patch("agent.time.sleep", return_value=None),
                EvidenceToolkit(REPO_ROOT / "dataset") as tk,
            ):
                trace1 = agent.process_request(req, tk, use_checkpoint=True)
                self.assertEqual(trace1["status"], "ok")
                self.assertFalse(trace1["resumed_from_checkpoint"])
                self.assertEqual(calls["n"], 3)
                self.assertEqual(trace1["plan"]["unallocated_budget_usd"], 15)

                # Second call must resume from checkpoint with 0 extra API calls
                trace2 = agent.process_request(req, tk, use_checkpoint=True)
                self.assertTrue(trace2["resumed_from_checkpoint"])
                self.assertEqual(calls["n"], 3)

                # Daily quota error must halt immediately without retrying
                with patch.object(
                    agent.client.models,
                    "generate_content",
                    side_effect=RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel"),
                ):
                    with self.assertRaises(DailyQuotaExhaustedError):
                        agent.process_request(req, tk, use_checkpoint=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
