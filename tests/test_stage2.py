"""Stage 2 unit and sample-validation tests for schemas.py, tools.py, and metrics.py."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from metrics import (
    compute_recommended_allocations,
    evaluate_ab_comparison_arms,
    evaluate_candidates,
    validate_plan_constraints,
)
from schemas import CampaignPlan, EvidenceRef
from tools import EvidenceToolkit, load_requests


class TestStage2EvidenceAndMetrics(unittest.TestCase):
    """Verify SQLite cutoff retrieval, metric calculations, and sample outputs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.toolkit = EvidenceToolkit(REPO_ROOT / "dataset")
        cls.sample_requests = load_requests(REPO_ROOT / "dataset" / "sample_marketing_requests.csv")
        cls.scored_requests = load_requests(REPO_ROOT / "dataset" / "marketing_requests.csv")
        with (REPO_ROOT / "dataset" / "sample_output.csv").open("r", encoding="utf-8", newline="") as f:
            cls.sample_expected = {row["case_id"]: row for row in csv.DictReader(f)}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.toolkit.close()

    def test_all_37_sample_allocations_and_metrics(self) -> None:
        """All 37 sample requests must match expected allocations, unallocated budget, and metrics."""
        for req in self.sample_requests:
            with self.subTest(case_id=req.case_id):
                bundle = self.toolkit.retrieve_case_evidence(req)
                self.assertIsNotNone(bundle.brief, f"Missing brief for {req.campaign_id}")
                candidates, rules = evaluate_candidates(bundle)
                allocs, unalloc = compute_recommended_allocations(bundle, candidates, rules)
                errors = validate_plan_constraints(bundle, candidates, allocs, unalloc)
                self.assertEqual(errors, [], f"Constraint errors for {req.case_id}: {errors}")

                expected = self.sample_expected[req.case_id]
                exp_allocs = json.loads(expected["allocations_json"])
                got_allocs = [a.model_dump() for a in allocs]

                exp_map = {
                    (x["ad_variant_id"], x["scope"]["scope_id"]): float(x["allocation_usd"])
                    for x in exp_allocs
                }
                got_map = {
                    (x["ad_variant_id"], x["scope"]["scope_id"]): float(x["allocation_usd"])
                    for x in got_allocs
                }
                self.assertEqual(got_map, exp_map, f"Allocation mismatch for {req.case_id}")
                self.assertAlmostEqual(
                    float(unalloc),
                    float(expected["unallocated_budget_usd"]),
                    places=2,
                    msg=f"Unallocated mismatch for {req.case_id}",
                )

                exp_dms = json.loads(expected["decision_metrics_json"])
                got_dm_map = {
                    (c.decision_metric.ad_variant_id, c.decision_metric.scope.scope_id): c.decision_metric
                    for c in candidates
                }
                for exp_dm in exp_dms:
                    key = (exp_dm["ad_variant_id"], exp_dm["scope"]["scope_id"])
                    self.assertIn(key, got_dm_map, f"Missing metric entry {key} in {req.case_id}")
                    got_dm = got_dm_map[key]
                    self.assertEqual(got_dm.primary.status, exp_dm["primary"]["status"])
                    if exp_dm["primary"]["value"] is None:
                        self.assertIsNone(got_dm.primary.value)
                    else:
                        self.assertAlmostEqual(
                            float(got_dm.primary.value), float(exp_dm["primary"]["value"]), places=2
                        )
                    self.assertEqual(got_dm.secondary.status, exp_dm["secondary"]["status"])
                    self.assertEqual(got_dm.secondary.meets_limit, exp_dm["secondary"]["meets_limit"])
                    if exp_dm["secondary"]["value"] is None:
                        self.assertIsNone(got_dm.secondary.value)
                    else:
                        self.assertAlmostEqual(
                            float(got_dm.secondary.value), float(exp_dm["secondary"]["value"]), places=2
                        )

    def test_cutoff_enforcement_and_no_snapshot_double_counting(self) -> None:
        """Verify as_of strictly blocks future reports/effective limits and avoids summing snapshots."""
        req_59 = next(r for r in self.scored_requests if r.case_id == "case_59")
        bundle = self.toolkit.retrieve_case_evidence(req_59)
        self.assertLessEqual(req_59.as_of, "2026-07-24")
        for d in bundle.deliveries:
            self.assertLessEqual(d.delivery_date, req_59.as_of)
            if d.primary_outcome:
                self.assertLessEqual(d.primary_outcome.reported_on, req_59.as_of)
            if d.secondary_report:
                self.assertLessEqual(d.secondary_report.reported_on, req_59.as_of)
            for s in d.video_segments:
                self.assertLessEqual(s.reported_on, req_59.as_of)

        active_ids = {lim.limit_id for lim in bundle.active_ad_limits}
        self.assertIn("ad-limit_737", active_ids)
        self.assertNotIn("ad-limit_738", active_ids)

        candidates, rules = evaluate_candidates(bundle)
        self.assertTrue(rules.full_budget_reservation)
        c_101 = next(c for c in candidates if c.ad_variant_id == "ad_101" and c.scope_id == "scope_340")
        self.assertEqual(c_101.signed_unit_value_usd, 9.20)
        self.assertEqual(c_101.projected_outcomes, 21)
        self.assertAlmostEqual(c_101.projected_net_value_usd, 46.65, places=2)

    def test_explicit_delivery_reference_and_ab_pooling(self) -> None:
        """Verify explicit delivery_XXXX retrieval, A/B arm math, and multi-delivery arm pooling."""
        req_46 = next(r for r in self.scored_requests if r.case_id == "case_46")
        bundle_46 = self.toolkit.retrieve_case_evidence(req_46)
        all_dids = {d.delivery_id for d in bundle_46.deliveries} | {
            d.delivery_id for d in bundle_46.referenced_deliveries
        }
        self.assertIn("delivery_1963", all_dids)

        # Case 01 A/B comparison evaluation
        req_01 = next(r for r in self.sample_requests if r.case_id == "case_01")
        bundle_01 = self.toolkit.retrieve_case_evidence(req_01)
        ab_summaries = evaluate_ab_comparison_arms(bundle_01)
        self.assertEqual(len(ab_summaries), 1)
        self.assertEqual(ab_summaries[0]["comparison_id"], "ab-test_01")
        self.assertEqual(ab_summaries[0]["arms"][0]["cost_per_outcome_usd"], 6.0)
        self.assertEqual(ab_summaries[0]["arms"][0]["secondary_rate_pct"], 12.0)
        self.assertFalse(ab_summaries[0]["arms"][0]["secondary_meets_limit"])
        self.assertEqual(ab_summaries[0]["arms"][1]["cost_per_outcome_usd"], 9.0)
        self.assertEqual(ab_summaries[0]["arms"][1]["secondary_rate_pct"], 4.0)
        self.assertTrue(ab_summaries[0]["arms"][1]["secondary_meets_limit"])

        # Multi-delivery A/B arm pooling (ab-test_107)
        comps = self.toolkit.get_ab_comparisons(
            [], ["ab-test_107"], "2026-04-01", "cost_per_outcome", "seven_day_uninstall_rate"
        )
        self.assertEqual(len(comps), 1)
        arm2 = next(a for a in comps[0].arms if a.arm_id == "arm_02")
        self.assertEqual(sorted(arm2.delivery_ids), ["delivery_574", "delivery_575"])

    def test_operational_export_published_fallback_zero_outcomes_and_dual_checks(self) -> None:
        """Verify operational export separation, pending-reconciliation fallback, confirmed 0, and dual audit checks."""
        # Operational dashboard export must not override signed reconciliation (case_164)
        req_164 = next(r for r in self.scored_requests if r.case_id == "case_164")
        bundle_164 = self.toolkit.retrieve_case_evidence(req_164)
        d923 = next(d for d in bundle_164.deliveries if d.delivery_id == "delivery_923")
        self.assertIsNotNone(d923.primary_outcome)
        self.assertNotIn("Operational dashboard export", d923.primary_outcome.measurement_definition or "")

        # Latest published snapshot fallback when reconciliation is pending (case_189)
        req_189 = next(r for r in self.scored_requests if r.case_id == "case_189")
        bundle_189 = self.toolkit.retrieve_case_evidence(req_189)
        d947 = next(d for d in bundle_189.deliveries if d.delivery_id == "delivery_947")
        self.assertIsNotNone(d947.secondary_report)
        self.assertEqual(d947.secondary_report.numerator, 85)
        self.assertEqual(d947.secondary_report.denominator, 98)

        # Confirmed zero outcomes (case_55, ad_46, scope_338) -> qualifying_outcomes=0, primary.value=None, status=unavailable
        req_55 = next(r for r in self.scored_requests if r.case_id == "case_55")
        bundle_55 = self.toolkit.retrieve_case_evidence(req_55)
        cands_55, _ = evaluate_candidates(bundle_55)
        c_zero = next(c for c in cands_55 if c.ad_variant_id == "ad_46" and c.scope_id == "scope_338")
        self.assertEqual(c_zero.qualifying_outcomes, 0)
        self.assertIsNone(c_zero.decision_metric.primary.value)
        self.assertEqual(c_zero.decision_metric.primary.status, "unavailable")
        self.assertFalse(c_zero.is_fundable)

        # Separate live-mode misrouting check loaded alongside primary secondary metric (case_429)
        req_429 = next(r for r in self.scored_requests if r.case_id == "case_429")
        bundle_429 = self.toolkit.retrieve_case_evidence(req_429)
        d1148 = next(d for d in bundle_429.deliveries if d.delivery_id == "delivery_1148")
        self.assertIn("live_mode_misrouting_rate", d1148.all_secondary_reports)
        self.assertIn("first_attempt_assigned_test_link_share", d1148.all_secondary_reports)

    def test_all_500_scored_cases_deterministic_pipeline(self) -> None:
        """Smoke & constraint check across all 500 scored requests (no LLM calls)."""
        self.assertEqual(len(self.scored_requests), 500)
        for req in self.scored_requests:
            bundle = self.toolkit.retrieve_case_evidence(req)
            self.assertIsNotNone(bundle.brief, f"Missing brief for {req.case_id}")
            candidates, rules = evaluate_candidates(bundle)
            allocs, unalloc = compute_recommended_allocations(bundle, candidates, rules)
            errors = validate_plan_constraints(bundle, candidates, allocs, unalloc)
            self.assertEqual(errors, [], f"Constraint errors for {req.case_id}: {errors}")

            plan = CampaignPlan(
                case_id=req.case_id,
                allocations=allocs,
                unallocated_budget_usd=unalloc,
                decision_metrics=[c.decision_metric for c in candidates],
                evidence_refs=[EvidenceRef(source_id=req.case_id, detail="Budget and cutoff")],
                rationale="Deterministic verification check.",
            )
            row = plan.to_csv_dict()
            for col in [
                "allocations_json",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
            ]:
                parsed = json.loads(row[col])
                self.assertIsInstance(parsed, list)


if __name__ == "__main__":
    unittest.main(verbosity=2)
