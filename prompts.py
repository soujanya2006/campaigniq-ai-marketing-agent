"""Compact prompts and evidence-formatting helpers for Gemini reasoning and media inspection."""

from __future__ import annotations

import json
from typing import Any, Optional

from metrics import ParsedRequestRules
from schemas import Allocation, CandidateEvaluation, CaseEvidenceBundle


CREATIVE_IMAGE_PROMPT = """Inspect this advertisement image objectively for a marketing analyst.
Describe concisely in plain text (3-5 bullet points):
1. Main subject/product shown (including exact item counts if relevant, e.g., 1 cup vs 2 cups, crop/framing).
2. Any visible on-screen text, headline, offer badge, or call-to-action cue.
3. Setting, background, or visual style (e.g., studio still, phone screen, lifestyle scene).
Report ONLY what is clearly visible. Do not invent unseen details or performance numbers."""

CREATIVE_VIDEO_PROMPT = """Inspect this advertisement video objectively for a marketing analyst.
Provide a concise chronological breakdown (4-7 bullet points) using MM:SS-MM:SS timestamps from 00:00:
1. Opening scene (00:00-00:03) and hook.
2. Key scene transitions, product/demo shots, UI/phone screens, and on-screen text with timestamps.
3. Call-to-action visual or spoken cue and ending frame.
4. Brief note on audio/voiceover if clearly audible (or state 'no clear speech/audio observed').
Report ONLY what is directly observed in the video. Do not invent timestamps or unseen details."""

PLANNER_SYSTEM_PROMPT = """You are an evidence-based marketing agency AI strategist.
Given a client marketing request and deterministically verified SQLite evidence up to the `as_of` cutoff, produce a structured JSON campaign plan (`AgentReasoningOutput`) that satisfies EVERY rule below:

1. EVIDENCE & CUTOFF STRICTNESS:
   - Rely ONLY on the supplied evidence available on or before `as_of`. Never assume future results.
   - Distinguish confirmed zero outcomes (`0`) from pending or missing reports (`null`). Never treat pending reports as passing or failing the secondary limit.
   - Cite actual `source_id` values (`case_XX`, `scope_XX`, `ad_XX`, `ad-limit_XX`, `delivery_XX`, `outcome-report_XX`, `secondary-report_XX`, `ab-test_XX`, `video-segment_XX`) in `evidence_refs`.

2. BUDGET, ELIGIBILITY & CONSTRAINTS:
   - Never allocate budget to an ineligible scope, peer scope, zero-cap scope/ad, or an ad that failed or is pending on the secondary limit.
   - Respect `budget_usd`, scope `max_spend_usd`, active `ad_limits`, and request-specific constraints (e.g. minimum confirmed outcomes, full-budget reservations).
   - `unallocated_budget_usd` MUST equal `budget_usd - sum(allocations)` (do NOT subtract proposed test costs from `unallocated_budget_usd`).

3. CREATIVE RECOMMENDATIONS (`creative_recommendations`):
   - Populate ONLY when the request asks for creative insights/edits/new briefs, or when creative observations (copy, CTA, image detail, video segment/timestamp) directly affect the recommendation. Otherwise return `[]`.
   - Cite the exact `ad_variant_id` (or `null` for a brand-new creative), `element`, `proposed_change`, and when applicable `reference` (e.g. `"00:03–00:04"` or exact copy/image detail), `reason`, and `source_id`.
   - CRITICAL: Whenever `source_id` is a `video-segment_XX` record, `reference` MUST match that exact segment's `timestamp_range` from `video_segment_metrics` (never a different time range).
   - Use the exact timestamp string shown for that segment in `video_segment_metrics`; do not cite another segment's window or an approximate time.
   - Never fabricate timestamps, visual details, or audio details.

4. A/B COMPARISONS (`comparisons`):
   - Include `status: "analyzed"` ONLY for completed `ab_tests` in the evidence (`comparison_id`, exact `arms`, `varied`, `held_fixed`, and `finding` reporting primary & secondary metrics for each arm, counts where helpful, and whether a single element was isolated or multiple elements changed).
   - For an analyzed comparison, `arms` MUST contain the exact `arm_id` values supplied for that `comparison_id`, with no descriptive labels or added text.
   - Include `status: "proposed"` when the request asks for a follow-up/future test or when additional evidence is needed to unlock blocked/uncertain spend (`comparison_id: null`, short descriptive `arms`, `varied`, `held_fixed`, `decision_rule` specifying both primary and secondary metrics).
   - CRITICAL: When `test_feasibility_hint` is `null` (the request did NOT provide test prices), you MUST set `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` to `null`. Only populate `estimated_cost_usd`, `available_for_test_usd`, and `fits_budget` when `test_feasibility_hint` is present, and set `fits_deadline` ONLY when `test_feasibility_hint.fits_deadline` is non-null.
   - If neither analyzed nor proposed comparisons are relevant or requested, return `[]`.

5. RATIONALE (`rationale`):
   - Write 2-4 crisp, specific sentences answering the client's exact question, citing the winning/blocked ads, metrics, pending report settle dates vs `decision_deadline` for eligible scopes, and any requested calculations or follow-up actions."""


BATCH_PLANNER_SYSTEM_PROMPT = (
    PLANNER_SYSTEM_PROMPT
    + """

6. MULTI-CASE BATCH ISOLATION (CRITICAL):
   - You will receive an array `cases` containing 2 to 5 completely independent marketing requests.
   - Treat every case inside `cases` as strictly isolated: NEVER mix or copy `case_id`, `as_of`, `scope_id`, `ad_id`, `delivery_id`, `source_id`, metrics, or budgets across different cases.
   - Return `results` with EXACTLY one entry for each input `case_id`, preserving every `case_id` verbatim."""
)


def _compact_delivery_summary(bundle: CaseEvidenceBundle) -> list[dict[str, Any]]:
    """Build compact summary of extra/referenced deliveries or funnel metrics if needed."""
    items = []
    for d in bundle.referenced_deliveries:
        items.append(
            {
                "delivery_id": d.delivery_id,
                "scope_id": d.scope_id,
                "ad_id": d.ad_id,
                "delivery_date": d.delivery_date,
                "spend_usd": d.spend_usd,
                "impressions": d.impressions,
                "clicks": d.clicks,
                "primary_outcome": d.primary_outcome.model_dump() if d.primary_outcome else None,
                "secondary_report": d.secondary_report.model_dump() if d.secondary_report else None,
                "ad_copy": d.ad.ad_copy if d.ad else None,
                "ad_source": d.ad.ad_source if d.ad else None,
            }
        )
    return items


def build_case_payload_dict(
    bundle: CaseEvidenceBundle,
    candidates: list[CandidateEvaluation],
    rules: ParsedRequestRules,
    baseline_allocations: list[Allocation],
    baseline_unallocated: float,
    ab_summaries: list[dict[str, Any]],
    creative_notes: dict[str, str],
    test_hint: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build a compact, self-contained evidence dictionary for one marketing request."""
    req = bundle.request

    scopes_data = [
        {
            "scope_id": s.scope_id,
            "region": s.region,
            "country": s.country,
            "audience": s.audience,
            "platform": s.platform,
            "channel": s.channel,
            "os": s.os,
            "language": s.language,
            "eligible": bool(s.eligible == 1),
            "max_spend_usd": s.max_spend_usd,
        }
        for s in bundle.scopes
    ]

    candidate_rows = []
    seen_ads: dict[str, dict[str, Any]] = {}
    video_segments_data: list[dict[str, Any]] = []

    deliv_map = {d.delivery_id: d for d in bundle.deliveries}
    for d in bundle.deliveries:
        if d.ad and d.ad.ad_id not in seen_ads:
            seen_ads[d.ad.ad_id] = {
                "ad_id": d.ad.ad_id,
                "ad_source": d.ad.ad_source,
                "brand": d.ad.brand,
                "ad_copy": d.ad.ad_copy,
                "cta": d.ad.cta,
                "media_path": d.ad.media_path,
                "media_observation": creative_notes.get(d.ad.ad_id),
            }
        for seg in d.video_segments:
            rate = (
                round((seg.cta_clicks * 100.0) / seg.playbacks_at_start, 2)
                if (seg.cta_clicks is not None and seg.playbacks_at_start > 0)
                else None
            )
            video_segments_data.append(
                {
                    "segment_report_id": seg.segment_report_id,
                    "delivery_id": seg.delivery_id,
                    "ad_id": d.ad_id,
                    "timestamp_range": seg.timestamp_range,
                    "playbacks_at_start": seg.playbacks_at_start,
                    "playbacks_at_end": seg.playbacks_at_end,
                    "cta_clicks": seg.cta_clicks,
                    "cta_clicks_per_100_starts": rate,
                }
            )

    for p in bundle.peer_ads:
        if p.ad_id not in seen_ads:
            seen_ads[p.ad_id] = {
                "ad_id": p.ad_id,
                "ad_source": p.ad_source,
                "brand": p.brand,
                "ad_copy": p.ad_copy,
                "cta": p.cta,
                "media_path": p.media_path,
                "media_observation": creative_notes.get(p.ad_id),
            }

    for c in candidates:
        d_details = []
        for did in c.delivery_ids:
            d = deliv_map.get(did)
            if d:
                d_details.append(
                    {
                        "delivery_id": d.delivery_id,
                        "date": d.delivery_date,
                        "impressions": d.impressions,
                        "clicks": d.clicks,
                        "spend_usd": d.spend_usd,
                        "funnels": [
                            {"report_id": f.report_id, "event": f.event, "count": f.count, "def": f.measurement_definition}
                            for f in d.funnel_reports
                        ],
                        "operational_outcomes": [
                            {"report_id": o.report_id, "count": o.count, "reported_on": o.reported_on, "def": o.measurement_definition}
                            for o in d.operational_outcomes
                        ],
                        "other_secondary_checks": {
                            k: {"report_id": v.report_id, "num": v.numerator, "den": v.denominator, "reported_on": v.reported_on}
                            for k, v in d.all_secondary_reports.items()
                            if k != req.secondary_metric
                        },
                    }
                )
        candidate_rows.append(
            {
                "ad_variant_id": c.ad_variant_id,
                "scope_id": c.scope_id,
                "region": c.scope_region,
                "scope_eligible": c.scope_eligible,
                "spend_usd": c.spend_usd,
                "qualifying_outcomes": c.qualifying_outcomes,
                "primary": c.decision_metric.primary.model_dump(),
                "secondary": c.decision_metric.secondary.model_dump(),
                "secondary_counts": (
                    f"{c.secondary_numerator}/{c.secondary_denominator} over {c.secondary_window_days}d"
                    if c.secondary_numerator is not None and c.secondary_denominator is not None
                    else (f"pending (expected {c.secondary_settles_on})" if c.secondary_settles_on else "unavailable")
                ),
                "effective_cap_usd": c.effective_cap_usd,
                "ad_limit_id": c.ad_limit_id,
                "signed_unit_value_usd": c.signed_unit_value_usd,
                "projected_outcomes": c.projected_outcomes,
                "projected_net_value_usd": c.projected_net_value_usd,
                "is_fundable": c.is_fundable,
                "ineligible_reasons": c.ineligible_reasons,
                "outcome_report_ids": c.outcome_report_ids,
                "secondary_report_ids": c.secondary_report_ids,
                "deliveries": d_details,
            }
        )

    return {
        "request": {
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "as_of": req.as_of,
            "decision_deadline": req.decision_deadline,
            "budget_usd": req.budget_usd,
            "objective": req.objective,
            "success_event": req.success_event,
            "outcome_value_usd": req.outcome_value_usd,
            "incentive_cost_usd": req.incentive_cost_usd,
            "secondary_metric": req.secondary_metric,
            "secondary_operator": req.secondary_operator,
            "secondary_limit_pct": req.secondary_limit_pct,
            "question": req.question,
        },
        "campaign_brief": {
            "title": bundle.brief.title if bundle.brief else None,
            "text": bundle.brief.content if bundle.brief else None,
        },
        "scopes": scopes_data,
        "active_ad_limits": [l.model_dump() for l in bundle.active_ad_limits],
        "future_effective_ad_limits": [l.model_dump() for l in bundle.inactive_ad_limits],
        "candidates_computed_in_python": candidate_rows,
        "deterministic_optimal_rollout": {
            "allocations": [a.model_dump() for a in baseline_allocations],
            "unallocated_budget_usd": baseline_unallocated,
            "parsed_rules": {
                "min_confirmed_outcomes": rules.min_confirmed_outcomes,
                "full_budget_reservation": rules.full_budget_reservation,
                "require_zero_live_misroutes": rules.require_zero_live_misroutes,
            },
        },
        "ab_comparisons_available_by_cutoff": ab_summaries,
        "video_segment_metrics": video_segments_data,
        "ads_and_creative_observations": list(seen_ads.values()),
        "explicitly_referenced_deliveries": _compact_delivery_summary(bundle),
        "test_feasibility_hint": test_hint,
    }


def build_case_prompt(
    bundle: CaseEvidenceBundle,
    candidates: list[CandidateEvaluation],
    rules: ParsedRequestRules,
    baseline_allocations: list[Allocation],
    baseline_unallocated: float,
    ab_summaries: list[dict[str, Any]],
    creative_notes: dict[str, str],
    test_hint: Optional[dict[str, Any]] = None,
) -> str:
    """Serialize all compact verified evidence for one marketing request into a prompt."""
    payload = build_case_payload_dict(
        bundle=bundle,
        candidates=candidates,
        rules=rules,
        baseline_allocations=baseline_allocations,
        baseline_unallocated=baseline_unallocated,
        ab_summaries=ab_summaries,
        creative_notes=creative_notes,
        test_hint=test_hint,
    )
    return (
        "Analyze the verified marketing evidence below and return the structured JSON response.\n"
        "Use the pre-computed Python metrics and allocations unless a subtle qualitative constraint requires leaving spend unallocated.\n\n"
        + json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    )


def build_batch_prompt(case_payloads: list[dict[str, Any]]) -> str:
    """Serialize multiple isolated case payloads into one multi-case prompt."""
    return (
        f"Analyze the {len(case_payloads)} independent marketing cases below. "
        "Keep every case's evidence, cutoff, IDs, metrics, and constraints strictly isolated.\n"
        "Return one entry in `results` for each input `case_id`.\n\n"
        + json.dumps({"cases": case_payloads}, separators=(",", ":"), ensure_ascii=False)
    )
