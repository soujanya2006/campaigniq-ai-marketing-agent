"""Deterministic metric calculations, constraint checks, and budget allocation solver."""

from __future__ import annotations

from datetime import date, timedelta
import math
import re
from dataclasses import dataclass, field
from typing import Optional

from schemas import (
    AdLimit,
    Allocation,
    CandidateEvaluation,
    CaseEvidenceBundle,
    CaseScope,
    DecisionMetricEntry,
    DeliveryEvidence,
    MarketingRequest,
    PrimaryMetricValue,
    ScopeRef,
    SecondaryMetricValue,
    normalize_number,
)


@dataclass
class ParsedRequestRules:
    """Structured constraints extracted deterministically from a MarketingRequest."""

    min_confirmed_outcomes: Optional[int] = None
    full_budget_reservation: bool = False
    require_zero_live_misroutes: bool = False
    signed_unit_values: dict[str, float] = field(default_factory=dict)


def parse_request_rules(
    request: MarketingRequest,
    active_ad_limits: list[AdLimit],
) -> ParsedRequestRules:
    """Extract request-specific numeric rules (e.g. outcome minimums, signed contributions)."""
    rules = ParsedRequestRules()
    q = request.question

    # 1. Minimum confirmed outcomes rule (e.g. "Require at least 9 confirmed outcomes...")
    m_min = re.search(
        r"(?:require\s+at\s+least|at\s+least|minimum(?:\s+of)?)\s+(\d+)\s+"
        r"(?:confirmed|qualifying|retained|verified)?\s*"
        r"(?:outcomes?|orders?|units?|downloads?|claims?|projects?|reviews?|households?|demos?|checkouts?|publishes?)",
        q,
        flags=re.IGNORECASE,
    )
    if m_min:
        rules.min_confirmed_outcomes = int(m_min.group(1))

    # 2. Full-budget reservation rule (e.g. "The reservations are full-budget alternatives.")
    if "reservations are full-budget alternatives" in q.lower():
        rules.full_budget_reservation = True

    # 3. Separate zero live-mode misroutes rule (e.g. "Require zero live-mode misroutes...")
    if "require zero live-mode misroutes" in q.lower():
        rules.require_zero_live_misroutes = True

    # 3. Signed contribution terms per ad
    # First check explicit per-ad dollar terms in question text:
    # e.g. "$22 per qualifying unit for ad_09 and $25 for ad_11"
    for match in re.finditer(
        r"\$(\d+(?:\.\d+)?)\s*(?:per\s+qualifying\s+\w+\s+)?for\s+(ad_\d+)",
        q,
        flags=re.IGNORECASE,
    ):
        rules.signed_unit_values[match.group(2)] = float(match.group(1))

    # Also check active ad_limits reasons:
    # e.g. "Contribution is $9.20 per qualifying order..."
    for lim in active_ad_limits:
        m_lim = re.search(
            r"contribution\s+(?:is\s+)?\$(\d+(?:\.\d+)?)",
            lim.reason,
            flags=re.IGNORECASE,
        )
        if m_lim and lim.ad_id not in rules.signed_unit_values:
            rules.signed_unit_values[lim.ad_id] = float(m_lim.group(1))

    return rules


def _active_limit_map(active_limits: list[AdLimit]) -> dict[tuple[str, str], AdLimit]:
    return {(lim.scope_id, lim.ad_id): lim for lim in active_limits}


def evaluate_candidates(bundle: CaseEvidenceBundle) -> tuple[list[CandidateEvaluation], ParsedRequestRules]:
    """Aggregate deliveries per (ad_id, scope_id) and compute exact primary/secondary metrics."""
    req = bundle.request
    rules = parse_request_rules(req, bundle.active_ad_limits)
    scope_by_id: dict[str, CaseScope] = {s.scope_id: s for s in bundle.scopes}
    limit_by_key = _active_limit_map(bundle.active_ad_limits)

    # Group deliveries by (ad_id, scope_id)
    grouped: dict[tuple[str, str], list[DeliveryEvidence]] = {}
    for d in bundle.deliveries:
        grouped.setdefault((d.ad_id, d.scope_id), []).append(d)

    evaluations: list[CandidateEvaluation] = []
    for (ad_id, scope_id), dels in sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        scope = scope_by_id.get(scope_id)
        if scope is None:
            continue

        spend_usd = round(sum(d.spend_usd for d in dels), 2)
        delivery_ids = [d.delivery_id for d in dels]
        outcome_report_ids: list[str] = []
        secondary_report_ids: list[str] = []

        # Aggregate qualifying outcomes across deliveries in this (ad_id, scope_id)
        outcome_missing = any(d.primary_outcome is None for d in dels)
        outcome_pending = any(
            d.primary_outcome is not None and d.primary_outcome.count is None for d in dels
        )
        if not outcome_missing:
            outcome_report_ids = [d.primary_outcome.report_id for d in dels if d.primary_outcome]

        if outcome_missing:
            qualifying_outcomes: Optional[int] = None
            outcome_status = "unavailable"
        elif outcome_pending:
            qualifying_outcomes = None
            outcome_status = "pending"
        else:
            qualifying_outcomes = sum(d.primary_outcome.count for d in dels if d.primary_outcome and d.primary_outcome.count is not None)
            outcome_status = "confirmed"

        # Aggregate secondary metric across deliveries from underlying numerator/denominator counts
        sec_missing = any(d.secondary_report is None for d in dels)
        sec_pending = any(
            d.secondary_report is not None and d.secondary_report.numerator is None for d in dels
        )
        sec_window_days: Optional[int] = None
        sec_settles_on: Optional[str] = None
        sec_num: Optional[int] = None
        sec_den: Optional[int] = None

        if not sec_missing:
            secondary_report_ids = [d.secondary_report.report_id for d in dels if d.secondary_report]
            sec_window_days = max(d.secondary_report.window_days for d in dels if d.secondary_report)
            settle_dates = [d.secondary_report.settles_on for d in dels if d.secondary_report and d.secondary_report.settles_on]
            sec_settles_on = max(settle_dates) if settle_dates else None

        if sec_missing:
            sec_status = "unavailable"
            sec_value = None
            meets_limit = None
        elif sec_pending:
            sec_status = "pending"
            sec_value = None
            meets_limit = None
        else:
            sec_num = sum(d.secondary_report.numerator for d in dels if d.secondary_report and d.secondary_report.numerator is not None)
            sec_den = sum(d.secondary_report.denominator for d in dels if d.secondary_report and d.secondary_report.denominator is not None)
            if sec_den == 0:
                sec_status = "unavailable"
                sec_value = None
                meets_limit = None
            else:
                exact_pct = (sec_num * 100.0) / sec_den
                sec_value = round(exact_pct, 2)
                sec_status = "confirmed"
                if req.secondary_operator == "<=":
                    meets_limit = exact_pct <= req.secondary_limit_pct + 1e-9
                else:
                    meets_limit = exact_pct >= req.secondary_limit_pct - 1e-9

        # Primary metric calculation
        signed_unit_val = rules.signed_unit_values.get(ad_id, req.outcome_value_usd)
        incentive_cost = req.incentive_cost_usd or 0.0
        projected_outcomes: Optional[int] = None
        projected_net_value: Optional[float] = None

        if req.objective == "cost_per_outcome":
            if outcome_status == "pending":
                primary = PrimaryMetricValue(name="cost_per_outcome", value=None, unit="USD", status="pending")
            elif outcome_status == "unavailable" or not qualifying_outcomes:
                primary = PrimaryMetricValue(name="cost_per_outcome", value=None, unit="USD", status="unavailable")
            else:
                primary = PrimaryMetricValue(
                    name="cost_per_outcome",
                    value=round(spend_usd / qualifying_outcomes, 2),
                    unit="USD",
                    status="confirmed",
                )
        elif req.objective == "max_confirmed_outcomes":
            if outcome_status == "pending":
                primary = PrimaryMetricValue(name="max_confirmed_outcomes", value=None, unit="count", status="pending")
            elif outcome_status == "unavailable":
                primary = PrimaryMetricValue(name="max_confirmed_outcomes", value=None, unit="count", status="unavailable")
            else:
                primary = PrimaryMetricValue(
                    name="max_confirmed_outcomes",
                    value=qualifying_outcomes,
                    unit="count",
                    status="confirmed",
                )
        else:  # net_value
            if outcome_status == "pending":
                primary = PrimaryMetricValue(name="net_value", value=None, unit="USD", status="pending")
            elif outcome_status == "unavailable" or signed_unit_val is None:
                primary = PrimaryMetricValue(name="net_value", value=None, unit="USD", status="unavailable")
            elif rules.full_budget_reservation and req.budget_usd > 0 and spend_usd > 0:
                projected_outcomes = math.floor(req.budget_usd * (qualifying_outcomes / spend_usd))
                projected_net_value = round(
                    projected_outcomes * (signed_unit_val - incentive_cost) - req.budget_usd,
                    2,
                )
                primary = PrimaryMetricValue(
                    name="net_value",
                    value=projected_net_value,
                    unit="USD",
                    status="projected",
                )
            else:
                hist_net_value = round(
                    qualifying_outcomes * (signed_unit_val - incentive_cost) - spend_usd,
                    2,
                )
                primary = PrimaryMetricValue(
                    name="net_value",
                    value=hist_net_value,
                    unit="USD",
                    status="confirmed",
                )

        # Scope & ad limit caps
        scope_eligible = scope.eligible == 1
        scope_cap = float(scope.max_spend_usd) if scope.max_spend_usd is not None else float(req.budget_usd)
        ad_limit = limit_by_key.get((scope_id, ad_id))
        ad_cap: Optional[float] = None
        if ad_limit is not None:
            ad_cap = float(ad_limit.max_spend_usd) if ad_limit.max_spend_usd is not None else scope_cap
            if ad_limit.remaining_capacity is not None and ad_limit.remaining_capacity <= 0:
                ad_cap = 0.0

        effective_cap = min(scope_cap, req.budget_usd)
        if ad_cap is not None:
            effective_cap = min(effective_cap, ad_cap)

        # Eligibility & fundability check
        reasons: list[str] = []
        if not scope_eligible:
            reasons.append("ineligible scope")
        if effective_cap <= 0:
            reasons.append("zero spend cap")
        if meets_limit is False:
            reasons.append("failed secondary metric limit")
        elif meets_limit is None:
            reasons.append("secondary metric pending or unavailable")
        if primary.status not in ("confirmed", "projected") or primary.value is None:
            reasons.append("primary metric pending or unavailable")
        elif req.objective in ("cost_per_outcome", "max_confirmed_outcomes") and (not qualifying_outcomes or qualifying_outcomes <= 0):
            reasons.append("zero qualifying outcomes")
        elif req.objective == "net_value":
            if rules.full_budget_reservation:
                if projected_net_value is None or projected_net_value <= 0:
                    reasons.append("non-positive projected net value")
            elif primary.value <= 0:
                reasons.append("non-positive net value")

        if rules.min_confirmed_outcomes is not None:
            if qualifying_outcomes is None or qualifying_outcomes < rules.min_confirmed_outcomes:
                reasons.append(f"below minimum {rules.min_confirmed_outcomes} confirmed outcomes")

        if rules.require_zero_live_misroutes:
            mis_snaps = [d.all_secondary_reports.get("live_mode_misrouting_rate") for d in dels]
            if any(m is None or m.numerator is None for m in mis_snaps):
                reasons.append("live-mode misrouting check pending or missing")
            elif sum(m.numerator for m in mis_snaps if m and m.numerator is not None) > 0:
                reasons.append("failed zero live-mode misroutes requirement")

        is_fundable = len(reasons) == 0

        dm_entry = DecisionMetricEntry(
            ad_variant_id=ad_id,
            scope=ScopeRef(scope_id=scope_id),
            spend_usd=normalize_number(spend_usd, 2),
            qualifying_outcomes=qualifying_outcomes,
            primary=primary,
            secondary=SecondaryMetricValue(
                name=req.secondary_metric,
                value=normalize_number(sec_value, 2),
                unit="percent",
                status=sec_status,
                operator=req.secondary_operator,
                limit=normalize_number(req.secondary_limit_pct, 2),
                meets_limit=meets_limit,
            ),
        )

        evaluations.append(
            CandidateEvaluation(
                ad_variant_id=ad_id,
                scope_id=scope_id,
                scope_region=scope.region,
                scope_eligible=scope_eligible,
                delivery_ids=delivery_ids,
                outcome_report_ids=outcome_report_ids,
                secondary_report_ids=secondary_report_ids,
                ad_limit_id=ad_limit.limit_id if ad_limit else None,
                spend_usd=spend_usd,
                qualifying_outcomes=qualifying_outcomes,
                secondary_numerator=sec_num,
                secondary_denominator=sec_den,
                secondary_window_days=sec_window_days,
                secondary_settles_on=sec_settles_on,
                effective_cap_usd=round(effective_cap, 2),
                scope_cap_usd=round(scope_cap, 2),
                ad_cap_usd=round(ad_cap, 2) if ad_cap is not None else None,
                signed_unit_value_usd=signed_unit_val,
                projected_outcomes=projected_outcomes,
                projected_net_value_usd=projected_net_value,
                decision_metric=dm_entry,
                is_fundable=is_fundable,
                ineligible_reasons=reasons,
            )
        )

    return evaluations, rules


def _rank_key(c: CandidateEvaluation, objective: str, rules: ParsedRequestRules) -> tuple:
    """Sort key so best efficiency candidates come first."""
    if objective == "cost_per_outcome":
        val = float(c.decision_metric.primary.value or 1e12)
        return (val, -(c.qualifying_outcomes or 0), c.ad_variant_id, c.scope_id)
    if objective == "max_confirmed_outcomes":
        rate_per_dollar = (c.qualifying_outcomes or 0) / c.spend_usd if c.spend_usd > 0 else 0.0
        return (-rate_per_dollar, -(c.qualifying_outcomes or 0), c.ad_variant_id, c.scope_id)
    # net_value
    if rules.full_budget_reservation and c.projected_net_value_usd is not None:
        return (-c.projected_net_value_usd, -(c.qualifying_outcomes or 0), c.ad_variant_id, c.scope_id)
    nv = float(c.decision_metric.primary.value or -1e12)
    nv_per_dollar = nv / c.spend_usd if c.spend_usd > 0 else -1e12
    return (-nv_per_dollar, -nv, c.ad_variant_id, c.scope_id)


def compute_recommended_allocations(
    bundle: CaseEvidenceBundle,
    candidates: list[CandidateEvaluation],
    rules: ParsedRequestRules,
) -> tuple[list[Allocation], float]:
    """Compute optimal deterministic budget allocations respecting all caps and limits."""
    budget = round(float(bundle.request.budget_usd), 2)
    if budget <= 0:
        return [], 0.0

    fundable = [c for c in candidates if c.is_fundable]
    if not fundable:
        return [], budget

    ordered = sorted(fundable, key=lambda c: _rank_key(c, bundle.request.objective, rules))

    if rules.full_budget_reservation:
        top = ordered[0]
        amt = round(min(budget, top.effective_cap_usd), 2)
        if amt <= 0:
            return [], budget
        allocs = [
            Allocation(
                ad_variant_id=top.ad_variant_id,
                scope=ScopeRef(scope_id=top.scope_id),
                allocation_usd=normalize_number(amt, 2),
            )
        ]
        return allocs, round(budget - amt, 2)

    remaining_budget = budget
    remaining_scope_cap: dict[str, float] = {
        s.scope_id: (float(s.max_spend_usd) if s.max_spend_usd is not None else budget)
        for s in bundle.scopes
        if s.eligible == 1
    }

    allocations: list[Allocation] = []
    for cand in ordered:
        if remaining_budget <= 1e-9:
            break
        rem_scope = remaining_scope_cap.get(cand.scope_id, 0.0)
        if rem_scope <= 1e-9:
            continue
        ad_cap = cand.ad_cap_usd if cand.ad_cap_usd is not None else rem_scope
        amt = round(min(remaining_budget, rem_scope, ad_cap), 2)
        if amt <= 0:
            continue
        allocations.append(
            Allocation(
                ad_variant_id=cand.ad_variant_id,
                scope=ScopeRef(scope_id=cand.scope_id),
                allocation_usd=normalize_number(amt, 2),
            )
        )
        remaining_budget = round(remaining_budget - amt, 2)
        remaining_scope_cap[cand.scope_id] = round(rem_scope - amt, 2)

    unallocated = round(budget - sum(float(a.allocation_usd) for a in allocations), 2)
    return allocations, unallocated


def validate_plan_constraints(
    bundle: CaseEvidenceBundle,
    candidates: list[CandidateEvaluation],
    allocations: list[Allocation],
    unallocated_budget_usd: float,
) -> list[str]:
    """Deterministically verify budget reconciliation, eligibility, caps, and secondary limits."""
    errors: list[str] = []
    req = bundle.request
    cand_map = {(c.ad_variant_id, c.scope_id): c for c in candidates}
    scope_map = {s.scope_id: s for s in bundle.scopes}

    total_alloc = 0.0
    spend_by_scope: dict[str, float] = {}
    seen_pairs: set[tuple[str, str]] = set()

    for alloc in allocations:
        ad_id = alloc.ad_variant_id
        sid = alloc.scope.scope_id
        amt = float(alloc.allocation_usd)

        if amt <= 0:
            errors.append(f"Allocation for ({ad_id}, {sid}) must be positive, got {amt}")
        if (ad_id, sid) in seen_pairs:
            errors.append(f"Duplicate allocation for ({ad_id}, {sid})")
        seen_pairs.add((ad_id, sid))

        scope = scope_map.get(sid)
        if scope is None:
            errors.append(f"Scope {sid} does not belong to {req.case_id}")
        elif scope.eligible != 1:
            errors.append(f"Scope {sid} is ineligible")

        cand = cand_map.get((ad_id, sid))
        if cand is None:
            errors.append(f"No historical delivery candidate for ({ad_id}, {sid})")
        else:
            if not cand.is_fundable:
                errors.append(
                    f"Candidate ({ad_id}, {sid}) is not fundable: {', '.join(cand.ineligible_reasons)}"
                )
            if cand.ad_cap_usd is not None and amt > cand.ad_cap_usd + 1e-6:
                errors.append(
                    f"Allocation {amt} exceeds active ad_limit {cand.ad_cap_usd} for ({ad_id}, {sid})"
                )

        total_alloc += amt
        spend_by_scope[sid] = spend_by_scope.get(sid, 0.0) + amt

    for sid, s_amt in spend_by_scope.items():
        scope = scope_map.get(sid)
        if scope and scope.max_spend_usd is not None and s_amt > float(scope.max_spend_usd) + 1e-6:
            errors.append(
                f"Scope {sid} total allocation {s_amt} exceeds scope max_spend_usd {scope.max_spend_usd}"
            )

    if total_alloc > req.budget_usd + 1e-6:
        errors.append(f"Total allocation {total_alloc} exceeds budget {req.budget_usd}")

    expected_unalloc = round(req.budget_usd - total_alloc, 2)
    if abs(float(unallocated_budget_usd) - expected_unalloc) > 1e-6:
        errors.append(
            f"unallocated_budget_usd={unallocated_budget_usd} != budget-allocations={expected_unalloc}"
        )
    if float(unallocated_budget_usd) < -1e-9:
        errors.append(f"Negative unallocated_budget_usd: {unallocated_budget_usd}")

    return errors


def evaluate_ab_comparison_arms(bundle: CaseEvidenceBundle) -> list[dict]:
    """Compute deterministic arm-level totals and rates for each A/B comparison."""
    req = bundle.request
    results: list[dict] = []

    for comp in bundle.ab_comparisons:
        arm_summaries = []
        for arm in comp.arms:
            spend = round(sum(d.spend_usd for d in arm.deliveries), 2)
            out_missing = any(d.primary_outcome is None for d in arm.deliveries)
            out_pending = any(
                d.primary_outcome is not None and d.primary_outcome.count is None
                for d in arm.deliveries
            )
            if out_missing:
                outcomes = None
                out_status = "unavailable"
            elif out_pending:
                outcomes = None
                out_status = "pending"
            else:
                outcomes = sum(
                    d.primary_outcome.count
                    for d in arm.deliveries
                    if d.primary_outcome and d.primary_outcome.count is not None
                )
                out_status = "confirmed"

            sec_missing = any(d.secondary_report is None for d in arm.deliveries)
            sec_pending = any(
                d.secondary_report is not None and d.secondary_report.numerator is None
                for d in arm.deliveries
            )
            if sec_missing:
                sec_num, sec_den, sec_pct, sec_status, sec_meets = None, None, None, "unavailable", None
            elif sec_pending:
                sec_num, sec_den, sec_pct, sec_status, sec_meets = None, None, None, "pending", None
            else:
                sec_num = sum(
                    d.secondary_report.numerator
                    for d in arm.deliveries
                    if d.secondary_report and d.secondary_report.numerator is not None
                )
                sec_den = sum(
                    d.secondary_report.denominator
                    for d in arm.deliveries
                    if d.secondary_report and d.secondary_report.denominator is not None
                )
                if sec_den == 0:
                    sec_pct, sec_status, sec_meets = None, "unavailable", None
                else:
                    exact = (sec_num * 100.0) / sec_den
                    sec_pct = round(exact, 2)
                    sec_status = "confirmed"
                    if req.secondary_operator == "<=":
                        sec_meets = exact <= req.secondary_limit_pct + 1e-9
                    else:
                        sec_meets = exact >= req.secondary_limit_pct - 1e-9

            cpo = round(spend / outcomes, 2) if (outcomes and outcomes > 0) else None
            arm_summaries.append(
                {
                    "arm_id": arm.arm_id,
                    "ad_ids": sorted({d.ad_id for d in arm.deliveries}),
                    "delivery_ids": arm.delivery_ids,
                    "spend_usd": spend,
                    "qualifying_outcomes": outcomes,
                    "outcome_status": out_status,
                    "cost_per_outcome_usd": cpo,
                    "secondary_numerator": sec_num,
                    "secondary_denominator": sec_den,
                    "secondary_rate_pct": sec_pct,
                    "secondary_status": sec_status,
                    "secondary_meets_limit": sec_meets,
                    "assignment_method": arm.assignment_method,
                    "changed_element": arm.changed_element,
                    "held_fixed": arm.held_fixed,
                }
            )
        results.append(
            {
                "comparison_id": comp.comparison_id,
                "reported_on": comp.reported_on,
                "arms": arm_summaries,
            }
        )
    return results


def compute_test_feasibility_hint(
    request: MarketingRequest,
    unallocated_budget_usd: float,
    candidates: list[CandidateEvaluation],
) -> Optional[dict]:
    """Extract proposed test cost/deadline parameters from request text and check feasibility."""
    q = request.question
    per_arm_cost: Optional[float] = None
    setup_fee: float = 0.0

    m_arm = re.search(
        r"\$(\d+(?:\.\d+)?)\s*(?:of\s+media\s+)?(?:per|for\s+each)\s+arm",
        q,
        flags=re.IGNORECASE,
    )
    if m_arm:
        per_arm_cost = float(m_arm.group(1))
    else:
        m_arm2 = re.search(r"\$(\d+(?:\.\d+)?)-per-arm", q, flags=re.IGNORECASE)
        if m_arm2:
            per_arm_cost = float(m_arm2.group(1))

    m_fee = re.search(
        r"\$(\d+(?:\.\d+)?)\s*(?:one-time\s*)?(?:setup|production|creative)?\s*fee",
        q,
        flags=re.IGNORECASE,
    )
    if not m_fee:
        m_fee = re.search(r"one-time\s+\$(\d+(?:\.\d+)?)\s+(?:setup\s+)?fee", q, flags=re.IGNORECASE)
    if m_fee:
        setup_fee = float(m_fee.group(1))

    if per_arm_cost is None:
        return None

    window_days_list = [
        c.secondary_window_days for c in candidates if c.secondary_window_days is not None
    ]
    reporting_window_days = max(window_days_list) if window_days_list else None

    days_until_deadline: Optional[int] = None
    if request.decision_deadline:
        d_as_of = date.fromisoformat(request.as_of)
        d_dead = date.fromisoformat(request.decision_deadline)
        days_until_deadline = (d_dead - d_as_of).days

    estimated_cost = 2.0 * per_arm_cost + setup_fee
    fits_budget = unallocated_budget_usd + 1e-9 >= estimated_cost

    asks_test_timing = any(
        kw in q.lower()
        for kw in ("review date", "stated date", "timing", "in time", "before the deadline", "settle")
    )
    # A future test needs at least 1 delivery day + reporting_window_days to settle
    fits_deadline: Optional[bool] = None
    if asks_test_timing and days_until_deadline is not None and reporting_window_days is not None:
        fits_deadline = days_until_deadline >= (1 + reporting_window_days)

    return {
        "per_arm_cost_usd": per_arm_cost,
        "setup_fee_usd": setup_fee,
        "estimated_cost_usd": round(estimated_cost, 2),
        "available_for_test_usd": round(unallocated_budget_usd, 2),
        "fits_budget": fits_budget,
        "as_of": request.as_of,
        "decision_deadline": request.decision_deadline if asks_test_timing else None,
        "days_until_deadline": days_until_deadline if asks_test_timing else None,
        "secondary_reporting_window_days": reporting_window_days if asks_test_timing else None,
        "fits_deadline": fits_deadline,
        "earliest_settle_date_if_1d_delivery": (
            (date.fromisoformat(request.as_of) + timedelta(days=1 + reporting_window_days)).isoformat()
            if (asks_test_timing and reporting_window_days is not None)
            else None
        ),
    }
