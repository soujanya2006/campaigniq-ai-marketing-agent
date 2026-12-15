"""Pydantic schemas for retrieved evidence, metric evaluation, and output.csv records."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, ConfigDict


MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
ComparisonStatus = Literal["analyzed", "proposed"]
SecondaryOperator = Literal["<=", ">="]


def normalize_number(value: Optional[float], decimals: int = 2) -> Optional[int | float]:
    """Round floats cleanly and convert exact whole numbers to int for compact JSON."""
    if value is None:
        return None
    rounded = round(float(value), decimals)
    if rounded.is_integer():
        return int(rounded)
    return rounded


# ---------------------------------------------------------------------------
# Public Output Contract Models (matching dataset/output_json.md)
# ---------------------------------------------------------------------------


class ScopeRef(BaseModel):
    """Minimal scope reference required in allocations and decision metrics."""

    model_config = ConfigDict(extra="forbid")
    scope_id: str


class Allocation(BaseModel):
    """One funded placement entry in allocations_json."""

    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: int | float


class PrimaryMetricValue(BaseModel):
    """Primary optimization metric for an (ad_variant_id, scope_id) candidate."""

    model_config = ConfigDict(extra="forbid")
    name: str
    value: Optional[int | float] = None
    unit: str
    status: MetricStatus


class SecondaryMetricValue(BaseModel):
    """Secondary guardrail metric and limit compliance for an (ad, scope) candidate."""

    model_config = ConfigDict(extra="forbid")
    name: str
    value: Optional[int | float] = None
    unit: str
    status: MetricStatus
    operator: SecondaryOperator
    limit: int | float
    meets_limit: Optional[bool] = None


class DecisionMetricEntry(BaseModel):
    """One evaluated (ad_variant_id, scope_id) entry in decision_metrics_json."""

    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: Optional[int | float] = None
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetricValue
    secondary: SecondaryMetricValue


class CreativeRecommendation(BaseModel):
    """One creative keep/edit/create recommendation in creative_recommendations_json."""

    model_config = ConfigDict(extra="forbid")
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonEntry(BaseModel):
    """One analyzed or proposed A/B comparison in comparisons_json."""

    model_config = ConfigDict(extra="forbid")
    status: ComparisonStatus
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[int | float] = None
    available_for_test_usd: Optional[int | float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class EvidenceRef(BaseModel):
    """One citation entry in evidence_refs_json."""

    model_config = ConfigDict(extra="forbid")
    source_id: str
    detail: str


class CampaignPlan(BaseModel):
    """Complete output record corresponding to one row in output.csv."""

    model_config = ConfigDict(extra="forbid")
    case_id: str
    allocations: list[Allocation] = Field(default_factory=list)
    unallocated_budget_usd: int | float
    decision_metrics: list[DecisionMetricEntry] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons: list[ComparisonEntry] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    rationale: str

    def to_csv_dict(self) -> dict[str, Any]:
        """Serialize into the exact 8-column dictionary expected by csv.DictWriter."""

        def dump_list(items: list[BaseModel]) -> str:
            payload = [item.model_dump(exclude_none=False) for item in items]
            # Keep optional null fields tidy where appropriate; keep required nulls (e.g. comparison_id, value, meets_limit).
            cleaned = []
            for obj in payload:
                cleaned.append(_prune_optional_nones(obj))
            return json.dumps(cleaned, separators=(",", ":"), ensure_ascii=False)

        return {
            "case_id": self.case_id,
            "allocations_json": dump_list(self.allocations),
            "unallocated_budget_usd": normalize_number(self.unallocated_budget_usd, 2),
            "decision_metrics_json": dump_list(self.decision_metrics),
            "creative_recommendations_json": dump_list(self.creative_recommendations),
            "comparisons_json": dump_list(self.comparisons),
            "evidence_refs_json": dump_list(self.evidence_refs),
            "rationale": self.rationale.strip(),
        }


def _prune_optional_nones(obj: dict[str, Any]) -> dict[str, Any]:
    """Remove optional None keys while preserving spec-required nullable fields."""
    always_keep_null = {
        "value",
        "meets_limit",
        "ad_variant_id",
        "comparison_id",
    }
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if v is None and k not in always_keep_null:
            continue
        if isinstance(v, dict):
            out[k] = _prune_optional_nones(v)
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Internal Retrieved Evidence & Evaluation Models
# ---------------------------------------------------------------------------


class MarketingRequest(BaseModel):
    """One row from marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: Optional[str] = None
    budget_usd: float
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    success_event: str
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: float


class CampaignBrief(BaseModel):
    """Parsed campaign brief markdown file."""

    campaign_id: str
    title: str
    file_path: str
    content: str


class CaseScope(BaseModel):
    """One row from case_scopes.sqlite."""

    scope_id: str
    case_id: Optional[str] = None
    country: str
    region: Optional[str] = None
    audience: str
    platform: str
    channel: str
    device: Optional[str] = None
    os: Optional[str] = None
    language: Optional[str] = None
    age_band: Optional[str] = None
    eligible: Optional[int] = None
    max_spend_usd: Optional[float] = None


class AdInfo(BaseModel):
    """One row from ads.sqlite."""

    ad_id: str
    campaign_id: str
    ad_copy: Optional[str] = None
    cta: Optional[str] = None
    media_path: str = ""
    ad_source: Literal["campaign", "peer"]
    brand: str


class AdLimit(BaseModel):
    """One row from ad_limits.sqlite."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Optional[float] = None
    remaining_capacity: Optional[int] = None
    effective_on: str
    reported_on: str
    reason: str


class OutcomeSnapshot(BaseModel):
    """Latest available outcome/funnel snapshot by as_of."""

    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: Optional[int] = None
    reported_on: str
    settles_on: Optional[str] = None
    measurement_definition: Optional[str] = None


class SecondarySnapshot(BaseModel):
    """Latest available secondary metric snapshot by as_of."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    window_days: int
    reported_on: str
    settles_on: Optional[str] = None


class VideoSegment(BaseModel):
    """One row from video_segment_metrics.sqlite available by as_of."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: Optional[int] = None
    reported_on: str

    @property
    def timestamp_range(self) -> str:
        """Format millisecond bounds as human-readable MM:SS-MM:SS."""
        return f"{_ms_to_ts(self.segment_start_ms)}–{_ms_to_ts(self.segment_end_ms)}"


def _ms_to_ts(ms: int) -> str:
    total_sec = ms / 1000.0
    mins = int(total_sec // 60)
    secs = total_sec - mins * 60
    if abs(secs - round(secs)) < 1e-6:
        return f"{mins:02d}:{int(round(secs)):02d}"
    return f"{mins:02d}:{secs:04.1f}"


class DeliveryEvidence(BaseModel):
    """One delivery record enriched with its ad, outcomes, secondary report, and video segments."""

    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: Optional[int] = None
    video_starts: Optional[int] = None
    spend_usd: float
    ad_id: str
    ad: Optional[AdInfo] = None
    primary_outcome: Optional[OutcomeSnapshot] = None
    operational_outcomes: list[OutcomeSnapshot] = Field(default_factory=list)
    funnel_reports: list[OutcomeSnapshot] = Field(default_factory=list)
    secondary_report: Optional[SecondarySnapshot] = None
    all_secondary_reports: dict[str, SecondarySnapshot] = Field(default_factory=dict)
    video_segments: list[VideoSegment] = Field(default_factory=list)


class ABTestArm(BaseModel):
    """One arm of an A/B comparison available by as_of."""

    arm_id: str
    delivery_ids: list[str]
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str
    deliveries: list[DeliveryEvidence] = Field(default_factory=list)


class ABTestComparison(BaseModel):
    """One A/B comparison available by as_of."""

    comparison_id: str
    reported_on: str
    arms: list[ABTestArm]


class CaseEvidenceBundle(BaseModel):
    """All evidence retrieved deterministically for a single marketing request."""

    request: MarketingRequest
    brief: Optional[CampaignBrief] = None
    scopes: list[CaseScope] = Field(default_factory=list)
    deliveries: list[DeliveryEvidence] = Field(default_factory=list)
    active_ad_limits: list[AdLimit] = Field(default_factory=list)
    inactive_ad_limits: list[AdLimit] = Field(default_factory=list)
    ab_comparisons: list[ABTestComparison] = Field(default_factory=list)
    peer_ads: list[AdInfo] = Field(default_factory=list)
    referenced_deliveries: list[DeliveryEvidence] = Field(default_factory=list)


class CandidateEvaluation(BaseModel):
    """Computed metrics, caps, and eligibility flags for one (ad_variant_id, scope_id) pair."""

    ad_variant_id: str
    scope_id: str
    scope_region: Optional[str] = None
    scope_eligible: bool
    delivery_ids: list[str] = Field(default_factory=list)
    outcome_report_ids: list[str] = Field(default_factory=list)
    secondary_report_ids: list[str] = Field(default_factory=list)
    ad_limit_id: Optional[str] = None
    spend_usd: float
    qualifying_outcomes: Optional[int] = None
    secondary_numerator: Optional[int] = None
    secondary_denominator: Optional[int] = None
    secondary_window_days: Optional[int] = None
    secondary_settles_on: Optional[str] = None
    effective_cap_usd: float
    scope_cap_usd: float
    ad_cap_usd: Optional[float] = None
    signed_unit_value_usd: Optional[float] = None
    projected_outcomes: Optional[int] = None
    projected_net_value_usd: Optional[float] = None
    decision_metric: DecisionMetricEntry
    is_fundable: bool
    ineligible_reasons: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Gemini Structured Output Models (union-free for strict response_schema)
# ---------------------------------------------------------------------------


class GeminiScopeRef(BaseModel):
    """Gemini-compatible scope reference (without extra='forbid' / additionalProperties)."""

    scope_id: str


class GeminiEvidenceRef(BaseModel):
    """Gemini-compatible evidence citation (without extra='forbid' / additionalProperties)."""

    source_id: str
    detail: str


class GeminiAllocation(BaseModel):
    """Gemini-proposed allocation (validated deterministically in Python)."""

    ad_variant_id: str
    scope: GeminiScopeRef
    allocation_usd: float


class GeminiCreativeRecommendation(BaseModel):
    """Gemini-proposed creative keep/edit/create recommendation."""

    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class GeminiComparisonEntry(BaseModel):
    """Gemini-proposed analyzed or proposed A/B comparison."""

    status: ComparisonStatus
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


class AgentReasoningOutput(BaseModel):
    """Structured JSON returned by Gemini for one marketing request."""

    allocations: list[GeminiAllocation] = Field(default_factory=list)
    creative_recommendations: list[GeminiCreativeRecommendation] = Field(default_factory=list)
    comparisons: list[GeminiComparisonEntry] = Field(default_factory=list)
    evidence_refs: list[GeminiEvidenceRef] = Field(default_factory=list)
    rationale: str


class BatchedCaseReasoningOutput(AgentReasoningOutput):
    """Structured JSON returned by Gemini for one case inside a multi-case batch."""

    case_id: str


class BatchReasoningResponse(BaseModel):
    """Structured JSON wrapper returned by Gemini for a multi-case batch."""

    results: list[BatchedCaseReasoningOutput] = Field(default_factory=list)
