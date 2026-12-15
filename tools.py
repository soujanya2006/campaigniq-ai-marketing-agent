"""Read-only evidence retrieval tools for briefs, SQLite performance DBs, A/B tests, and creatives."""

from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Iterable, Optional

from schemas import (
    ABTestArm,
    ABTestComparison,
    AdInfo,
    AdLimit,
    CampaignBrief,
    CaseEvidenceBundle,
    CaseScope,
    DeliveryEvidence,
    MarketingRequest,
    OutcomeSnapshot,
    SecondarySnapshot,
    VideoSegment,
)


def _id_sort_key(record_id: str) -> tuple[int, str]:
    """Extract trailing integer from IDs like 'outcome-report_10' for natural ordering."""
    m = re.search(r"(\d+)$", record_id)
    return (int(m.group(1)) if m else -1, record_id)


def load_requests(csv_path: str | Path) -> list[MarketingRequest]:
    """Load marketing requests from a CSV file into validated MarketingRequest objects."""
    requests: list[MarketingRequest] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            requests.append(
                MarketingRequest(
                    case_id=row["case_id"].strip(),
                    campaign_id=row["campaign_id"].strip(),
                    question=row["question"].strip(),
                    as_of=row["as_of"].strip(),
                    decision_deadline=row["decision_deadline"].strip() or None,
                    budget_usd=float(row["budget_usd"]),
                    objective=row["objective"].strip(),
                    success_event=row["success_event"].strip(),
                    outcome_value_usd=(
                        float(row["outcome_value_usd"])
                        if row.get("outcome_value_usd", "").strip()
                        else None
                    ),
                    incentive_cost_usd=(
                        float(row["incentive_cost_usd"])
                        if row.get("incentive_cost_usd", "").strip()
                        else None
                    ),
                    secondary_metric=row["secondary_metric"].strip(),
                    secondary_operator=row["secondary_operator"].strip(),
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                )
            )
    return requests


class EvidenceToolkit:
    """Reusable read-only retrieval toolkit across campaign briefs and the 8 SQLite DBs."""

    DB_FILES = {
        "case_scopes": "case_scopes.sqlite",
        "ads": "ads.sqlite",
        "ad_limits": "ad_limits.sqlite",
        "delivery_report": "delivery_report.sqlite",
        "outcome_reports": "outcome_reports.sqlite",
        "secondary_reports": "secondary_reports.sqlite",
        "ab_tests": "ab_tests.sqlite",
        "video_segment_metrics": "video_segment_metrics.sqlite",
    }

    def __init__(self, dataset_dir: str | Path = "dataset") -> None:
        self.dataset_dir = Path(dataset_dir).resolve()
        self._conns: dict[str, sqlite3.Connection] = {}
        self._brief_cache: dict[str, CampaignBrief] = {}
        self._ad_cache: dict[str, AdInfo] = {}
        self._load_all_briefs()

    def close(self) -> None:
        """Close all cached read-only SQLite connections."""
        for conn in self._conns.values():
            conn.close()
        self._conns.clear()

    def __enter__(self) -> "EvidenceToolkit":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _conn(self, name: str) -> sqlite3.Connection:
        if name not in self._conns:
            db_path = self.dataset_dir / self.DB_FILES[name]
            uri = f"{db_path.as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            self._conns[name] = conn
        return self._conns[name]

    # ------------------------------------------------------------------
    # Tool A: Client brief retrieval
    # ------------------------------------------------------------------

    def _load_all_briefs(self) -> None:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if not briefs_dir.exists():
            return
        for path in sorted(briefs_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            m = re.search(r"\*\*Campaign ID\*\*\s*`?(campaign_\d+)`?", text)
            if not m:
                continue
            cid = m.group(1)
            first_line = text.splitlines()[0].lstrip("# ").strip() if text.splitlines() else path.stem
            self._brief_cache[cid] = CampaignBrief(
                campaign_id=cid,
                title=first_line,
                file_path=str(path),
                content=text,
            )

    def get_campaign_brief(self, campaign_id: str) -> Optional[CampaignBrief]:
        """Return cached campaign brief for campaign_id."""
        return self._brief_cache.get(campaign_id)

    # ------------------------------------------------------------------
    # Tool B: Case scope retrieval
    # ------------------------------------------------------------------

    def get_case_scopes(self, case_id: str) -> list[CaseScope]:
        """Return all scopes assigned to case_id."""
        rows = self._conn("case_scopes").execute(
            """
            SELECT scope_id, case_id, country, region, audience, platform, channel,
                   device, os, language, age_band, eligible, max_spend_usd
            FROM case_scopes
            WHERE case_id = ?
            ORDER BY scope_id
            """,
            (case_id,),
        ).fetchall()
        return [CaseScope(**dict(r)) for r in rows]

    def get_scope_by_id(self, scope_id: str) -> Optional[CaseScope]:
        """Return a single scope record (client or peer) by scope_id."""
        row = self._conn("case_scopes").execute(
            """
            SELECT scope_id, case_id, country, region, audience, platform, channel,
                   device, os, language, age_band, eligible, max_spend_usd
            FROM case_scopes
            WHERE scope_id = ?
            """,
            (scope_id,),
        ).fetchone()
        return CaseScope(**dict(row)) if row else None

    # ------------------------------------------------------------------
    # Tool C: Ad catalog, deliveries, outcomes, secondary reports, limits
    # ------------------------------------------------------------------

    def get_ad(self, ad_id: str) -> Optional[AdInfo]:
        """Return an AdInfo record from ads.sqlite (cached)."""
        if ad_id in self._ad_cache:
            return self._ad_cache[ad_id]
        row = self._conn("ads").execute(
            """
            SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand
            FROM ads
            WHERE ad_id = ?
            """,
            (ad_id,),
        ).fetchone()
        if not row:
            return None
        ad = AdInfo(**dict(row))
        self._ad_cache[ad_id] = ad
        return ad

    def get_peer_ads(self, campaign_id: str) -> list[AdInfo]:
        """Return peer ads associated with campaign_id."""
        rows = self._conn("ads").execute(
            """
            SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand
            FROM ads
            WHERE campaign_id = ? AND ad_source = 'peer'
            ORDER BY ad_id
            """,
            (campaign_id,),
        ).fetchall()
        ads = [AdInfo(**dict(r)) for r in rows]
        for ad in ads:
            self._ad_cache[ad.ad_id] = ad
        return ads

    def resolve_media_path(self, media_path: str) -> Optional[Path]:
        """Resolve a relative media_path from ads.sqlite into dataset/media if present."""
        if not media_path:
            return None
        candidate = self.dataset_dir / media_path
        return candidate if candidate.exists() else None

    def get_latest_outcome_snapshots(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
    ) -> tuple[dict[str, list[OutcomeSnapshot]], dict[str, list[OutcomeSnapshot]]]:
        """Return (latest_authoritative_per_event, operational_exports) with reported_on <= as_of."""
        dids = sorted(set(delivery_ids))
        if not dids:
            return {}, {}
        ph = ",".join("?" * len(dids))
        rows = self._conn("outcome_reports").execute(
            f"""
            SELECT report_id, delivery_id, event, stage, count, reported_on, settles_on, measurement_definition
            FROM outcome_reports
            WHERE delivery_id IN ({ph}) AND reported_on <= ?
            """,
            [*dids, as_of],
        ).fetchall()

        latest_by_key: dict[tuple[str, str], OutcomeSnapshot] = {}
        operational_by_del: dict[str, list[OutcomeSnapshot]] = {d: [] for d in dids}
        for r in rows:
            snap = OutcomeSnapshot(**dict(r))
            mdef = (snap.measurement_definition or "").lower()
            if snap.stage == "outcome" and "operational dashboard export" in mdef:
                operational_by_del[snap.delivery_id].append(snap)
                continue
            key = (snap.delivery_id, snap.event)
            prev = latest_by_key.get(key)
            if prev is None or (snap.reported_on, _id_sort_key(snap.report_id)) > (
                prev.reported_on,
                _id_sort_key(prev.report_id),
            ):
                latest_by_key[key] = snap

        grouped: dict[str, list[OutcomeSnapshot]] = {d: [] for d in dids}
        for snap in latest_by_key.values():
            grouped[snap.delivery_id].append(snap)
        return grouped, operational_by_del

    def get_latest_secondary_snapshots(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
        prefer_published: bool = False,
    ) -> dict[str, dict[str, SecondarySnapshot]]:
        """Return latest snapshot per (delivery_id, metric) with reported_on <= as_of."""
        dids = sorted(set(delivery_ids))
        if not dids:
            return {}
        ph = ",".join("?" * len(dids))
        rows = self._conn("secondary_reports").execute(
            f"""
            SELECT report_id, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on
            FROM secondary_reports
            WHERE delivery_id IN ({ph}) AND reported_on <= ?
            """,
            [*dids, as_of],
        ).fetchall()

        latest_by_key: dict[tuple[str, str], SecondarySnapshot] = {}
        latest_published_by_key: dict[tuple[str, str], SecondarySnapshot] = {}
        for r in rows:
            snap = SecondarySnapshot(**dict(r))
            key = (snap.delivery_id, snap.metric)
            prev = latest_by_key.get(key)
            if prev is None or (snap.reported_on, _id_sort_key(snap.report_id)) > (
                prev.reported_on,
                _id_sort_key(prev.report_id),
            ):
                latest_by_key[key] = snap
            if snap.numerator is not None:
                prev_pub = latest_published_by_key.get(key)
                if prev_pub is None or (snap.reported_on, _id_sort_key(snap.report_id)) > (
                    prev_pub.reported_on,
                    _id_sort_key(prev_pub.report_id),
                ):
                    latest_published_by_key[key] = snap

        grouped: dict[str, dict[str, SecondarySnapshot]] = {d: {} for d in dids}
        for key, snap in latest_by_key.items():
            chosen = snap
            if prefer_published and snap.numerator is None and key in latest_published_by_key:
                chosen = latest_published_by_key[key]
            grouped[key[0]][key[1]] = chosen
        return grouped

    def get_video_segments(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
    ) -> dict[str, list[VideoSegment]]:
        """Return video segment metrics for delivery_ids with reported_on <= as_of."""
        dids = sorted(set(delivery_ids))
        if not dids:
            return {}
        ph = ",".join("?" * len(dids))
        rows = self._conn("video_segment_metrics").execute(
            f"""
            SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                   playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
            FROM video_segment_metrics
            WHERE delivery_id IN ({ph}) AND reported_on <= ?
            ORDER BY segment_start_ms ASC, segment_report_id ASC
            """,
            [*dids, as_of],
        ).fetchall()

        grouped: dict[str, list[VideoSegment]] = {d: [] for d in dids}
        for r in rows:
            seg = VideoSegment(**dict(r))
            grouped[seg.delivery_id].append(seg)
        return grouped

    def get_ad_limits(
        self,
        scope_ids: Iterable[str],
        as_of: str,
    ) -> tuple[list[AdLimit], list[AdLimit]]:
        """Return (active_limits, future_effective_limits) reported on or before as_of.

        An active limit must satisfy BOTH reported_on <= as_of AND effective_on <= as_of.
        If multiple active limits exist for the same (scope_id, ad_id), keep the latest by
        (effective_on, reported_on, limit_id).
        """
        sids = sorted(set(scope_ids))
        if not sids:
            return [], []
        ph = ",".join("?" * len(sids))
        rows = self._conn("ad_limits").execute(
            f"""
            SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                   effective_on, reported_on, reason
            FROM ad_limits
            WHERE scope_id IN ({ph}) AND reported_on <= ?
            """,
            [*sids, as_of],
        ).fetchall()

        active_by_key: dict[tuple[str, str], AdLimit] = {}
        inactive_future_effective: list[AdLimit] = []
        for r in rows:
            lim = AdLimit(**dict(r))
            if lim.effective_on <= as_of:
                key = (lim.scope_id, lim.ad_id)
                prev = active_by_key.get(key)
                if prev is None or (
                    lim.effective_on,
                    lim.reported_on,
                    _id_sort_key(lim.limit_id),
                ) > (
                    prev.effective_on,
                    prev.reported_on,
                    _id_sort_key(prev.limit_id),
                ):
                    active_by_key[key] = lim
            else:
                inactive_future_effective.append(lim)

        active = sorted(active_by_key.values(), key=lambda x: (x.scope_id, x.ad_id))
        inactive_future_effective.sort(key=lambda x: (x.effective_on, x.limit_id))
        return active, inactive_future_effective

    def enrich_deliveries(
        self,
        delivery_rows: list[sqlite3.Row],
        as_of: str,
        success_event: str,
        secondary_metric: str,
        prefer_published_secondary: bool = False,
    ) -> list[DeliveryEvidence]:
        """Attach ad info, latest outcome/funnel snapshots, secondary report, and video segments."""
        if not delivery_rows:
            return []
        dids = [r["delivery_id"] for r in delivery_rows]
        outcomes_map, operational_map = self.get_latest_outcome_snapshots(dids, as_of)
        sec_map = self.get_latest_secondary_snapshots(
            dids,
            as_of,
            prefer_published=prefer_published_secondary,
        )
        vsm_map = self.get_video_segments(dids, as_of)

        enriched: list[DeliveryEvidence] = []
        for r in delivery_rows:
            did = r["delivery_id"]
            snaps = outcomes_map.get(did, [])
            primary_snap: Optional[OutcomeSnapshot] = None
            funnels: list[OutcomeSnapshot] = []
            for s in snaps:
                if s.stage == "outcome" and s.event == success_event:
                    primary_snap = s
                elif s.stage == "funnel":
                    funnels.append(s)
            # Fallback: if no non-operational outcome matched, check single outcome row or operational export
            if primary_snap is None:
                outcome_only = [s for s in snaps if s.stage == "outcome"]
                if len(outcome_only) == 1:
                    primary_snap = outcome_only[0]

            sec_for_del = sec_map.get(did, {})
            sec_snap = sec_for_del.get(secondary_metric)
            if sec_snap is None and len(sec_for_del) == 1:
                sec_snap = next(iter(sec_for_del.values()))

            enriched.append(
                DeliveryEvidence(
                    delivery_id=did,
                    scope_id=r["scope_id"],
                    delivery_date=r["delivery_date"],
                    impressions=r["impressions"],
                    clicks=r["clicks"],
                    interactions=r["interactions"],
                    video_starts=r["video_starts"],
                    spend_usd=float(r["spend_usd"]),
                    ad_id=r["ad_id"],
                    ad=self.get_ad(r["ad_id"]),
                    primary_outcome=primary_snap,
                    operational_outcomes=operational_map.get(did, []),
                    funnel_reports=funnels,
                    secondary_report=sec_snap,
                    all_secondary_reports=sec_for_del,
                    video_segments=vsm_map.get(did, []),
                )
            )
        return enriched

    def get_deliveries_for_scopes(
        self,
        scope_ids: Iterable[str],
        as_of: str,
        success_event: str,
        secondary_metric: str,
        prefer_published_secondary: bool = False,
    ) -> list[DeliveryEvidence]:
        """Fetch all deliveries in scope_ids with delivery_date <= as_of and enrich them."""
        sids = sorted(set(scope_ids))
        if not sids:
            return []
        ph = ",".join("?" * len(sids))
        rows = self._conn("delivery_report").execute(
            f"""
            SELECT delivery_id, scope_id, delivery_date, impressions, clicks,
                   interactions, video_starts, spend_usd, ad_id
            FROM delivery_report
            WHERE scope_id IN ({ph}) AND delivery_date <= ?
            ORDER BY delivery_date ASC, delivery_id ASC
            """,
            [*sids, as_of],
        ).fetchall()
        return self.enrich_deliveries(
            rows,
            as_of,
            success_event,
            secondary_metric,
            prefer_published_secondary=prefer_published_secondary,
        )

    def get_deliveries_by_ids(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
        success_event: str,
        secondary_metric: str,
        prefer_published_secondary: bool = False,
    ) -> list[DeliveryEvidence]:
        """Fetch specific delivery_ids with delivery_date <= as_of and enrich them."""
        dids = sorted(set(delivery_ids))
        if not dids:
            return []
        ph = ",".join("?" * len(dids))
        rows = self._conn("delivery_report").execute(
            f"""
            SELECT delivery_id, scope_id, delivery_date, impressions, clicks,
                   interactions, video_starts, spend_usd, ad_id
            FROM delivery_report
            WHERE delivery_id IN ({ph}) AND delivery_date <= ?
            ORDER BY delivery_id ASC
            """,
            [*dids, as_of],
        ).fetchall()
        return self.enrich_deliveries(
            rows,
            as_of,
            success_event,
            secondary_metric,
            prefer_published_secondary=prefer_published_secondary,
        )

    # ------------------------------------------------------------------
    # Tool E: A/B comparison retrieval
    # ------------------------------------------------------------------

    def get_ab_comparisons(
        self,
        delivery_ids: Iterable[str],
        explicit_ab_ids: Iterable[str],
        as_of: str,
        success_event: str,
        secondary_metric: str,
    ) -> list[ABTestComparison]:
        """Fetch completed A/B comparisons available by as_of linked to delivery_ids or explicit IDs."""
        dids = sorted(set(delivery_ids))
        ab_ids = sorted(set(explicit_ab_ids))
        comp_ids: set[str] = set(ab_ids)

        if dids:
            ph = ",".join("?" * len(dids))
            rows = self._conn("ab_tests").execute(
                f"""
                SELECT DISTINCT comparison_id
                FROM ab_tests
                WHERE delivery_id IN ({ph}) AND reported_on <= ?
                """,
                [*dids, as_of],
            ).fetchall()
            comp_ids.update(r["comparison_id"] for r in rows)

        if not comp_ids:
            return []

        ph_c = ",".join("?" * len(comp_ids))
        ab_rows = self._conn("ab_tests").execute(
            f"""
            SELECT comparison_id, arm_id, delivery_id, assignment_method,
                   changed_element, held_fixed, reported_on
            FROM ab_tests
            WHERE comparison_id IN ({ph_c}) AND reported_on <= ?
            ORDER BY comparison_id ASC, arm_id ASC, delivery_id ASC
            """,
            [*sorted(comp_ids), as_of],
        ).fetchall()

        all_arm_dids = [r["delivery_id"] for r in ab_rows]
        del_map = {
            d.delivery_id: d
            for d in self.get_deliveries_by_ids(all_arm_dids, as_of, success_event, secondary_metric)
        }

        by_comp: dict[str, dict[str, list[sqlite3.Row]]] = {}
        for r in ab_rows:
            by_comp.setdefault(r["comparison_id"], {}).setdefault(r["arm_id"], []).append(r)

        comparisons: list[ABTestComparison] = []
        for comp_id in sorted(by_comp):
            arms: list[ABTestArm] = []
            comp_reported_on = ""
            for arm_id in sorted(by_comp[comp_id]):
                rows_for_arm = by_comp[comp_id][arm_id]
                first = rows_for_arm[0]
                comp_reported_on = max(comp_reported_on, first["reported_on"])
                arm_dids = [x["delivery_id"] for x in rows_for_arm]
                arms.append(
                    ABTestArm(
                        arm_id=arm_id,
                        delivery_ids=arm_dids,
                        assignment_method=first["assignment_method"],
                        changed_element=first["changed_element"],
                        held_fixed=first["held_fixed"],
                        reported_on=first["reported_on"],
                        deliveries=[del_map[d] for d in arm_dids if d in del_map],
                    )
                )
            comparisons.append(
                ABTestComparison(
                    comparison_id=comp_id,
                    reported_on=comp_reported_on,
                    arms=arms,
                )
            )
        return comparisons

    # ------------------------------------------------------------------
    # Unified case retrieval
    # ------------------------------------------------------------------

    def retrieve_case_evidence(self, request: MarketingRequest) -> CaseEvidenceBundle:
        """Retrieve all cutoff-valid evidence for a single MarketingRequest."""
        brief = self.get_campaign_brief(request.campaign_id)
        scopes = self.get_case_scopes(request.case_id)
        scope_ids = [s.scope_id for s in scopes]
        prefer_published_sec = "latest published snapshot even if reconciliation is pending" in request.question.lower()

        deliveries = self.get_deliveries_for_scopes(
            scope_ids,
            request.as_of,
            request.success_event,
            request.secondary_metric,
            prefer_published_secondary=prefer_published_sec,
        )
        active_limits, inactive_limits = self.get_ad_limits(scope_ids, request.as_of)

        explicit_dids = re.findall(r"\bdelivery_\d+\b", request.question)
        explicit_ab_ids = re.findall(r"\bab-test_\d+\b", request.question)

        known_dids = {d.delivery_id for d in deliveries}
        extra_dids = [d for d in explicit_dids if d not in known_dids]
        referenced_deliveries = self.get_deliveries_by_ids(
            extra_dids,
            request.as_of,
            request.success_event,
            request.secondary_metric,
        )

        ab_comparisons = self.get_ab_comparisons(
            [d.delivery_id for d in deliveries] + extra_dids,
            explicit_ab_ids,
            request.as_of,
            request.success_event,
            request.secondary_metric,
        )
        peer_ads = self.get_peer_ads(request.campaign_id)

        return CaseEvidenceBundle(
            request=request,
            brief=brief,
            scopes=scopes,
            deliveries=deliveries,
            active_ad_limits=active_limits,
            inactive_ad_limits=inactive_limits,
            ab_comparisons=ab_comparisons,
            peer_ads=peer_ads,
            referenced_deliveries=referenced_deliveries,
        )
