"""Hybrid Gemini + Python campaign planning agent with rate limiting, caching, and tracing."""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

from metrics import (
    compute_recommended_allocations,
    compute_test_feasibility_hint,
    evaluate_ab_comparison_arms,
    evaluate_candidates,
    validate_plan_constraints,
)
from prompts import (
    BATCH_PLANNER_SYSTEM_PROMPT,
    CREATIVE_IMAGE_PROMPT,
    CREATIVE_VIDEO_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    build_batch_prompt,
    build_case_payload_dict,
    build_case_prompt,
)
from schemas import (
    AgentReasoningOutput,
    Allocation,
    BatchReasoningResponse,
    CampaignPlan,
    CaseEvidenceBundle,
    ComparisonEntry,
    CreativeRecommendation,
    EvidenceRef,
    MarketingRequest,
    ScopeRef,
    normalize_number,
)
from tools import EvidenceToolkit


PROMPT_VERSION = "v1.0"


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when the provider reports daily quota exhaustion so execution can halt safely."""


def _redact_sensitive_text(text: str) -> str:
    """Remove the configured API key from any diagnostic text written to disk."""
    api_key = os.environ.get("GEMINI_API_KEY")
    return text.replace(api_key, "[REDACTED]") if api_key else text


def _same_number(actual: Optional[float], expected: Optional[float]) -> bool:
    if actual is None or expected is None:
        return actual is expected
    return abs(float(actual) - float(expected)) <= 0.011


def load_api_key_securely(repo_root: Optional[Path] = None) -> str:
    """Load GEMINI_API_KEY from environment, code/.env, or parent .env without printing it."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]

    candidates: list[Path] = []
    if repo_root is not None:
        candidates.extend([repo_root / "code" / ".env", repo_root / ".env", repo_root.parent / ".env"])
    else:
        cwd = Path.cwd()
        candidates.extend([cwd / "code" / ".env", cwd / ".env", cwd.parent / ".env"])

    for env_file in candidates:
        if env_file.exists():
            load_dotenv(env_file, override=False)
            if os.environ.get("GEMINI_API_KEY"):
                return os.environ["GEMINI_API_KEY"]

    raise RuntimeError(
        "GEMINI_API_KEY is not set. Export GEMINI_API_KEY or place it in code/.env or parent .env."
    )


class GlobalRateLimiter:
    """Thread-safe sliding 60-second window rate limiter enforcing RPM and TPM limits."""

    def __init__(
        self,
        rpm_limit: int = 10,
        tpm_limit: int = 200_000,
        usage_history_dir: Optional[Path] = None,
    ) -> None:
        self.rpm_limit = max(1, min(rpm_limit, 10))
        self.tpm_limit = max(1_000, min(tpm_limit, 200_000))
        self._lock = threading.Lock()
        self._call_times: deque[float] = deque()
        self._token_events: deque[tuple[float, int]] = deque()
        if usage_history_dir is not None:
            self._load_recent_usage(usage_history_dir)

    def _load_recent_usage(self, traces_dir: Path) -> None:
        """Seed global rate limits from all logged provider calls in the last minute."""
        now_utc = datetime.now(timezone.utc)
        now_monotonic = time.monotonic()
        cutoff = now_utc.timestamp() - 60.0
        for log_path in traces_dir.rglob("usage_log.jsonl"):
            with log_path.open("r", encoding="utf-8") as log_file:
                for line_number, line in enumerate(log_file, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        if record.get("provider") != "google":
                            continue
                        timestamp = datetime.fromisoformat(
                            str(record["timestamp"]).replace("Z", "+00:00")
                        ).astimezone(timezone.utc)
                    except (KeyError, json.JSONDecodeError, ValueError) as exc:
                        raise RuntimeError(
                            f"Cannot safely load RPM/TPM history from "
                            f"{log_path} line {line_number}"
                        ) from exc
                    if timestamp.timestamp() < cutoff:
                        continue
                    age = max(0.0, now_utc.timestamp() - timestamp.timestamp())
                    event_time = now_monotonic - age
                    self._call_times.append(event_time)
                    tokens = int(record.get("total_tokens", 0) or 0)
                    self._token_events.append((event_time, max(0, tokens)))
        self._call_times = deque(sorted(self._call_times))
        self._token_events = deque(sorted(self._token_events))

    def _prune(self, now: float) -> None:
        cutoff = now - 60.0
        while self._call_times and self._call_times[0] <= cutoff:
            self._call_times.popleft()
        while self._token_events and self._token_events[0][0] <= cutoff:
            self._token_events.popleft()

    def acquire(self, estimated_tokens: int) -> None:
        """Block until both RPM and TPM budgets allow a request with estimated_tokens."""
        if estimated_tokens > self.tpm_limit:
            raise ValueError(
                f"Estimated request tokens ({estimated_tokens}) exceed the TPM cap "
                f"({self.tpm_limit})."
            )
        est = max(1, estimated_tokens)
        while True:
            wait_seconds = 0.0
            with self._lock:
                now = time.monotonic()
                self._prune(now)
                if len(self._call_times) >= self.rpm_limit:
                    wait_seconds = max(wait_seconds, (self._call_times[0] + 60.05) - now)
                used_tokens = sum(tok for _, tok in self._token_events)
                if used_tokens + est > self.tpm_limit and self._token_events:
                    wait_seconds = max(wait_seconds, (self._token_events[0][0] + 60.05) - now)
                if wait_seconds <= 0.0:
                    ts = time.monotonic()
                    self._call_times.append(ts)
                    self._token_events.append((ts, est))
                    return
            time.sleep(min(wait_seconds, 5.0))

    def record_actual_tokens(self, estimated_tokens: int, actual_tokens: int) -> None:
        """Adjust the most recent token reservation with actual API-reported tokens."""
        delta = actual_tokens - estimated_tokens
        if delta <= 0:
            return
        with self._lock:
            now = time.monotonic()
            self._prune(now)
            self._token_events.append((now, delta))


class DailyCallBudget:
    """Keep local usage below 400 provider calls per UTC day, including prior runs."""

    def __init__(self, traces_dir: Path, limit: int = 399) -> None:
        self.traces_dir = traces_dir
        self.limit = min(max(1, limit), 399)
        self._lock = threading.Lock()
        self._day: date = datetime.now(timezone.utc).date()
        self._used = self._count_calls_for_day(self._day)

    def _count_calls_for_day(self, day: date) -> int:
        count = 0
        for log_path in self.traces_dir.rglob("usage_log.jsonl"):
            with log_path.open("r", encoding="utf-8") as log_file:
                for line_number, line in enumerate(log_file, start=1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        timestamp = datetime.fromisoformat(
                            str(record["timestamp"]).replace("Z", "+00:00")
                        )
                    except (KeyError, json.JSONDecodeError, ValueError) as exc:
                        raise RuntimeError(
                            f"Cannot safely count API usage in {log_path} line {line_number}"
                        ) from exc
                    if (
                        record.get("provider") == "google"
                        and timestamp.astimezone(timezone.utc).date() == day
                    ):
                        count += 1
        return count

    def acquire(self) -> None:
        """Reserve one provider call or stop before exceeding the conservative daily cap."""
        with self._lock:
            today = datetime.now(timezone.utc).date()
            if today != self._day:
                self._day = today
                self._used = self._count_calls_for_day(today)
            if self._used >= self.limit:
                raise DailyQuotaExhaustedError(
                    f"Local daily API call limit reached ({self._used}/{self.limit}); "
                    "no provider request was sent."
                )
            self._used += 1


@dataclass
class UsageRecord:
    """Single Gemini API call usage record."""

    timestamp: str
    provider: str
    model: str
    call_type: str
    case_id: str
    media_path: Optional[str]
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_s: float
    status: str
    error: Optional[str] = None


def _is_daily_quota_error(err_text: str) -> bool:
    low = err_text.lower()
    return any(
        marker in low
        for marker in (
            "perday",
            "per_day",
            "requestsperday",
            "daily",
            "quota exceeded for quota metric" if "day" in low else "___never___",
        )
    )


def _is_transient_error(err_text: str) -> bool:
    low = err_text.lower()
    return any(
        code in low
        for code in ("429", "503", "500", "resource_exhausted", "unavailable", "timeout", "temporarily")
    )


def _extract_tokens(response: Any) -> tuple[int, int, int]:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0
    inp = int(getattr(meta, "prompt_token_count", 0) or 0)
    out = int(getattr(meta, "candidates_token_count", 0) or 0)
    tot = int(getattr(meta, "total_token_count", 0) or (inp + out))
    return inp, out, tot


class MediaInspector:
    """Disk-cached multimodal image/video creative inspector using Gemini."""

    def __init__(
        self,
        client: genai.Client,
        model_name: str,
        rate_limiter: GlobalRateLimiter,
        cache_path: Path,
        usage_logger: Any,
        daily_call_budget: Optional[DailyCallBudget] = None,
    ) -> None:
        self.client = client
        self.model_name = model_name
        self.rate_limiter = rate_limiter
        self.cache_path = cache_path
        self.usage_logger = usage_logger
        self.daily_call_budget = daily_call_budget
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self._cache, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @staticmethod
    def should_inspect_for_case(bundle: CaseEvidenceBundle) -> bool:
        """Return True if visual/video/creative details could influence this case's decision."""
        q = bundle.request.question.lower()
        creative_keywords = (
            "image",
            "still",
            "photo",
            "picture",
            "crop",
            "cup",
            "framing",
            "visual",
            "video",
            "opening",
            "scene",
            "shot",
            "timestamp",
            "clip",
            "audio",
            "creative",
            "peer",
            "benchmark",
            "borrow",
            "angle",
            "size cue",
            "colour",
            "color",
            "copy",
            "message",
            "headline",
            "cta",
            "test",
            "compare",
            "comparison",
        )
        if any(kw in q for kw in creative_keywords):
            return True
        if bundle.ab_comparisons:
            return True
        if any(d.video_segments for d in bundle.deliveries):
            return True
        return False

    def inspect_case_media(
        self,
        bundle: CaseEvidenceBundle,
        toolkit: EvidenceToolkit,
    ) -> tuple[dict[str, str], dict[str, int]]:
        """Inspect relevant media for ads in bundle, returning (ad_id -> note, cache_stats)."""
        notes: dict[str, str] = {}
        stats = {"cache_hits": 0, "api_calls": 0}
        if not self.should_inspect_for_case(bundle):
            return notes, stats

        # Collect unique ads in client deliveries, A/B comparisons, and peer ads if peer/benchmark mentioned
        q_low = bundle.request.question.lower()
        include_peers = any(k in q_low for k in ("peer", "benchmark", "borrow", "meesho", "competitor"))
        ads_to_check = {}
        for d in bundle.deliveries + bundle.referenced_deliveries:
            if d.ad and d.ad.media_path:
                ads_to_check[d.ad.ad_id] = d.ad
        for comp in bundle.ab_comparisons:
            for arm in comp.arms:
                for d in arm.deliveries:
                    if d.ad and d.ad.media_path:
                        ads_to_check[d.ad.ad_id] = d.ad
        if include_peers:
            for p in bundle.peer_ads:
                if p.media_path:
                    ads_to_check[p.ad_id] = p

        for ad_id, ad in sorted(ads_to_check.items()):
            cache_key = f"{ad.media_path}::{self.model_name}"
            with self._lock:
                cached = self._cache.get(cache_key)
            if cached and cached.get("status") == "ok":
                notes[ad_id] = cached["observation"]
                stats["cache_hits"] += 1
                continue

            resolved = toolkit.resolve_media_path(ad.media_path)
            if resolved is None:
                notes[ad_id] = f"Media file missing at {ad.media_path}; not inspected."
                continue

            ext = resolved.suffix.lower()
            if ext in (".jpg", ".jpeg", ".png", ".webp"):
                mime_type = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext.lstrip('.')}"
                prompt = CREATIVE_IMAGE_PROMPT
                est_tokens = 1_200
            elif ext in (".mp4", ".mov", ".webm"):
                mime_type = "video/mp4" if ext == ".mp4" else f"video/{ext.lstrip('.')}"
                prompt = CREATIVE_VIDEO_PROMPT
                est_tokens = 4_500
            else:
                notes[ad_id] = f"Unsupported media format ({ext}) at {ad.media_path}; not inspected."
                continue

            obs = self._call_media_api(
                case_id=bundle.request.case_id,
                media_path_rel=ad.media_path,
                file_path=resolved,
                mime_type=mime_type,
                prompt=prompt,
                est_tokens=est_tokens,
            )
            stats["api_calls"] += 1
            notes[ad_id] = obs
            if not obs.startswith("Media inspection unavailable:"):
                with self._lock:
                    self._cache[cache_key] = {
                        "status": "ok",
                        "media_path": ad.media_path,
                        "model": self.model_name,
                        "observation": obs,
                        "cached_at": datetime.now(timezone.utc).isoformat(),
                    }
                    self._save_cache()

        return notes, stats

    def _call_media_api(
        self,
        case_id: str,
        media_path_rel: str,
        file_path: Path,
        mime_type: str,
        prompt: str,
        est_tokens: int,
    ) -> str:
        raw_bytes = file_path.read_bytes()
        max_retries = 4
        for attempt in range(max_retries + 1):
            self.rate_limiter.acquire(est_tokens)
            if self.daily_call_budget is not None:
                self.daily_call_budget.acquire()
            t0 = time.perf_counter()
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=[
                        types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                elapsed = round(time.perf_counter() - t0, 3)
                inp, out, tot = _extract_tokens(response)
                self.rate_limiter.record_actual_tokens(est_tokens, tot)
                text = (response.text or "").strip()
                self.usage_logger(
                    UsageRecord(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        provider="google",
                        model=self.model_name,
                        call_type="media_inspection",
                        case_id=case_id,
                        media_path=media_path_rel,
                        input_tokens=inp,
                        output_tokens=out,
                        total_tokens=tot,
                        latency_s=elapsed,
                        status="ok",
                    )
                )
                return text or "No observable creative details returned."
            except Exception as e:
                elapsed = round(time.perf_counter() - t0, 3)
                err_str = _redact_sensitive_text(f"{type(e).__name__}: {e}")
                self.usage_logger(
                    UsageRecord(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        provider="google",
                        model=self.model_name,
                        call_type="media_inspection",
                        case_id=case_id,
                        media_path=media_path_rel,
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        latency_s=elapsed,
                        status="error",
                        error=err_str,
                    )
                )
                if _is_daily_quota_error(err_str):
                    raise DailyQuotaExhaustedError(f"Daily Gemini quota exhausted during media inspection: {err_str}") from e
                if _is_transient_error(err_str) and attempt < max_retries:
                    delay = (2.0 ** attempt) * 2.5 + random.uniform(0.2, 1.0)
                    time.sleep(delay)
                    continue
                return f"Media inspection unavailable: {err_str}"
        return "Media inspection unavailable after retries."


class CampaignAgent:
    """Orchestrates evidence retrieval, metric calculation, Gemini reasoning, and validation."""

    def __init__(
        self,
        repo_root: str | Path = ".",
        run_scope: str = "sample",
        model_name: Optional[str] = None,
        rpm_limit: Optional[int] = None,
        tpm_limit: Optional[int] = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.code_dir = self.repo_root / "code"
        self.model_name = model_name or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        requested_rpm = (
            rpm_limit
            if rpm_limit is not None
            else int(os.environ.get("GEMINI_RPM_LIMIT", "10"))
        )
        requested_tpm = (
            tpm_limit
            if tpm_limit is not None
            else int(os.environ.get("GEMINI_TPM_LIMIT", "200000"))
        )
        self.rpm_limit = max(1, min(requested_rpm, 10))
        self.tpm_limit = max(1_000, min(requested_tpm, 200_000))

        api_key = load_api_key_securely(self.repo_root)
        self.client = genai.Client(api_key=api_key)
        self.rate_limiter = GlobalRateLimiter(
            rpm_limit=self.rpm_limit,
            tpm_limit=self.tpm_limit,
            usage_history_dir=self.code_dir / "traces",
        )

        self.traces_dir = self.code_dir / "traces" / run_scope
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.usage_log_path = self.traces_dir / "usage_log.jsonl"
        self._usage_lock = threading.Lock()
        self.daily_call_budget = DailyCallBudget(
            self.code_dir / "traces",
            limit=int(os.environ.get("GEMINI_DAILY_CALL_LIMIT", "399")),
        )

        self.media_inspector = MediaInspector(
            client=self.client,
            model_name=self.model_name,
            rate_limiter=self.rate_limiter,
            cache_path=self.code_dir / "cache" / "media_cache.json",
            usage_logger=self._append_usage_record,
            daily_call_budget=self.daily_call_budget,
        )

    def _append_usage_record(self, rec: UsageRecord) -> None:
        with self._usage_lock:
            with self.usage_log_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec.__dict__, ensure_ascii=False) + "\n")

    def _case_cache_key(self, req: MarketingRequest) -> str:
        raw = f"{req.model_dump_json()}::{self.model_name}::{PROMPT_VERSION}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def load_cached_trace(self, req: MarketingRequest) -> Optional[dict[str, Any]]:
        """Return saved trace if checkpoint exists, matches cache_key, and succeeded."""
        trace_path = self.traces_dir / f"{req.case_id}.json"
        if not trace_path.exists():
            return None
        try:
            data = json.loads(trace_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if data.get("status") == "ok" and data.get("cache_key") == self._case_cache_key(req):
            return data
        return None

    def process_request(
        self,
        req: MarketingRequest,
        toolkit: EvidenceToolkit,
        use_checkpoint: bool = True,
    ) -> dict[str, Any]:
        """Run the full hybrid pipeline for one MarketingRequest and save its trace."""
        if use_checkpoint:
            cached = self.load_cached_trace(req)
            if cached is not None:
                cached["resumed_from_checkpoint"] = True
                return cached

        t_start = time.perf_counter()
        bundle = toolkit.retrieve_case_evidence(req)
        candidates, rules = evaluate_candidates(bundle)
        base_allocs, base_unalloc = compute_recommended_allocations(bundle, candidates, rules)
        ab_summaries = evaluate_ab_comparison_arms(bundle)
        test_hint = compute_test_feasibility_hint(req, base_unalloc, candidates)

        creative_notes, media_stats = self.media_inspector.inspect_case_media(bundle, toolkit)
        prompt = build_case_prompt(
            bundle=bundle,
            candidates=candidates,
            rules=rules,
            baseline_allocations=base_allocs,
            baseline_unallocated=base_unalloc,
            ab_summaries=ab_summaries,
            creative_notes=creative_notes,
            test_hint=test_hint,
        )

        reasoning_out, call_logs, val_notes = self._reason_with_gemini(
            req=req,
            prompt=prompt,
            bundle=bundle,
            candidates=candidates,
            test_hint=test_hint,
        )

        final_allocs = [
            Allocation(
                ad_variant_id=a.ad_variant_id,
                scope=ScopeRef(scope_id=a.scope.scope_id),
                allocation_usd=normalize_number(a.allocation_usd, 2),
            )
            for a in reasoning_out.allocations
        ]
        final_unalloc = normalize_number(
            round(req.budget_usd - sum(float(a.allocation_usd) for a in final_allocs), 2),
            2,
        )

        constraint_errors = validate_plan_constraints(
            bundle, candidates, final_allocs, float(final_unalloc)
        )
        if constraint_errors:
            raise RuntimeError(
                f"Constraint validation failed for {req.case_id} after regeneration: {constraint_errors}"
            )

        plan = CampaignPlan(
            case_id=req.case_id,
            allocations=final_allocs,
            unallocated_budget_usd=final_unalloc,
            decision_metrics=[c.decision_metric for c in candidates],
            creative_recommendations=[
                CreativeRecommendation(**cr.model_dump())
                for cr in reasoning_out.creative_recommendations
            ],
            comparisons=[
                ComparisonEntry(
                    status=cp.status,
                    comparison_id=cp.comparison_id,
                    arms=cp.arms,
                    varied=cp.varied,
                    held_fixed=cp.held_fixed,
                    finding=cp.finding,
                    decision_rule=cp.decision_rule,
                    estimated_cost_usd=(
                        normalize_number(cp.estimated_cost_usd, 2)
                        if cp.estimated_cost_usd is not None
                        else None
                    ),
                    available_for_test_usd=(
                        normalize_number(cp.available_for_test_usd, 2)
                        if cp.available_for_test_usd is not None
                        else None
                    ),
                    fits_budget=cp.fits_budget,
                    fits_deadline=cp.fits_deadline,
                )
                for cp in reasoning_out.comparisons
            ],
            evidence_refs=[EvidenceRef(**er.model_dump()) for er in reasoning_out.evidence_refs],
            rationale=reasoning_out.rationale,
        )

        trace = {
            "status": "ok",
            "resumed_from_checkpoint": False,
            "cache_key": self._case_cache_key(req),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter() - t_start, 3),
            "request": req.model_dump(),
            "retrieved_evidence_summary": {
                "brief_file": bundle.brief.file_path if bundle.brief else None,
                "scope_ids": [s.scope_id for s in bundle.scopes],
                "delivery_ids": [d.delivery_id for d in bundle.deliveries],
                "referenced_delivery_ids": [d.delivery_id for d in bundle.referenced_deliveries],
                "active_ad_limit_ids": [l.limit_id for l in bundle.active_ad_limits],
                "inactive_ad_limit_ids": [l.limit_id for l in bundle.inactive_ad_limits],
                "ab_comparison_ids": [c.comparison_id for c in bundle.ab_comparisons],
                "media_stats": media_stats,
                "creative_observations": creative_notes,
            },
            "calculated_candidates": [c.model_dump() for c in candidates],
            "deterministic_baseline": {
                "allocations": [a.model_dump() for a in base_allocs],
                "unallocated_budget_usd": base_unalloc,
            },
            "model_calls": call_logs,
            "validation_notes": val_notes,
            "plan": plan.model_dump(),
            "csv_row": plan.to_csv_dict(),
        }

        trace_path = self.traces_dir / f"{req.case_id}.json"
        trace_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
        return trace

    def process_batch(
        self,
        requests: list[MarketingRequest],
        toolkit: EvidenceToolkit,
        use_checkpoint: bool = True,
        refresh_case_ids: Optional[set[str]] = None,
    ) -> list[dict[str, Any]]:
        """Reason over independent cases together and retry only invalid/missing cases."""
        if not requests:
            return []
        refresh_case_ids = refresh_case_ids or set()
        if len(requests) == 1:
            return [
                self.process_request(
                    requests[0],
                    toolkit=toolkit,
                    use_checkpoint=(
                        use_checkpoint and requests[0].case_id not in refresh_case_ids
                    ),
                )
            ]
        if not 2 <= len(requests) <= 5:
            raise ValueError("A Gemini batch must contain between 2 and 5 cases.")
        if len({req.case_id for req in requests}) != len(requests):
            raise ValueError("A Gemini batch cannot contain duplicate case IDs.")

        traces: dict[str, dict[str, Any]] = {}
        contexts: dict[str, dict[str, Any]] = {}
        for req in requests:
            cached = (
                self.load_cached_trace(req)
                if use_checkpoint and req.case_id not in refresh_case_ids
                else None
            )
            if cached is not None:
                cached["resumed_from_checkpoint"] = True
                traces[req.case_id] = cached
                continue

            started = time.perf_counter()
            bundle = toolkit.retrieve_case_evidence(req)
            candidates, rules = evaluate_candidates(bundle)
            baseline_allocations, baseline_unallocated = compute_recommended_allocations(
                bundle, candidates, rules
            )
            ab_summaries = evaluate_ab_comparison_arms(bundle)
            test_hint = compute_test_feasibility_hint(
                req, baseline_unallocated, candidates
            )
            creative_notes, media_stats = self.media_inspector.inspect_case_media(
                bundle, toolkit
            )
            contexts[req.case_id] = {
                "request": req,
                "started": started,
                "bundle": bundle,
                "candidates": candidates,
                "rules": rules,
                "baseline_allocations": baseline_allocations,
                "baseline_unallocated": baseline_unallocated,
                "ab_summaries": ab_summaries,
                "test_hint": test_hint,
                "creative_notes": creative_notes,
                "media_stats": media_stats,
            }

        if not contexts:
            return [traces[req.case_id] for req in requests]
        if len(contexts) == 1:
            req = next(ctx["request"] for ctx in contexts.values())
            traces[req.case_id] = self.process_request(
                req, toolkit=toolkit, use_checkpoint=False
            )
            return [traces[req.case_id] for req in requests]

        case_payloads = [
            build_case_payload_dict(
                bundle=ctx["bundle"],
                candidates=ctx["candidates"],
                rules=ctx["rules"],
                baseline_allocations=ctx["baseline_allocations"],
                baseline_unallocated=ctx["baseline_unallocated"],
                ab_summaries=ctx["ab_summaries"],
                creative_notes=ctx["creative_notes"],
                test_hint=ctx["test_hint"],
            )
            for ctx in contexts.values()
        ]

        batch_logs: list[dict[str, Any]] = []
        reasoning_by_case: dict[str, AgentReasoningOutput] = {}
        retry_reasons: dict[str, str] = {}
        batch_error: Optional[str] = None
        try:
            response, batch_logs = self._reason_batch_with_gemini(
                list(contexts.values()), case_payloads
            )
            requested_case_ids = set(contexts)
            unexpected_case_ids = {
                result.case_id
                for result in response.results
                if result.case_id not in requested_case_ids
            }
            if unexpected_case_ids:
                raise ValueError(
                    "Batch response included unknown case IDs: "
                    + ", ".join(sorted(unexpected_case_ids))
                )
            occurrences: dict[str, int] = {}
            for result in response.results:
                occurrences[result.case_id] = occurrences.get(result.case_id, 0) + 1
            for case_id, ctx in contexts.items():
                matches = [
                    result for result in response.results if result.case_id == case_id
                ]
                if len(matches) != 1 or occurrences.get(case_id) != 1:
                    retry_reasons[case_id] = (
                        f"Expected exactly one result for {case_id}; received {len(matches)}."
                    )
                    continue
                reasoning = AgentReasoningOutput.model_validate(
                    matches[0].model_dump(exclude={"case_id"})
                )
                errors = self._validate_reasoning_output(
                    ctx["request"],
                    ctx["bundle"],
                    ctx["candidates"],
                    reasoning,
                    ctx["test_hint"],
                )
                if not errors:
                    reasoning_by_case[case_id] = reasoning
                else:
                    retry_reasons[case_id] = "; ".join(errors)
        except DailyQuotaExhaustedError:
            raise
        except Exception as exc:
            batch_error = f"{type(exc).__name__}: {exc}"

        first_success = next(iter(reasoning_by_case), None)
        for case_id, reasoning in reasoning_by_case.items():
            ctx = contexts[case_id]
            traces[case_id] = self._save_reasoned_case(
                ctx,
                reasoning,
                batch_logs if case_id == first_success else [],
                [f"Batch response rejected for other cases; only those cases were retried individually."]
                if batch_error
                else [],
            )

        for case_id, ctx in contexts.items():
            if case_id in reasoning_by_case:
                continue
            prompt = build_case_prompt(
                bundle=ctx["bundle"],
                candidates=ctx["candidates"],
                rules=ctx["rules"],
                baseline_allocations=ctx["baseline_allocations"],
                baseline_unallocated=ctx["baseline_unallocated"],
                ab_summaries=ctx["ab_summaries"],
                creative_notes=ctx["creative_notes"],
                test_hint=ctx["test_hint"],
            )
            retry_reason = retry_reasons.get(case_id)
            if retry_reason:
                prompt += (
                    "\n\nThe result for this case in the previous batch failed "
                    "independent validation. Correct only this case: "
                    + retry_reason
                )
            reasoning, call_logs, val_notes = self._reason_with_gemini(
                req=ctx["request"],
                prompt=prompt,
                bundle=ctx["bundle"],
                candidates=ctx["candidates"],
                test_hint=ctx["test_hint"],
            )
            if batch_error:
                val_notes.insert(
                    0,
                    f"Batch response unusable; retried this case individually: {batch_error}",
                )
            elif retry_reason:
                val_notes.insert(
                    0,
                    f"Batch result failed case-specific validation; retried only this case: "
                    f"{retry_reason}",
                )
            traces[case_id] = self._save_reasoned_case(
                ctx,
                reasoning,
                batch_logs + call_logs if not first_success else call_logs,
                val_notes,
            )
            if first_success is None:
                first_success = case_id

        return [traces[req.case_id] for req in requests]

    def _validate_reasoning_output(
        self,
        req: MarketingRequest,
        bundle: CaseEvidenceBundle,
        candidates: list[Any],
        reasoning: AgentReasoningOutput,
        test_hint: Optional[dict[str, Any]] = None,
    ) -> list[str]:
        """Check model output against only this case's evidence and deterministic limits."""
        allocations = [
            Allocation(
                ad_variant_id=item.ad_variant_id,
                scope=ScopeRef(scope_id=item.scope.scope_id),
                allocation_usd=normalize_number(item.allocation_usd, 2),
            )
            for item in reasoning.allocations
        ]
        unallocated = round(
            req.budget_usd - sum(float(item.allocation_usd) for item in allocations), 2
        )
        errors = validate_plan_constraints(bundle, candidates, allocations, unallocated)

        deliveries = list(bundle.deliveries) + list(bundle.referenced_deliveries)
        for comparison in bundle.ab_comparisons:
            for arm in comparison.arms:
                deliveries.extend(arm.deliveries)
        allowed_sources = {req.case_id, req.campaign_id}
        allowed_sources.update(scope.scope_id for scope in bundle.scopes)
        allowed_sources.update(limit.limit_id for limit in bundle.active_ad_limits)
        allowed_sources.update(limit.limit_id for limit in bundle.inactive_ad_limits)
        allowed_sources.update(ad.ad_id for ad in bundle.peer_ads)
        allowed_ads = {ad.ad_id for ad in bundle.peer_ads}
        video_ranges: dict[str, str] = {}
        for delivery in deliveries:
            allowed_sources.update(
                (delivery.delivery_id, delivery.scope_id, delivery.ad_id)
            )
            allowed_ads.add(delivery.ad_id)
            if delivery.primary_outcome:
                allowed_sources.add(delivery.primary_outcome.report_id)
            allowed_sources.update(
                report.report_id for report in delivery.operational_outcomes
            )
            allowed_sources.update(
                report.report_id for report in delivery.funnel_reports
            )
            if delivery.secondary_report:
                allowed_sources.add(delivery.secondary_report.report_id)
            allowed_sources.update(
                report.report_id
                for report in delivery.all_secondary_reports.values()
            )
            for segment in delivery.video_segments:
                allowed_sources.add(segment.segment_report_id)
                video_ranges[segment.segment_report_id] = segment.timestamp_range
        comparison_map = {
            comparison.comparison_id: comparison
            for comparison in bundle.ab_comparisons
        }
        for comparison in bundle.ab_comparisons:
            allowed_sources.add(comparison.comparison_id)
            allowed_sources.update(arm.arm_id for arm in comparison.arms)

        for evidence_ref in reasoning.evidence_refs:
            if evidence_ref.source_id not in allowed_sources:
                errors.append(
                    f"Evidence source {evidence_ref.source_id} is outside {req.case_id}"
                )
        for recommendation in reasoning.creative_recommendations:
            if (
                recommendation.ad_variant_id
                and recommendation.ad_variant_id not in allowed_ads
            ):
                errors.append(
                    f"Creative recommendation uses unknown ad {recommendation.ad_variant_id}"
                )
            if (
                recommendation.source_id
                and recommendation.source_id not in allowed_sources
            ):
                errors.append(
                    f"Creative source {recommendation.source_id} is outside {req.case_id}"
                )
            if recommendation.source_id in video_ranges and (
                recommendation.reference != video_ranges[recommendation.source_id]
            ):
                errors.append(
                    f"Video reference for {recommendation.source_id} must equal "
                    f"the exact timestamp {video_ranges[recommendation.source_id]!r}"
                )

        for comparison in reasoning.comparisons:
            if comparison.status == "analyzed":
                source = comparison_map.get(comparison.comparison_id)
                if source is None:
                    errors.append(
                        f"Analyzed comparison {comparison.comparison_id} is unavailable "
                        f"for {req.case_id}"
                    )
                elif set(comparison.arms) != {
                    arm.arm_id for arm in source.arms
                }:
                    errors.append(
                        f"Analyzed comparison {comparison.comparison_id} arms must "
                        f"match exact IDs {sorted(arm.arm_id for arm in source.arms)}"
                    )
            elif (
                comparison.comparison_id is not None
                or len(comparison.arms) < 2
                or not comparison.varied
                or not comparison.held_fixed
                or not comparison.decision_rule
            ):
                errors.append("Proposed comparison has an invalid or incomplete design")

            if test_hint is None and any(
                value is not None
                for value in (
                    comparison.estimated_cost_usd,
                    comparison.available_for_test_usd,
                    comparison.fits_budget,
                    comparison.fits_deadline,
                )
            ):
                errors.append(
                    "Comparison test-feasibility fields require stated test prices"
                )
            elif test_hint is not None and comparison.status == "proposed":
                if (
                    not _same_number(
                        comparison.estimated_cost_usd,
                        test_hint["estimated_cost_usd"],
                    )
                    or not _same_number(
                        comparison.available_for_test_usd,
                        test_hint["available_for_test_usd"],
                    )
                    or comparison.fits_budget != test_hint["fits_budget"]
                    or (
                        test_hint["fits_deadline"] is not None
                        and comparison.fits_deadline != test_hint["fits_deadline"]
                    )
                ):
                    errors.append(
                        "Proposed test feasibility does not match the request constraints"
                    )
        return errors

    def _save_reasoned_case(
        self,
        context: dict[str, Any],
        reasoning_out: AgentReasoningOutput,
        call_logs: list[dict[str, Any]],
        val_notes: list[str],
    ) -> dict[str, Any]:
        """Validate and checkpoint one case without using evidence from its batch peers."""
        req = context["request"]
        bundle = context["bundle"]
        candidates = context["candidates"]
        final_allocations = [
            Allocation(
                ad_variant_id=allocation.ad_variant_id,
                scope=ScopeRef(scope_id=allocation.scope.scope_id),
                allocation_usd=normalize_number(allocation.allocation_usd, 2),
            )
            for allocation in reasoning_out.allocations
        ]
        final_unallocated = normalize_number(
            round(
                req.budget_usd
                - sum(float(allocation.allocation_usd) for allocation in final_allocations),
                2,
            ),
            2,
        )
        errors = validate_plan_constraints(
            bundle, candidates, final_allocations, float(final_unallocated)
        )
        if errors:
            raise RuntimeError(
                f"Constraint validation failed for {req.case_id}: {errors}"
            )
        plan = CampaignPlan(
            case_id=req.case_id,
            allocations=final_allocations,
            unallocated_budget_usd=final_unallocated,
            decision_metrics=[candidate.decision_metric for candidate in candidates],
            creative_recommendations=[
                CreativeRecommendation(**item.model_dump())
                for item in reasoning_out.creative_recommendations
            ],
            comparisons=[
                ComparisonEntry(
                    status=item.status,
                    comparison_id=item.comparison_id,
                    arms=item.arms,
                    varied=item.varied,
                    held_fixed=item.held_fixed,
                    finding=item.finding,
                    decision_rule=item.decision_rule,
                    estimated_cost_usd=normalize_number(item.estimated_cost_usd, 2)
                    if item.estimated_cost_usd is not None
                    else None,
                    available_for_test_usd=normalize_number(
                        item.available_for_test_usd, 2
                    )
                    if item.available_for_test_usd is not None
                    else None,
                    fits_budget=item.fits_budget,
                    fits_deadline=item.fits_deadline,
                )
                for item in reasoning_out.comparisons
            ],
            evidence_refs=[
                EvidenceRef(**item.model_dump())
                for item in reasoning_out.evidence_refs
            ],
            rationale=reasoning_out.rationale,
        )
        trace = {
            "status": "ok",
            "resumed_from_checkpoint": False,
            "cache_key": self._case_cache_key(req),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.perf_counter() - context["started"], 3),
            "request": req.model_dump(),
            "retrieved_evidence_summary": {
                "brief_file": bundle.brief.file_path if bundle.brief else None,
                "scope_ids": [scope.scope_id for scope in bundle.scopes],
                "delivery_ids": [delivery.delivery_id for delivery in bundle.deliveries],
                "referenced_delivery_ids": [
                    delivery.delivery_id for delivery in bundle.referenced_deliveries
                ],
                "active_ad_limit_ids": [
                    limit.limit_id for limit in bundle.active_ad_limits
                ],
                "inactive_ad_limit_ids": [
                    limit.limit_id for limit in bundle.inactive_ad_limits
                ],
                "ab_comparison_ids": [
                    comparison.comparison_id for comparison in bundle.ab_comparisons
                ],
                "media_stats": context["media_stats"],
                "creative_observations": context["creative_notes"],
            },
            "calculated_candidates": [
                candidate.model_dump() for candidate in candidates
            ],
            "deterministic_baseline": {
                "allocations": [
                    allocation.model_dump()
                    for allocation in context["baseline_allocations"]
                ],
                "unallocated_budget_usd": context["baseline_unallocated"],
            },
            "model_calls": call_logs,
            "validation_notes": val_notes,
            "plan": plan.model_dump(),
            "csv_row": plan.to_csv_dict(),
        }
        trace_path = self.traces_dir / f"{req.case_id}.json"
        trace_path.write_text(
            json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return trace

    def _reason_batch_with_gemini(
        self,
        contexts: list[dict[str, Any]],
        case_payloads: list[dict[str, Any]],
    ) -> tuple[BatchReasoningResponse, list[dict[str, Any]]]:
        """Request one isolated structured result per case with bounded transport retries."""
        prompt = build_batch_prompt(case_payloads)
        estimated_tokens = max(500, len(prompt) // 3 + 1_000)
        if estimated_tokens > self.tpm_limit:
            raise ValueError(
                f"Batch prompt estimate ({estimated_tokens}) exceeds the configured TPM cap "
                f"({self.tpm_limit}); reduce the batch size."
            )
        case_ids = [context["request"].case_id for context in contexts]
        call_logs: list[dict[str, Any]] = []
        for attempt in range(5):
            self.rate_limiter.acquire(estimated_tokens)
            self.daily_call_budget.acquire()
            started = time.perf_counter()
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=BATCH_PLANNER_SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=BatchReasoningResponse,
                        temperature=0.1,
                    ),
                )
            except Exception as exc:
                elapsed = round(time.perf_counter() - started, 3)
                error = _redact_sensitive_text(f"{type(exc).__name__}: {exc}")
                record = UsageRecord(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    provider="google",
                    model=self.model_name,
                    call_type="batch_reasoning",
                    case_id=",".join(case_ids),
                    media_path=None,
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    latency_s=elapsed,
                    status="error",
                    error=error,
                )
                self._append_usage_record(record)
                call_logs.append(record.__dict__)
                if _is_daily_quota_error(error):
                    raise DailyQuotaExhaustedError(
                        f"Daily Gemini quota exhausted during batch reasoning: {error}"
                    ) from exc
                if _is_transient_error(error) and attempt < 4:
                    time.sleep((2.0**attempt) * 2.5 + random.uniform(0.2, 1.0))
                    continue
                raise RuntimeError(
                    f"Batch reasoning failed for {','.join(case_ids)}: {error}"
                ) from exc
            elapsed = round(time.perf_counter() - started, 3)
            input_tokens, output_tokens, total_tokens = _extract_tokens(response)
            self.rate_limiter.record_actual_tokens(estimated_tokens, total_tokens)
            record = UsageRecord(
                timestamp=datetime.now(timezone.utc).isoformat(),
                provider="google",
                model=self.model_name,
                call_type="batch_reasoning",
                case_id=",".join(case_ids),
                media_path=None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
                latency_s=elapsed,
                status="ok",
            )
            self._append_usage_record(record)
            call_logs.append(record.__dict__)
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, BatchReasoningResponse):
                return parsed, call_logs
            return (
                BatchReasoningResponse.model_validate_json(
                    (response.text or "").strip()
                ),
                call_logs,
            )
        raise RuntimeError(f"Batch reasoning retries exhausted for {','.join(case_ids)}")

    def _reason_with_gemini(
        self,
        req: MarketingRequest,
        prompt: str,
        bundle: CaseEvidenceBundle,
        candidates: list[Any],
        test_hint: Optional[dict[str, Any]] = None,
    ) -> tuple[AgentReasoningOutput, list[dict[str, Any]], list[str]]:
        """Call Gemini structured output with bounded transient + schema/constraint retries."""
        call_logs: list[dict[str, Any]] = []
        val_notes: list[str] = []
        current_prompt = prompt

        max_api_retries = 4
        max_regen_attempts = 2
        api_attempts = 0
        regen_attempts = 0

        while True:
            est_tokens = max(500, len(current_prompt) // 3 + 1_000)
            if est_tokens > self.tpm_limit:
                raise ValueError(
                    f"Prompt estimate ({est_tokens}) exceeds the configured TPM cap "
                    f"({self.tpm_limit})."
                )
            self.daily_call_budget.acquire()
            self.rate_limiter.acquire(est_tokens)
            t0 = time.perf_counter()
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=current_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=PLANNER_SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=AgentReasoningOutput,
                        temperature=0.1,
                    ),
                )
                elapsed = round(time.perf_counter() - t0, 3)
                inp, out, tot = _extract_tokens(response)
                self.rate_limiter.record_actual_tokens(est_tokens, tot)
                rec = UsageRecord(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    provider="google",
                    model=self.model_name,
                    call_type="case_reasoning",
                    case_id=req.case_id,
                    media_path=None,
                    input_tokens=inp,
                    output_tokens=out,
                    total_tokens=tot,
                    latency_s=elapsed,
                    status="ok",
                )
                self._append_usage_record(rec)
                call_logs.append(rec.__dict__)

                parsed_obj = getattr(response, "parsed", None)
                if isinstance(parsed_obj, AgentReasoningOutput):
                    reasoning_out = parsed_obj
                else:
                    reasoning_out = AgentReasoningOutput.model_validate_json((response.text or "").strip())

                errs = self._validate_reasoning_output(
                    req,
                    bundle,
                    candidates,
                    reasoning_out,
                    test_hint,
                )
                if not errs:
                    return reasoning_out, call_logs, val_notes

                val_notes.append(f"Regeneration triggered due to constraint violations: {errs}")
                if regen_attempts >= max_regen_attempts:
                    raise RuntimeError(f"Constraint violations persisted for {req.case_id}: {errs}")
                regen_attempts += 1
                current_prompt = (
                    prompt
                    + "\n\nCORRECTION REQUIRED: Your previous allocations failed deterministic validation:\n"
                    + json.dumps(errs)
                    + "\nReturn corrected JSON satisfying all eligibility, secondary-limit, and cap constraints."
                )

            except DailyQuotaExhaustedError:
                raise
            except Exception as e:
                elapsed = round(time.perf_counter() - t0, 3)
                err_str = _redact_sensitive_text(f"{type(e).__name__}: {e}")
                if "Constraint violations persisted" in err_str:
                    raise

                # Distinguish API transport/rate errors vs JSON validation errors
                if _is_daily_quota_error(err_str):
                    rec = UsageRecord(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        provider="google",
                        model=self.model_name,
                        call_type="case_reasoning",
                        case_id=req.case_id,
                        media_path=None,
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        latency_s=elapsed,
                        status="error",
                        error=err_str,
                    )
                    self._append_usage_record(rec)
                    call_logs.append(rec.__dict__)
                    raise DailyQuotaExhaustedError(
                        f"Daily Gemini quota exhausted on {req.case_id}: {err_str}"
                    ) from e

                if _is_transient_error(err_str):
                    rec = UsageRecord(
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        provider="google",
                        model=self.model_name,
                        call_type="case_reasoning",
                        case_id=req.case_id,
                        media_path=None,
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        latency_s=elapsed,
                        status="error",
                        error=err_str,
                    )
                    self._append_usage_record(rec)
                    call_logs.append(rec.__dict__)
                    if api_attempts < max_api_retries:
                        delay = (2.0 ** api_attempts) * 2.5 + random.uniform(0.2, 1.0)
                        time.sleep(delay)
                        api_attempts += 1
                        continue
                    raise RuntimeError(f"API retries exhausted for {req.case_id}: {err_str}") from e

                if "400 invalid_argument" in err_str.lower():
                    raise RuntimeError(f"Non-retryable Gemini 400 INVALID_ARGUMENT on {req.case_id}: {err_str}") from e

                # Otherwise likely schema/JSON parsing issue -> bounded regeneration
                val_notes.append(f"Schema/JSON regeneration triggered: {err_str}")
                if regen_attempts < max_regen_attempts:
                    regen_attempts += 1
                    current_prompt = (
                        prompt
                        + f"\n\nPREVIOUS OUTPUT INVALID ({err_str}). Return valid JSON matching the exact schema."
                    )
                    continue
                raise RuntimeError(f"Invalid model output persisted for {req.case_id}: {err_str}") from e
