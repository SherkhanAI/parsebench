"""Self-contained single-file HTML report builder for parsebench.

Generates a warm editorial paper report (`report.html`) that works directly
over `file://` with zero external CDN dependencies:
  - Tab 1: Leaderboard & interactive SVG Pareto Frontier + Winner recommendation
  - Tab 2: Side-by-Side A vs B inspector with Ground Truth tab & lightbox zoom
  - Tab 3: Blind Human A/B Arena with localStorage persistence & Elo ranking
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

from parsebench.schema import ComboSpec, PageMeta, RunRecord

_PLACEHOLDER_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 600 800'>"
    "<rect width='600' height='800' fill='%23f4ece2'/>"
    "<rect x='28' y='28' width='544' height='744' rx='12' fill='none' stroke='%23d2c0ab' stroke-width='2' stroke-dasharray='8 8'/>"
    "<text x='300' y='392' text-anchor='middle' font-family='system-ui,sans-serif' font-size='20' fill='%237a7066'>Image not found on disk</text>"
    "</svg>"
)


def _encode_image_data_uri(img_path: Path, max_width: int = 1000, quality: int = 78) -> str:
    """Resize page image to <= max_width px and encode as compact inline JPEG data URI."""
    if not img_path.exists() or not img_path.is_file():
        return _PLACEHOLDER_SVG
    try:
        with Image.open(img_path) as raw:
            if raw.mode in ("RGBA", "LA") or (raw.mode == "P" and "transparency" in raw.info):
                rgba = raw.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                img = bg
            else:
                img = raw.convert("RGB")

            if img.width > max_width:
                ratio = max_width / float(img.width)
                new_h = max(1, int(round(img.height * ratio)))
                img = img.resize((max_width, new_h), Image.Resampling.LANCZOS)

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return _PLACEHOLDER_SVG


def _normalize_flag(flag: str) -> str:
    """Map verbose health flag string like 'loop (zlib=0.12, rep4=0.71)' -> 'loop'."""
    token = flag.strip().split(" ", 1)[0].split("(", 1)[0].strip().lower()
    if token.startswith("truncated"):
        return "truncated"
    if token.startswith("num_drop"):
        return "num_drop"
    if token.startswith("empty"):
        return "empty"
    if token.startswith("low_cyr"):
        return "low_cyrillic"
    if token.startswith("garbage"):
        return "garbage"
    return token or "flag"


def _mean(vals: list[float]) -> float | None:
    if not vals:
        return None
    return round(sum(vals) / len(vals), 1)


def _mean2(vals: list[float]) -> float | None:
    if not vals:
        return None
    return round(sum(vals) / len(vals), 2)


def _load_manifest(work_dir: Path) -> list[PageMeta]:
    manifest_path = work_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found in {work_dir}")
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in {manifest_path}")
    pages: list[PageMeta] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        # Fill optional fields defensively if manifest came from an external tool
        data = {
            "width": 0,
            "height": 0,
            "image_sha256": "",
            "page_type": "digital-clean" if item.get("gt_text") else "scanned",
            **item,
        }
        pages.append(PageMeta.model_validate(data))
    return pages


def _load_combos(work_dir: Path) -> list[ComboSpec]:
    combos_path = work_dir / "combos.json"
    combos: list[ComboSpec] = []
    seen: set[str] = set()
    if combos_path.exists():
        raw = json.loads(combos_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                spec = ComboSpec.model_validate(item)
                if spec.id not in seen:
                    combos.append(spec)
                    seen.add(spec.id)

    # Also discover any extra combo directories in runs/ not listed in combos.json
    runs_dir = work_dir / "runs"
    if runs_dir.exists() and runs_dir.is_dir():
        for sub in sorted(runs_dir.iterdir()):
            if sub.is_dir() and sub.name not in seen:
                combos.append(
                    ComboSpec(
                        id=sub.name,
                        label=sub.name,
                        dla="none",
                        rectify="none",
                        adapter="mlx_vlm",
                        model_id=sub.name,
                    )
                )
                seen.add(sub.name)
    return combos


def _load_runs(
    work_dir: Path,
    combos: list[ComboSpec],
    pages: list[PageMeta],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load runs/<combo_id>/<page_id>.json into nested dict[combo_id][page_id]."""
    runs_root = work_dir / "runs"
    page_ids = {p.page_id for p in pages}
    out: dict[str, dict[str, dict[str, Any]]] = {c.id: {} for c in combos}

    for combo in combos:
        cdir = runs_root / combo.id
        if not cdir.exists() or not cdir.is_dir():
            continue
        for page in pages:
            rpath = cdir / f"{page.page_id}.json"
            if not rpath.exists():
                continue
            try:
                raw = json.loads(rpath.read_text(encoding="utf-8"))
                raw.setdefault("combo_id", combo.id)
                raw.setdefault("combo_hash", combo.cache_hash())
                raw.setdefault("page_id", page.page_id)
                raw.setdefault("page_sha256", page.image_sha256)
                rec = RunRecord.model_validate(raw)
                out[combo.id][page.page_id] = {
                    "combo_id": rec.combo_id,
                    "page_id": rec.page_id,
                    "status": rec.status,
                    "error": rec.error,
                    "elapsed_s": round(float(rec.elapsed_s), 2),
                    "dla_ms": round(float(rec.dla_ms), 1),
                    "gen_tokens": int(rec.gen_tokens),
                    "gen_tps": round(float(rec.gen_tps), 1),
                    "peak_ram_gb": round(float(rec.peak_ram_gb), 2) if rec.peak_ram_gb is not None else None,
                    "blocks_count": int(rec.blocks_count),
                    "text": rec.text or "",
                    "scores": {
                        "composite": rec.scores.composite,
                        "one_minus_ned": rec.scores.one_minus_ned,
                        "token_f1": rec.scores.token_f1,
                        "num_f1": rec.scores.num_f1,
                        "diacritic_f1": rec.scores.diacritic_f1,
                    },
                    "health": {
                        "health_score": round(float(rec.health.health_score), 1),
                        "flags": list(rec.health.flags),
                        "short_flags": [_normalize_flag(f) for f in rec.health.flags],
                        "loop_detected": bool(rec.health.loop_detected),
                        "num_count": int(rec.health.num_count),
                        "zlib_ratio": round(float(rec.health.zlib_ratio), 3),
                        "ngram4_repeat_ratio": round(float(rec.health.ngram4_repeat_ratio), 3),
                        "foreign_leak_ratio": round(float(rec.health.foreign_leak_ratio), 3),
                        "target_script_ratio": round(float(rec.health.target_script_ratio), 3),
                        "empty_or_refusal": bool(rec.health.empty_or_refusal),
                        "truncated": bool(rec.health.truncated),
                        "consensus_num_anomaly": bool(rec.health.consensus_num_anomaly),
                    },
                }
            except Exception as exc:
                out[combo.id][page.page_id] = {
                    "combo_id": combo.id,
                    "page_id": page.page_id,
                    "status": "error",
                    "error": f"Failed to parse run JSON: {exc}",
                    "elapsed_s": 0.0,
                    "dla_ms": 0.0,
                    "gen_tokens": 0,
                    "gen_tps": 0.0,
                    "peak_ram_gb": None,
                    "blocks_count": 0,
                    "text": "",
                    "scores": {
                        "composite": None,
                        "one_minus_ned": None,
                        "token_f1": None,
                        "num_f1": None,
                        "diacritic_f1": None,
                    },
                    "health": {
                        "health_score": 0.0,
                        "flags": ["parse_error"],
                        "short_flags": ["error"],
                        "loop_detected": False,
                        "num_count": 0,
                    },
                }

        # Ignore unknown extra page files cleanly; manifest drives ordering
        out[combo.id] = {pid: rec for pid, rec in out[combo.id].items() if pid in page_ids}
    return out


def _compute_pareto_ids(rows: list[dict[str, Any]], metric_key: str) -> set[str]:
    """Compute non-dominated Pareto frontier maximizing metric_key and minimizing avg_time_s."""
    pts = [
        r
        for r in rows
        if r["pages_ok"] > 0 and r.get(metric_key) is not None and r.get("avg_time_s") is not None
    ]
    pareto: set[str] = set()
    for a in pts:
        a_score = float(a[metric_key])
        a_time = float(a["avg_time_s"])
        dominated = False
        for b in pts:
            if b["id"] == a["id"]:
                continue
            b_score = float(b[metric_key])
            b_time = float(b["avg_time_s"])
            if b_score >= a_score and b_time <= a_time and (b_score > a_score or b_time < a_time):
                dominated = True
                break
        if not dominated:
            pareto.add(a["id"])
    return pareto


def _build_leaderboard(
    combos: list[ComboSpec],
    pages: list[PageMeta],
    runs: dict[str, dict[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], bool, str | None]:
    """Aggregate per-combo leaderboard rows, determine GT availability, and pick Winner."""
    has_gt = any(bool(p.gt_text and p.gt_text.strip()) for p in pages)
    n_pages = len(pages)
    rows: list[dict[str, Any]] = []

    for combo in combos:
        crecs = [runs[combo.id][p.page_id] for p in pages if p.page_id in runs.get(combo.id, {})]
        ok_recs = [r for r in crecs if r["status"] == "ok"]
        err_recs = [r for r in crecs if r["status"] != "ok"]

        comp_vals = [float(r["scores"]["composite"]) for r in ok_recs if r["scores"]["composite"] is not None]
        ned_vals = [float(r["scores"]["one_minus_ned"]) for r in ok_recs if r["scores"]["one_minus_ned"] is not None]
        tok_vals = [float(r["scores"]["token_f1"]) for r in ok_recs if r["scores"]["token_f1"] is not None]
        num_vals = [float(r["scores"]["num_f1"]) for r in ok_recs if r["scores"]["num_f1"] is not None]
        diac_vals = [float(r["scores"]["diacritic_f1"]) for r in ok_recs if r["scores"]["diacritic_f1"] is not None]
        health_vals = [float(r["health"]["health_score"]) for r in ok_recs]
        time_vals = [float(r["elapsed_s"]) for r in ok_recs]
        dla_vals = [float(r["dla_ms"]) for r in ok_recs]
        tps_vals = [float(r["gen_tps"]) for r in ok_recs if r["gen_tps"] > 0]
        ram_vals = [float(r["peak_ram_gb"]) for r in ok_recs if r["peak_ram_gb"] is not None]

        flag_counts: dict[str, int] = {}
        flag_examples: dict[str, list[str]] = {}
        flagged_pages = 0
        for r in ok_recs:
            raw_flags = r["health"].get("flags") or []
            if raw_flags:
                flagged_pages += 1
            for f in raw_flags:
                short = _normalize_flag(f)
                flag_counts[short] = flag_counts.get(short, 0) + 1
                flag_examples.setdefault(short, []).append(f"{r['page_id']}: {f}")
        if err_recs:
            flag_counts["error"] = len(err_recs)
            flag_examples["error"] = [f"{r['page_id']}: {r.get('error') or 'error'}" for r in err_recs]

        knobs_short: list[str] = []
        if "max_soft_tokens" in combo.knobs:
            knobs_short.append(f"{combo.knobs['max_soft_tokens']} vis-tok")
        if "repetition_penalty" in combo.knobs:
            knobs_short.append(f"rep={combo.knobs['repetition_penalty']}")
        if "max_side" in combo.knobs:
            knobs_short.append(f"{combo.knobs['max_side']}px")

        rows.append(
            {
                "id": combo.id,
                "label": combo.label,
                "dla": combo.dla,
                "rectify": combo.rectify,
                "adapter": combo.adapter,
                "model_id": combo.model_id,
                "knobs": combo.knobs,
                "knobs_short": " · ".join(knobs_short),
                "pages_total": n_pages,
                "pages_ok": len(ok_recs),
                "pages_err": len(err_recs),
                "composite": _mean(comp_vals),
                "one_minus_ned": _mean(ned_vals),
                "token_f1": _mean(tok_vals),
                "num_f1": _mean(num_vals),
                "diacritic_f1": _mean(diac_vals),
                "health": _mean(health_vals),
                "avg_time_s": _mean2(time_vals),
                "avg_dla_ms": round(sum(dla_vals) / len(dla_vals), 0) if dla_vals else 0.0,
                "avg_tps": _mean(tps_vals),
                "peak_ram_gb": round(max(ram_vals), 2) if ram_vals else None,
                "flagged_pages": flagged_pages,
                "flag_counts": flag_counts,
                "flag_examples": flag_examples,
                "pareto": False,
                "is_winner": False,
            }
        )

    # Check if any row actually has GT scores populated
    has_gt_scores = has_gt and any(r["composite"] is not None for r in rows)
    primary_key = "composite" if has_gt_scores else "health"

    pareto_ids = _compute_pareto_ids(rows, primary_key)
    for r in rows:
        r["pareto"] = r["id"] in pareto_ids

    def _rank_key(r: dict[str, Any]) -> tuple[int, float, float, float]:
        has_runs = 1 if r["pages_ok"] > 0 else 0
        primary = float(r[primary_key]) if r[primary_key] is not None else -1.0
        health = float(r["health"]) if r["health"] is not None else -1.0
        neg_time = -(float(r["avg_time_s"]) if r["avg_time_s"] is not None else 99999.0)
        return (has_runs, primary, health, neg_time)

    rows.sort(key=_rank_key, reverse=True)

    winner_id: str | None = None
    if rows and rows[0]["pages_ok"] > 0:
        winner_id = rows[0]["id"]
        rows[0]["is_winner"] = True

    return rows, has_gt_scores, winner_id


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for inline <script> injection (prevents </script> breakouts)."""
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (
        s.replace("</", "<\\/")
        .replace("<!--", "<\\!--")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _make_fingerprint(combos: list[ComboSpec], pages: list[PageMeta]) -> str:
    raw = "|".join(sorted(c.id for c in combos)) + "::" + "|".join(p.page_id for p in pages)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def build_html_report(work_dir: Path, out_html: Path) -> Path:
    """Build a standalone, single-file interactive HTML report from a parsebench work_dir."""
    work_dir = Path(work_dir)
    out_html = Path(out_html)

    pages = _load_manifest(work_dir)
    combos = _load_combos(work_dir)
    runs = _load_runs(work_dir, combos, pages)
    leaderboard, has_gt, winner_id = _build_leaderboard(combos, pages, runs)

    pages_payload: list[dict[str, Any]] = []
    page_type_counts = {"digital-clean": 0, "scanned": 0, "dirty-cmap": 0}
    for p in pages:
        page_type_counts[p.page_type] = page_type_counts.get(p.page_type, 0) + 1
        img_path = work_dir / p.image_relpath
        pages_payload.append(
            {
                "page_id": p.page_id,
                "source_file": p.source_file,
                "page_number": p.page_number,
                "image_relpath": p.image_relpath,
                "image_data_uri": _encode_image_data_uri(img_path, max_width=1000, quality=78),
                "width": p.width,
                "height": p.height,
                "page_type": p.page_type,
                "complexity_score": round(float(p.complexity_score), 1),
                "gt_text": p.gt_text,
                "gt_chars": len(p.gt_text) if p.gt_text else 0,
                "gt_numbers": p.gt_numbers,
                "notes": p.notes,
            }
        )

    payload = {
        "meta": {
            "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "work_dir": work_dir.name or str(work_dir),
            "fingerprint": _make_fingerprint(combos, pages),
            "has_gt": has_gt,
            "winner_id": winner_id,
            "page_count": len(pages),
            "combo_count": len(combos),
            "page_types": page_type_counts,
        },
        "leaderboard": leaderboard,
        "pages": pages_payload,
        "runs": runs,
    }

    html = _render_html(payload)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html


def _render_html(payload: dict[str, Any]) -> str:
    data_json = _safe_json_for_script(payload)
    title_suffix = payload["meta"]["work_dir"]
    return _HTML_TEMPLATE.replace("__TITLE_SUFFIX__", _escape_html(title_suffix)).replace(
        "__REPORT_DATA_JSON__", data_json
    )


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta name="color-scheme" content="light" />
<title>parsebench report · __TITLE_SUFFIX__</title>
<style>
:root {
  --bg: #fbf6ef;
  --surface: #f4ece2;
  --surface-elevated: #fffcf8;
  --surface-hover: #efe4d7;
  --border: #e4d7c7;
  --border-subtle: #ede3d6;
  --border-strong: #cfbda8;

  --ink: #1c1a19;
  --ink-2: #48423d;
  --muted: #786f66;

  --accent: #f08329;
  --accent-hover: #da6e17;
  --accent-ink: #ffffff;
  --accent-soft: #fdecd9;
  --accent-border: #f3bc88;

  --espresso: #232120;
  --espresso-2: #2d2a28;
  --espresso-border: #3b3633;
  --espresso-ink: #f4ede5;
  --espresso-muted: #a69c92;

  --ok: #1d6f4b;
  --ok-soft: #e6f4ec;
  --ok-border: #b6dec7;

  --bad: #b8322c;
  --bad-soft: #fdeceb;
  --bad-border: #f2beb9;

  --warn: #9a5b0c;
  --warn-soft: #fbf0dc;
  --warn-border: #e9cd9b;

  --radius-sm: 8px;
  --radius-md: 12px;
  --radius-lg: 16px;
  --shadow-sm: 0 1px 2px rgba(28, 26, 25, 0.04), 0 4px 12px -4px rgba(28, 26, 25, 0.06);
  --shadow-md: 0 2px 6px rgba(28, 26, 25, 0.05), 0 12px 28px -10px rgba(28, 26, 25, 0.1);

  --sans: ui-sans-serif, -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, system-ui, sans-serif;
  --mono: ui-monospace, "SF Mono", Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  --ease: cubic-bezier(0.23, 1, 0.32, 1);
}

*, *::before, *::after { box-sizing: border-box; margin: 0; }

html {
  font-size: 16px;
  background: var(--bg);
  color: var(--ink);
  -webkit-text-size-adjust: 100%;
}

body {
  min-height: 100dvh;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--sans);
  font-size: 0.9rem;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  overflow-x: clip;
}

::selection { background: var(--accent-soft); color: var(--ink); }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

button, select, input {
  font: inherit;
  color: inherit;
}
button { cursor: pointer; }

.num, td.num, th.num, .kpi-val, .mono {
  font-variant-numeric: tabular-nums;
}
.mono { font-family: var(--mono); }

/* Topbar */
.topbar {
  position: sticky;
  top: 0;
  z-index: 60;
  background: rgba(251, 246, 239, 0.88);
  backdrop-filter: saturate(160%) blur(16px);
  -webkit-backdrop-filter: saturate(160%) blur(16px);
  border-bottom: 1px solid var(--border);
}

.topbar-inner {
  max-width: 1380px;
  margin: 0 auto;
  padding: 0.65rem 1.25rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.9rem;
  flex-wrap: wrap;
}

.brand {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  min-width: 0;
}

.brand-mark {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  background: var(--espresso);
  color: var(--espresso-ink);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  box-shadow: var(--shadow-sm);
}

.brand-text {
  display: flex;
  flex-direction: column;
  line-height: 1.15;
}

.brand-name {
  font-weight: 800;
  font-size: 0.95rem;
  letter-spacing: -0.02em;
}
.brand-name span { color: var(--accent); }

.brand-sub {
  font-family: var(--mono);
  font-size: 0.7rem;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 240px;
}

.tabs {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 3px;
  overflow-x: auto;
  max-width: 100%;
  scrollbar-width: none;
}
.tabs::-webkit-scrollbar { display: none; }

.tab {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  border: 1px solid transparent;
  background: transparent;
  color: var(--ink-2);
  padding: 0.42rem 0.85rem;
  border-radius: 7px;
  font-size: 0.82rem;
  font-weight: 600;
  white-space: nowrap;
  transition: background-color 150ms var(--ease), color 150ms var(--ease), transform 120ms var(--ease);
}
.tab:active { transform: scale(0.98); }
@media (hover: hover) {
  .tab:hover:not(.on) {
    background: var(--surface-hover);
    color: var(--ink);
  }
}
.tab.on {
  background: var(--ink);
  color: var(--bg);
  box-shadow: 0 1px 3px rgba(28, 26, 25, 0.16);
}
.tab .pill-count {
  font-family: var(--mono);
  font-size: 0.68rem;
  font-weight: 700;
  padding: 0.05rem 0.38rem;
  border-radius: 999px;
  background: rgba(28, 26, 25, 0.08);
  color: inherit;
}
.tab.on .pill-count {
  background: rgba(240, 131, 41, 0.24);
  color: #ffc28e;
}

.mode-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.42rem;
  font-family: var(--mono);
  font-size: 0.72rem;
  color: var(--ink-2);
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 0.3rem 0.7rem;
  white-space: nowrap;
}
.mode-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--ok);
}
.mode-dot.scan { background: var(--accent); }

/* Container */
.main {
  max-width: 1380px;
  margin: 0 auto;
  padding: 1.35rem 1.25rem 3.5rem;
}

.panel { display: none; }
.panel.on { display: block; animation: panelIn 180ms var(--ease); }

@keyframes panelIn {
  from { opacity: 0; transform: translateY(4px); }
  to { opacity: 1; transform: translateY(0); }
}

/* Cards */
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 1.25rem;
  box-shadow: var(--shadow-sm);
}
.card + .card { margin-top: 1.1rem; }

.card-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 0.85rem;
  flex-wrap: wrap;
  margin-bottom: 1rem;
}

.card-title {
  font-size: 1.05rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: var(--ink);
}
.card-desc {
  font-size: 0.8rem;
  color: var(--muted);
  margin-top: 0.15rem;
}

/* Winner Hero */
.winner-card {
  position: relative;
  background: linear-gradient(135deg, #f6eee4 0%, #f4ece2 62%, #f9efe1 100%);
  border: 1px solid var(--accent-border);
  overflow: hidden;
}
.winner-card::before {
  content: "";
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  width: 4px;
  background: var(--accent);
}

.winner-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
  gap: 1.25rem;
  align-items: center;
}

.eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  font-family: var(--mono);
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--accent-hover);
}

.winner-title {
  font-size: 1.45rem;
  font-weight: 850;
  letter-spacing: -0.03em;
  line-height: 1.2;
  margin-top: 0.35rem;
  color: var(--ink);
}

.winner-meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.4rem;
  margin-top: 0.55rem;
}

.winner-kpis {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.6rem;
  margin-top: 0.95rem;
}

.kpi-tile {
  background: var(--surface-elevated);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 0.6rem 0.75rem;
}
.kpi-label {
  font-size: 0.7rem;
  font-weight: 600;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.kpi-val {
  font-size: 1.18rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  margin-top: 0.1rem;
  color: var(--ink);
}
.kpi-val.accent { color: var(--accent-hover); }
.kpi-val.ok { color: var(--ok); }
.kpi-sub {
  font-family: var(--mono);
  font-size: 0.68rem;
  color: var(--muted);
  margin-top: 0.1rem;
}

.cmd-box {
  background: var(--espresso);
  border: 1px solid var(--espresso-border);
  border-radius: var(--radius-md);
  padding: 0.9rem 1rem;
  color: var(--espresso-ink);
}
.cmd-label {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  font-family: var(--mono);
  font-size: 0.7rem;
  color: var(--espresso-muted);
  margin-bottom: 0.55rem;
}
.cmd-line {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  background: var(--espresso-2);
  border: 1px solid var(--espresso-border);
  border-radius: 8px;
  padding: 0.62rem 0.75rem;
}
.cmd-line code {
  font-family: var(--mono);
  font-size: 0.79rem;
  color: #fff6ec;
  word-break: break-all;
}
.cmd-line code .prompt-sign {
  color: var(--accent);
  user-select: none;
  margin-right: 0.35rem;
}
.cmd-actions {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-top: 0.65rem;
  flex-wrap: wrap;
}
.cmd-hint {
  font-size: 0.74rem;
  color: var(--espresso-muted);
}

/* Chips & Badges */
.chip {
  display: inline-flex;
  align-items: center;
  gap: 0.28rem;
  font-family: var(--mono);
  font-size: 0.71rem;
  font-weight: 600;
  padding: 0.18rem 0.5rem;
  border-radius: 6px;
  background: var(--surface-elevated);
  border: 1px solid var(--border);
  color: var(--ink-2);
  white-space: nowrap;
}
.chip.accent {
  background: var(--accent-soft);
  border-color: var(--accent-border);
  color: #9e4b08;
}
.chip.ok {
  background: var(--ok-soft);
  border-color: var(--ok-border);
  color: var(--ok);
}
.chip.bad {
  background: var(--bad-soft);
  border-color: var(--bad-border);
  color: var(--bad);
}
.chip.warn {
  background: var(--warn-soft);
  border-color: var(--warn-border);
  color: var(--warn);
}

/* Buttons */
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.4rem;
  border-radius: var(--radius-sm);
  border: 1px solid var(--border-strong);
  background: var(--surface-elevated);
  color: var(--ink);
  font-size: 0.8rem;
  font-weight: 700;
  padding: 0.45rem 0.82rem;
  transition: background-color 140ms var(--ease), border-color 140ms var(--ease), transform 110ms var(--ease);
  white-space: nowrap;
}
.btn:active { transform: scale(0.97); }
@media (hover: hover) {
  .btn:hover:not(:disabled) { background: var(--surface-hover); border-color: #bfa98e; }
}
.btn:disabled { opacity: 0.45; cursor: not-allowed; }

.btn-primary {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--accent-ink);
}
@media (hover: hover) {
  .btn-primary:hover:not(:disabled) { background: var(--accent-hover); border-color: var(--accent-hover); }
}

.btn-dark {
  background: var(--espresso-2);
  border-color: #4b4541;
  color: var(--espresso-ink);
}
@media (hover: hover) {
  .btn-dark:hover:not(:disabled) { background: #3b3633; border-color: #635b56; }
}
.btn-dark.copied {
  background: var(--ok);
  border-color: var(--ok);
  color: #fff;
}

.btn-sm { padding: 0.32rem 0.62rem; font-size: 0.74rem; }

/* Segmented control */
.seg {
  display: inline-flex;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 2px;
  gap: 2px;
}
.seg button {
  border: 0;
  background: transparent;
  color: var(--muted);
  font-size: 0.74rem;
  font-weight: 700;
  padding: 0.3rem 0.65rem;
  border-radius: 6px;
  transition: background-color 140ms var(--ease), color 140ms var(--ease);
}
.seg button.on {
  background: var(--surface-elevated);
  color: var(--ink);
  box-shadow: 0 1px 2px rgba(28, 26, 25, 0.08);
}

/* Pareto Chart */
.pareto-wrap {
  position: relative;
  background: var(--surface-elevated);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 0.75rem 0.75rem 0.5rem;
}
.pareto-svg {
  width: 100%;
  height: auto;
  display: block;
  overflow: visible;
}
.pareto-legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.85rem;
  font-size: 0.75rem;
  color: var(--muted);
  margin-top: 0.55rem;
  padding: 0 0.25rem;
}
.leg-item { display: inline-flex; align-items: center; gap: 0.35rem; }
.leg-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }

.chart-tooltip {
  position: absolute;
  pointer-events: none;
  z-index: 20;
  min-width: 220px;
  max-width: 290px;
  background: var(--espresso);
  color: var(--espresso-ink);
  border: 1px solid var(--espresso-border);
  border-radius: 10px;
  padding: 0.7rem 0.8rem;
  font-size: 0.76rem;
  box-shadow: var(--shadow-md);
  opacity: 0;
  transform: translateY(4px);
  transition: opacity 120ms var(--ease), transform 120ms var(--ease);
}
.chart-tooltip.show { opacity: 1; transform: translateY(0); }
.tt-name { font-weight: 800; color: #fff; font-size: 0.82rem; margin-bottom: 0.25rem; }
.tt-pipe { font-family: var(--mono); font-size: 0.68rem; color: var(--espresso-muted); margin-bottom: 0.45rem; }
.tt-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.28rem 0.65rem; }
.tt-row { display: flex; justify-content: space-between; gap: 0.4rem; font-variant-numeric: tabular-nums; }
.tt-row span:first-child { color: var(--espresso-muted); }
.tt-row b { color: #fff; font-weight: 700; }
.tt-flags { margin-top: 0.45rem; display: flex; flex-wrap: wrap; gap: 0.25rem; }
.tt-hint { margin-top: 0.45rem; font-size: 0.68rem; color: #f6b278; }

/* Table */
.table-wrap {
  overflow-x: auto;
  background: var(--surface-elevated);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
}

table.lb {
  width: 100%;
  border-collapse: collapse;
  min-width: 820px;
}

table.lb th {
  text-align: left;
  font-size: 0.72rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--muted);
  background: #f8f2e9;
  border-bottom: 1px solid var(--border);
  padding: 0.7rem 0.75rem;
  white-space: nowrap;
  user-select: none;
}
table.lb th.sortable { cursor: pointer; }
table.lb th.sortable:hover { color: var(--ink); background: #f2e8da; }
table.lb th.sorted { color: var(--accent-hover); }
table.lb th.num, table.lb td.num { text-align: right; }

table.lb td {
  padding: 0.72rem 0.75rem;
  border-bottom: 1px solid var(--border-subtle);
  vertical-align: middle;
  font-size: 0.84rem;
}
table.lb tbody tr:last-child td { border-bottom: 0; }
table.lb tbody tr {
  cursor: pointer;
  transition: background-color 120ms var(--ease);
}
@media (hover: hover) {
  table.lb tbody tr:hover { background: #fbf4ea; }
}
table.lb tbody tr.winner-row { background: #fef7ee; }
@media (hover: hover) {
  table.lb tbody tr.winner-row:hover { background: #fcefd9; }
}

.combo-cell-name {
  font-weight: 800;
  color: var(--ink);
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.35rem;
}
.combo-cell-sub {
  font-family: var(--mono);
  font-size: 0.7rem;
  color: var(--muted);
  margin-top: 0.16rem;
}

.metric-cell {
  display: inline-flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 0.2rem;
}
.metric-val { font-weight: 800; color: var(--ink); }
.metric-val.muted { font-weight: 500; color: var(--muted); }
.metric-val.good { color: var(--ok); }
.metric-val.bad { color: var(--bad); }

.bar-track {
  width: 58px;
  height: 4px;
  border-radius: 99px;
  background: #eadfce;
  overflow: hidden;
}
.bar-fill {
  height: 100%;
  border-radius: 99px;
  background: var(--accent);
}
.bar-fill.ok { background: var(--ok); }
.bar-fill.bad { background: var(--bad); }

.flags-wrap {
  display: flex;
  flex-wrap: wrap;
  justify-content: flex-end;
  gap: 0.25rem;
  margin-top: 0.25rem;
  max-width: 210px;
  margin-left: auto;
}
.flag-pill {
  display: inline-flex;
  align-items: center;
  font-family: var(--mono);
  font-size: 0.65rem;
  font-weight: 700;
  padding: 0.08rem 0.38rem;
  border-radius: 999px;
  background: var(--bad-soft);
  border: 1px solid var(--bad-border);
  color: var(--bad);
  white-space: nowrap;
}

/* Controls bar (Side-by-Side & Arena) */
.controls-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 0.75rem;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 0.95rem 1.1rem;
  margin-bottom: 1.1rem;
}

.field {
  display: flex;
  flex-direction: column;
  gap: 0.28rem;
  min-width: 180px;
  flex: 1 1 210px;
}
.field label {
  font-size: 0.7rem;
  font-weight: 800;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
}
.select-row {
  display: flex;
  align-items: center;
  gap: 0.35rem;
}

select.ctrl {
  width: 100%;
  min-height: 36px;
  background: var(--surface-elevated);
  border: 1px solid var(--border-strong);
  border-radius: var(--radius-sm);
  padding: 0.42rem 0.65rem;
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--ink);
}

.swap-btn {
  height: 36px;
  align-self: flex-end;
  flex-shrink: 0;
}

/* Side-by-Side overview */
.ab-top {
  display: grid;
  grid-template-columns: minmax(260px, 370px) minmax(0, 1fr);
  gap: 1.1rem;
  margin-bottom: 1.1rem;
}

.preview-card {
  display: flex;
  flex-direction: column;
  gap: 0.7rem;
}

.img-frame {
  position: relative;
  background: #efe6da;
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  overflow: hidden;
  cursor: zoom-in;
  display: flex;
  align-items: center;
  justify-content: center;
  max-height: 440px;
}
.img-frame img {
  display: block;
  width: 100%;
  height: auto;
  max-height: 440px;
  object-fit: contain;
  transition: transform 200ms var(--ease);
}
@media (hover: hover) {
  .img-frame:hover img { transform: scale(1.015); }
}
.zoom-pill {
  position: absolute;
  right: 0.55rem;
  bottom: 0.55rem;
  background: rgba(28, 26, 25, 0.78);
  color: #fff;
  font-family: var(--mono);
  font-size: 0.68rem;
  padding: 0.22rem 0.5rem;
  border-radius: 999px;
  backdrop-filter: blur(6px);
}

.page-meta-list {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
}

.ab-kpi-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.7rem;
}

.ab-kpi-col {
  background: var(--surface-elevated);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 0.9rem;
}
.ab-kpi-col.col-a { border-top: 3px solid var(--accent); }
.ab-kpi-col.col-b { border-top: 3px solid var(--ink); }

.ab-col-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.4rem;
  margin-bottom: 0.65rem;
}
.ab-col-tag {
  font-family: var(--mono);
  font-size: 0.68rem;
  font-weight: 800;
  padding: 0.14rem 0.45rem;
  border-radius: 5px;
}
.ab-col-tag.a { background: var(--accent-soft); color: var(--accent-hover); }
.ab-col-tag.b { background: #ebe4db; color: var(--ink); }

.ab-col-name {
  font-weight: 800;
  font-size: 0.88rem;
  color: var(--ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.kv-list {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.48rem 0.75rem;
}
.kv {
  display: flex;
  flex-direction: column;
}
.kv span {
  font-size: 0.68rem;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.kv b {
  font-size: 0.95rem;
  font-weight: 800;
  font-variant-numeric: tabular-nums;
  color: var(--ink);
}
.delta {
  font-family: var(--mono);
  font-size: 0.68rem;
  font-weight: 700;
  margin-left: 0.25rem;
}
.delta.pos { color: var(--ok); }
.delta.neg { color: var(--bad); }

/* Espresso Output Panes */
.outputs-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  flex-wrap: wrap;
  margin-bottom: 0.8rem;
}

.outputs-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.95rem;
}
.outputs-grid.single {
  grid-template-columns: minmax(0, 1fr);
}

.code-pane {
  background: var(--espresso);
  border: 1px solid var(--espresso-border);
  border-radius: var(--radius-md);
  overflow: hidden;
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.code-pane-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  padding: 0.62rem 0.85rem;
  background: var(--espresso-2);
  border-bottom: 1px solid var(--espresso-border);
  color: var(--espresso-ink);
}
.code-pane-title {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-size: 0.8rem;
  font-weight: 700;
  min-width: 0;
}
.code-pane-title span.label-txt {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.code-pane-meta {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  font-family: var(--mono);
  font-size: 0.69rem;
  color: var(--espresso-muted);
  flex-shrink: 0;
}

.code-pane pre {
  margin: 0;
  padding: 0.9rem 1rem;
  font-family: var(--mono);
  font-size: 0.78rem;
  line-height: 1.58;
  color: var(--espresso-ink);
  overflow: auto;
  max-height: 560px;
  white-space: pre-wrap;
  word-break: break-word;
  tab-size: 2;
}
.code-pane pre.nowrap {
  white-space: pre;
  word-break: normal;
}

.err-banner {
  margin: 0.85rem;
  padding: 0.75rem 0.85rem;
  border-radius: 8px;
  background: rgba(184, 50, 44, 0.18);
  border: 1px solid rgba(242, 190, 185, 0.35);
  color: #ffd7d5;
  font-family: var(--mono);
  font-size: 0.76rem;
}

/* Blind Arena */
.arena-hero {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
}
.arena-controls {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  flex-wrap: wrap;
}

.arena-stage {
  display: grid;
  grid-template-columns: minmax(250px, 340px) minmax(0, 1fr);
  gap: 1.1rem;
  margin-top: 1.1rem;
  align-items: start;
}

.vote-bar {
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  gap: 0.65rem;
  margin-top: 0.95rem;
  background: var(--surface-elevated);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 0.75rem;
}
.vote-btn {
  min-height: 46px;
  font-size: 0.88rem;
  font-weight: 800;
  border-radius: 10px;
  padding: 0.65rem 1rem;
}
.vote-btn.x {
  background: var(--accent);
  border-color: var(--accent);
  color: #fff;
}
.vote-btn.x:hover:not(:disabled) { background: var(--accent-hover); border-color: var(--accent-hover); }
.vote-btn.y {
  background: var(--ink);
  border-color: var(--ink);
  color: var(--bg);
}
.vote-btn.y:hover:not(:disabled) { background: #312d2b; border-color: #312d2b; }
.vote-btn.tie {
  background: var(--surface);
  border-color: var(--border-strong);
  color: var(--ink);
  min-width: 112px;
}

.vote-subbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  flex-wrap: wrap;
  margin-top: 0.6rem;
  font-size: 0.76rem;
  color: var(--muted);
}

.kbd {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-width: 20px;
  padding: 0.04rem 0.32rem;
  font-family: var(--mono);
  font-size: 0.68rem;
  border-radius: 4px;
  background: var(--surface-elevated);
  border: 1px solid var(--border-strong);
  color: var(--ink-2);
}

.reveal-panel {
  margin-top: 1.1rem;
  border-color: var(--accent-border);
  background: #f8f0e6;
}
.reveal-pair-box {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.65rem;
  background: var(--surface-elevated);
  border: 1px solid var(--border);
  border-radius: var(--radius-md);
  padding: 0.75rem 0.9rem;
  margin-bottom: 1rem;
  font-size: 0.83rem;
}

.history-list {
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
  margin-top: 0.85rem;
  max-height: 220px;
  overflow-y: auto;
}
.history-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  background: var(--surface-elevated);
  border: 1px solid var(--border-subtle);
  border-radius: 8px;
  padding: 0.45rem 0.7rem;
  font-size: 0.76rem;
}

/* Toast */
.toast {
  position: fixed;
  right: 1.25rem;
  bottom: 1.25rem;
  z-index: 120;
  background: var(--espresso);
  color: var(--espresso-ink);
  border: 1px solid var(--espresso-border);
  border-radius: 10px;
  padding: 0.62rem 0.95rem;
  font-size: 0.8rem;
  font-weight: 600;
  box-shadow: var(--shadow-md);
  opacity: 0;
  transform: translateY(10px);
  pointer-events: none;
  transition: opacity 160ms var(--ease), transform 160ms var(--ease);
}
.toast.show { opacity: 1; transform: translateY(0); }

/* Lightbox */
.lightbox {
  position: fixed;
  inset: 0;
  z-index: 200;
  background: rgba(20, 18, 17, 0.88);
  backdrop-filter: blur(8px);
  display: none;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 1.25rem;
}
.lightbox.open { display: flex; }
.lightbox-bar {
  width: 100%;
  max-width: 1200px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  margin-bottom: 0.75rem;
  color: var(--espresso-ink);
  font-size: 0.82rem;
}
.lightbox-body {
  max-width: 100%;
  max-height: calc(100dvh - 90px);
  overflow: auto;
  border-radius: 10px;
  background: #141211;
  border: 1px solid var(--espresso-border);
}
.lightbox-body img {
  display: block;
  max-width: 92vw;
  max-height: calc(100dvh - 100px);
  object-fit: contain;
}
.lightbox-body.zoomed img {
  max-width: none;
  max-height: none;
  width: auto;
  height: auto;
}

.empty-state {
  text-align: center;
  padding: 2.2rem 1rem;
  color: var(--muted);
  background: var(--surface-elevated);
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius-md);
}

/* Responsive */
@media (max-width: 980px) {
  .winner-grid { grid-template-columns: 1fr; }
  .ab-top { grid-template-columns: 1fr; }
  .arena-stage { grid-template-columns: 1fr; }
  .outputs-grid { grid-template-columns: 1fr; }
}

@media (max-width: 640px) {
  .topbar-inner { padding: 0.55rem 0.85rem; }
  .main { padding: 0.95rem 0.85rem 2.5rem; }
  .card { padding: 0.95rem; border-radius: var(--radius-md); }
  .winner-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ab-kpi-grid { grid-template-columns: 1fr; }
  .vote-bar { grid-template-columns: 1fr; }
  .mode-badge { display: none; }
  .tab { padding: 0.38rem 0.65rem; font-size: 0.78rem; }
}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">
          <rect x="4" y="3" width="16" height="18" rx="2.5"></rect>
          <path d="M8 8h8M8 12h5" stroke="#f08329"></path>
          <path d="M8 16h8"></path>
        </svg>
      </div>
      <div class="brand-text">
        <div class="brand-name">parse<span>bench</span></div>
        <div class="brand-sub" id="brand-sub">loading…</div>
      </div>
    </div>

    <nav class="tabs" role="tablist" aria-label="Разделы отчёта">
      <button class="tab on" role="tab" aria-selected="true" data-tab="leaderboard">
        Leaderboard &amp; Pareto <span class="pill-count" id="tab-count-combos">0</span>
      </button>
      <button class="tab" role="tab" aria-selected="false" data-tab="ab">
        Side-by-Side A vs B <span class="pill-count" id="tab-count-pages">0</span>
      </button>
      <button class="tab" role="tab" aria-selected="false" data-tab="arena">
        Blind Arena <span class="pill-count" id="tab-count-votes">0</span>
      </button>
    </nav>

    <div class="mode-badge" id="mode-badge">
      <span class="mode-dot" id="mode-dot"></span>
      <span id="mode-label">Eval Report</span>
    </div>
  </div>
</header>

<main class="main">
  <!-- TAB 1: LEADERBOARD & PARETO -->
  <section id="panel-leaderboard" class="panel on" role="tabpanel">
    <div id="winner-mount"></div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Pareto Frontier · Скорость × Качество</h2>
          <p class="card-desc" id="pareto-desc">Чем выше и левее точка, тем быстрее и точнее пайплайн. Клик по точке открывает сравнение с победителем.</p>
        </div>
        <div class="seg" id="pareto-metric-seg" role="group" aria-label="Метрика оси Y"></div>
      </div>
      <div class="pareto-wrap" id="pareto-wrap">
        <svg id="pareto-svg" class="pareto-svg" viewBox="0 0 880 336" role="img" aria-label="Pareto Frontier Scatter Chart"></svg>
        <div class="chart-tooltip" id="pareto-tooltip"></div>
      </div>
      <div class="pareto-legend">
        <span class="leg-item"><i class="leg-dot" style="background:var(--accent)"></i> Winner</span>
        <span class="leg-item"><i class="leg-dot" style="background:var(--ok)"></i> Pareto-Optimal</span>
        <span class="leg-item"><i class="leg-dot" style="background:var(--ink)"></i> Clean Run</span>
        <span class="leg-item"><i class="leg-dot" style="background:var(--bad)"></i> Health Flags / Errors</span>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <div>
          <h2 class="card-title">Leaderboard всех комбинаций</h2>
          <p class="card-desc">Нажмите на заголовок столбца для сортировки или на строку, чтобы открыть детальное сравнение A vs B.</p>
        </div>
        <div class="page-meta-list" id="dataset-chips"></div>
      </div>
      <div class="table-wrap">
        <table class="lb" id="lb-table">
          <thead>
            <tr>
              <th class="sortable" data-sort="label">Combo</th>
              <th class="sortable" data-sort="pipeline">Pipeline (DLA / Rectify)</th>
              <th class="sortable num" data-sort="composite">All ↑</th>
              <th class="sortable num" data-sort="num_f1">Num-F1 ↑</th>
              <th class="sortable num" data-sort="diacritic_f1">Diacritics ↑</th>
              <th class="sortable num" data-sort="health">Health ↑</th>
              <th class="sortable num" data-sort="avg_time_s">с/стр ↓</th>
              <th class="sortable num" data-sort="peak_ram_gb">RAM</th>
            </tr>
          </thead>
          <tbody id="lb-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: SIDE-BY-SIDE A VS B -->
  <section id="panel-ab" class="panel" role="tabpanel">
    <div class="controls-bar">
      <div class="field" style="flex: 1.3 1 260px;">
        <label for="ab-page">Страница</label>
        <div class="select-row">
          <button class="btn btn-sm" id="ab-prev-page" title="Предыдущая страница">←</button>
          <select id="ab-page" class="ctrl"></select>
          <button class="btn btn-sm" id="ab-next-page" title="Следующая страница">→</button>
        </div>
      </div>
      <div class="field">
        <label for="ab-combo-a">Combo A</label>
        <select id="ab-combo-a" class="ctrl"></select>
      </div>
      <button class="btn swap-btn" id="ab-swap" title="Поменять A и B местами">⇄ Swap</button>
      <div class="field">
        <label for="ab-combo-b">Combo B</label>
        <select id="ab-combo-b" class="ctrl"></select>
      </div>
    </div>

    <div class="ab-top">
      <div class="card preview-card" style="margin:0;">
        <div class="img-frame" id="ab-img-frame" title="Нажмите, чтобы увеличить">
          <img id="ab-img" alt="Превью страницы" />
          <span class="zoom-pill">🔍 Zoom</span>
        </div>
        <div class="page-meta-list" id="ab-page-meta"></div>
      </div>

      <div class="card" style="margin:0;">
        <div class="card-head" style="margin-bottom:0.7rem;">
          <div>
            <h2 class="card-title">Сравнение метрик на странице</h2>
            <p class="card-desc" id="ab-kpi-sub">Дельта показывает преимущество Combo A относительно Combo B.</p>
          </div>
        </div>
        <div class="ab-kpi-grid" id="ab-kpi-grid"></div>
      </div>
    </div>

    <div class="card">
      <div class="outputs-head">
        <div class="seg" id="ab-view-seg" role="tablist">
          <button class="on" data-view="both">Вывод A vs B</button>
          <button data-view="gt" id="ab-gt-tab">Ground Truth</button>
        </div>
        <div style="display:flex;align-items:center;gap:0.5rem;">
          <button class="btn btn-sm" id="ab-wrap-toggle">Перенос строк: вкл</button>
        </div>
      </div>
      <div id="ab-outputs-mount"></div>
    </div>
  </section>

  <!-- TAB 3: BLIND HUMAN A/B ARENA -->
  <section id="panel-arena" class="panel" role="tabpanel">
    <div class="card">
      <div class="arena-hero">
        <div>
          <h2 class="card-title">Blind Human A/B Arena</h2>
          <p class="card-desc">Имена моделей и метрики скрыты под <b>Model X</b> и <b>Model Y</b> — идеально для сканов и страниц без Ground Truth. Голоса сохраняются локально в браузере и пересчитывают Elo-рейтинг.</p>
        </div>
        <div class="arena-controls">
          <div class="seg" id="arena-filter-seg">
            <button class="on" data-filter="all">Все страницы</button>
            <button data-filter="no-gt">Только без GT</button>
          </div>
          <button class="btn btn-primary" id="arena-reveal-btn">Открыть имена и рейтинг голосов</button>
        </div>
      </div>
    </div>

    <div id="arena-reveal-mount"></div>
    <div id="arena-stage-mount"></div>
  </section>
</main>

<div class="lightbox" id="lightbox" role="dialog" aria-modal="true" aria-label="Увеличенный просмотр страницы">
  <div class="lightbox-bar">
    <span class="mono" id="lightbox-caption"></span>
    <div style="display:flex;gap:0.5rem;">
      <button class="btn btn-dark btn-sm" id="lightbox-zoom-btn">100% масштаб</button>
      <button class="btn btn-dark btn-sm" id="lightbox-close-btn">Закрыть (Esc)</button>
    </div>
  </div>
  <div class="lightbox-body" id="lightbox-body">
    <img id="lightbox-img" alt="Увеличенная страница" />
  </div>
</div>

<div class="toast" id="toast" role="status" aria-live="polite"></div>

<script id="report-data" type="application/json">__REPORT_DATA_JSON__</script>
<script>
(function () {
  "use strict";

  const DATA = JSON.parse(document.getElementById("report-data").textContent);
  const META = DATA.meta || {};
  const LEADERBOARD = DATA.leaderboard || [];
  const PAGES = DATA.pages || [];
  const RUNS = DATA.runs || {};
  const COMBO_MAP = Object.fromEntries(LEADERBOARD.map(c => [c.id, c]));
  const PAGE_MAP = Object.fromEntries(PAGES.map(p => [p.page_id, p]));

  const STORAGE_KEY = "parsebench_blind_arena_v1_" + (META.fingerprint || "default");

  const state = {
    tab: "leaderboard",
    sortKey: META.has_gt ? "composite" : "health",
    sortDir: "desc",
    paretoMetric: META.has_gt ? "composite" : "health",
    abPageId: PAGES[0] ? PAGES[0].page_id : "",
    abComboA: LEADERBOARD[0] ? LEADERBOARD[0].id : "",
    abComboB: LEADERBOARD[1] ? LEADERBOARD[1].id : (LEADERBOARD[0] ? LEADERBOARD[0].id : ""),
    abView: "both",
    wrapLines: true,
    arenaFilter: "all",
    arenaReveal: false,
    arenaPair: null,
    arenaLastVoted: null,
    votes: loadVotes(),
  };

  /* ---------- Utilities ---------- */
  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmt(val, digits = 1, suffix = "") {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
    return Number(val).toFixed(digits) + suffix;
  }

  function pipelineText(c) {
    if (!c) return "—";
    if (c.dla === "none" && c.rectify === "none") return "whole-page";
    return c.dla + " / " + c.rectify;
  }

  function showToast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.remove("show"), 2200);
  }

  async function copyText(text, btn) {
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }
      if (btn) {
        const orig = btn.textContent;
        btn.textContent = "Скопировано ✓";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = orig;
          btn.classList.remove("copied");
        }, 1600);
      }
      showToast("Скопировано в буфер обмена");
    } catch {
      showToast("Не удалось скопировать — выделите текст вручную");
    }
  }

  function loadVotes() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return [];
      const arr = JSON.parse(raw);
      return Array.isArray(arr) ? arr : [];
    } catch {
      return [];
    }
  }

  function saveVotes() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.votes));
    } catch {
      /* ignore quota errors */
    }
    updateVoteBadge();
  }

  function updateVoteBadge() {
    const el = document.getElementById("tab-count-votes");
    if (el) el.textContent = String(state.votes.length);
  }

  function openLightbox(src, caption) {
    const lb = document.getElementById("lightbox");
    const img = document.getElementById("lightbox-img");
    const cap = document.getElementById("lightbox-caption");
    const body = document.getElementById("lightbox-body");
    const zbtn = document.getElementById("lightbox-zoom-btn");
    img.src = src;
    cap.textContent = caption || "";
    body.classList.remove("zoomed");
    zbtn.textContent = "100% масштаб";
    lb.classList.add("open");
  }

  function closeLightbox() {
    document.getElementById("lightbox").classList.remove("open");
  }

  /* ---------- Navigation ---------- */
  function setTab(tabName) {
    state.tab = tabName;
    document.querySelectorAll(".tab").forEach(btn => {
      const on = btn.dataset.tab === tabName;
      btn.classList.toggle("on", on);
      btn.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".panel").forEach(p => {
      p.classList.toggle("on", p.id === "panel-" + tabName);
    });
    if (tabName === "ab") renderAB();
    if (tabName === "arena") renderArena();
  }

  function openCompare(comboA, comboB, pageId) {
    if (comboA && COMBO_MAP[comboA]) state.abComboA = comboA;
    if (comboB && COMBO_MAP[comboB]) state.abComboB = comboB;
    if (pageId && PAGE_MAP[pageId]) state.abPageId = pageId;
    setTab("ab");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  /* ---------- Header Init ---------- */
  function initHeader() {
    document.getElementById("brand-sub").textContent =
      (META.work_dir || "benchmark") + " · " + (META.generated_at || "");
    document.getElementById("tab-count-combos").textContent = String(LEADERBOARD.length);
    document.getElementById("tab-count-pages").textContent = String(PAGES.length);
    updateVoteBadge();

    const dot = document.getElementById("mode-dot");
    const lbl = document.getElementById("mode-label");
    if (META.has_gt) {
      dot.classList.remove("scan");
      lbl.textContent = "GT + Zero-Label";
    } else {
      dot.classList.add("scan");
      lbl.textContent = "Zero-Label / Scans";
    }

    const chips = [];
    chips.push(`<span class="chip">${PAGES.length} стр.</span>`);
    const pt = META.page_types || {};
    if (pt["digital-clean"]) chips.push(`<span class="chip ok">digital-clean: ${pt["digital-clean"]}</span>`);
    if (pt["scanned"]) chips.push(`<span class="chip warn">scanned: ${pt["scanned"]}</span>`);
    if (pt["dirty-cmap"]) chips.push(`<span class="chip bad">dirty-cmap: ${pt["dirty-cmap"]}</span>`);
    document.getElementById("dataset-chips").innerHTML = chips.join("");
  }

  /* ---------- TAB 1: Winner Card ---------- */
  function renderWinnerCard() {
    const mount = document.getElementById("winner-mount");
    const w = META.winner_id ? COMBO_MAP[META.winner_id] : LEADERBOARD[0];
    if (!w) {
      mount.innerHTML = `<div class="card"><div class="empty-state">Нет завершённых прогонов в <code>runs/</code>.</div></div>`;
      return;
    }

    const cmd = "parsebench pipeline export .parsebench --winner --out ./ocr_service";
    const altCombo = LEADERBOARD.find(c => c.id !== w.id);
    const primaryLabel = META.has_gt ? "Composite" : "Zero-Label Health";
    const primaryVal = META.has_gt ? fmt(w.composite, 1) : fmt(w.health, 1);
    const secondLabel = META.has_gt ? "Num-F1" : "Флаги";
    const secondVal = META.has_gt
      ? fmt(w.num_f1, 1, "%")
      : (w.flagged_pages === 0 ? "0 clean" : `${w.flagged_pages}/${w.pages_ok}`);
    const thirdLabel = META.has_gt ? "Diacritics" : "Ок страниц";
    const thirdVal = META.has_gt
      ? (w.diacritic_f1 !== null ? fmt(w.diacritic_f1, 1, "%") : "—")
      : `${w.pages_ok}/${w.pages_total}`;

    const flagEntries = Object.entries(w.flag_counts || {});
    const flagNote = flagEntries.length
      ? flagEntries.map(([k, n]) => `<span class="flag-pill">${esc(k)} ×${n}</span>`).join(" ")
      : `<span class="chip ok">0 health flags</span>`;

    mount.innerHTML = `
      <div class="card winner-card">
        <div class="winner-grid">
          <div>
            <div class="eyebrow">
              <span>★ Recommended Winner</span>
              ${w.pareto ? `<span class="chip accent">Pareto-Optimal</span>` : ""}
              ${flagNote}
            </div>
            <h1 class="winner-title">${esc(w.label)}</h1>
            <div class="winner-meta">
              <span class="chip">${esc(w.id)}</span>
              <span class="chip">DLA: ${esc(w.dla)}</span>
              <span class="chip">Rectify: ${esc(w.rectify)}</span>
              <span class="chip">${esc(w.adapter)}</span>
              ${w.knobs_short ? `<span class="chip">${esc(w.knobs_short)}</span>` : ""}
            </div>
            <div class="winner-kpis">
              <div class="kpi-tile">
                <div class="kpi-label">${primaryLabel}</div>
                <div class="kpi-val accent">${primaryVal}</div>
                <div class="kpi-sub">${META.has_gt ? "Health " + fmt(w.health, 1) : "без GT"}</div>
              </div>
              <div class="kpi-tile">
                <div class="kpi-label">${secondLabel}</div>
                <div class="kpi-val ok">${secondVal}</div>
                <div class="kpi-sub">${META.has_gt ? "числа и %" : "Zero-Label"}</div>
              </div>
              <div class="kpi-tile">
                <div class="kpi-label">${thirdLabel}</div>
                <div class="kpi-val">${thirdVal}</div>
                <div class="kpi-sub">${META.has_gt ? "1−NED " + fmt(w.one_minus_ned, 1) : "выполнено"}</div>
              </div>
              <div class="kpi-tile">
                <div class="kpi-label">Скорость / RAM</div>
                <div class="kpi-val">${fmt(w.avg_time_s, 2, "с")}</div>
                <div class="kpi-sub">${w.peak_ram_gb != null ? fmt(w.peak_ram_gb, 2, " GB") : (w.avg_tps != null ? fmt(w.avg_tps, 1, " tok/s") : "—")}</div>
              </div>
            </div>
          </div>

          <div class="cmd-box">
            <div class="cmd-label">
              <span>EXPORT PRODUCTION PIPELINE</span>
              <span>${esc(w.model_id)}</span>
            </div>
            <div class="cmd-line">
              <code><span class="prompt-sign">$</span>${esc(cmd)}</code>
              <button class="btn btn-dark btn-sm" id="copy-winner-cmd">Copy</button>
            </div>
            <div class="cmd-actions">
              <span class="cmd-hint">Создаст standalone <code>pipeline.py</code> + <code>requirements.txt</code></span>
              ${altCombo ? `<button class="btn btn-primary btn-sm" id="winner-compare-btn">Сравнить в A vs B →</button>` : ""}
            </div>
          </div>
        </div>
      </div>
    `;

    document.getElementById("copy-winner-cmd").addEventListener("click", (e) => {
      copyText(cmd, e.currentTarget);
    });
    const cmpBtn = document.getElementById("winner-compare-btn");
    if (cmpBtn && altCombo) {
      cmpBtn.addEventListener("click", () => openCompare(w.id, altCombo.id));
    }
  }

  /* ---------- TAB 1: Interactive SVG Pareto Chart ---------- */
  function initParetoControls() {
    const seg = document.getElementById("pareto-metric-seg");
    const opts = META.has_gt
      ? [
          { key: "composite", label: "Composite" },
          { key: "num_f1", label: "Num-F1" },
          { key: "health", label: "Health" },
        ]
      : [{ key: "health", label: "Zero-Label Health" }];

    seg.innerHTML = opts
      .map(o => `<button class="${state.paretoMetric === o.key ? "on" : ""}" data-metric="${o.key}">${o.label}</button>`)
      .join("");

    seg.querySelectorAll("button").forEach(btn => {
      btn.addEventListener("click", () => {
        state.paretoMetric = btn.dataset.metric;
        seg.querySelectorAll("button").forEach(b => b.classList.toggle("on", b === btn));
        renderPareto();
      });
    });
  }

  function renderPareto() {
    const svg = document.getElementById("pareto-svg");
    const tooltip = document.getElementById("pareto-tooltip");
    const wrap = document.getElementById("pareto-wrap");
    const metric = state.paretoMetric;
    const metricLabels = { composite: "Composite Score", num_f1: "Num-F1 (%)", health: "Zero-Label Health" };

    const pts = LEADERBOARD.filter(
      r => r.pages_ok > 0 && r[metric] !== null && r[metric] !== undefined && r.avg_time_s !== null
    );

    if (!pts.length) {
      svg.innerHTML = `<text x="440" y="170" text-anchor="middle" fill="#786f66" font-size="14">Нет данных для построения графика Pareto</text>`;
      return;
    }

    const W = 880, H = 336;
    const padL = 62, padR = 34, padT = 26, padB = 48;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const times = pts.map(p => p.avg_time_s);
    const scores = pts.map(p => p[metric]);

    const minT = Math.max(0, Math.min(...times) * 0.85);
    const maxT = Math.max(...times) * 1.12 || 1;
    const tSpan = Math.max(0.2, maxT - minT);

    const rawMinS = Math.min(...scores);
    const minS = rawMinS > 60 ? Math.max(0, Math.floor((rawMinS - 8) / 5) * 5) : 0;
    const maxS = 100;
    const sSpan = Math.max(10, maxS - minS);

    const sx = t => padL + ((t - minT) / tSpan) * plotW;
    const sy = s => padT + (1 - (s - minS) / sSpan) * plotH;

    // Recompute Pareto frontier specifically for the active metric
    const frontier = pts
      .filter(a => !pts.some(b =>
        b.id !== a.id &&
        b[metric] >= a[metric] &&
        b.avg_time_s <= a.avg_time_s &&
        (b[metric] > a[metric] || b.avg_time_s < a.avg_time_s)
      ))
      .sort((a, b) => a.avg_time_s - b.avg_time_s);
    const frontierIds = new Set(frontier.map(p => p.id));

    let out = [];
    // Sweet spot corner glow
    out.push(`<defs>
      <linearGradient id="sweetGrad" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#f08329" stop-opacity="0.13"/>
        <stop offset="100%" stop-color="#f08329" stop-opacity="0"/>
      </linearGradient>
    </defs>`);
    out.push(`<rect x="${padL}" y="${padT}" width="${plotW * 0.38}" height="${plotH * 0.42}" rx="8" fill="url(#sweetGrad)"/>`);
    out.push(`<text x="${padL + 10}" y="${padT + 17}" fill="#b35c12" font-size="11" font-weight="700" font-family="ui-monospace,monospace">↖ SWEET SPOT · БЫСТРЕЕ И ТОЧНЕЕ</text>`);

    // Grid Y
    const yTicks = 5;
    for (let i = 0; i <= yTicks; i++) {
      const val = minS + (sSpan * i) / yTicks;
      const y = sy(val);
      out.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="#ece2d6" stroke-width="1"/>`);
      out.push(`<text x="${padL - 10}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#786f66" font-size="11" font-family="ui-monospace,monospace">${val.toFixed(0)}</text>`);
    }

    // Grid X
    const xTicks = 5;
    for (let i = 0; i <= xTicks; i++) {
      const val = minT + (tSpan * i) / xTicks;
      const x = sx(val);
      out.push(`<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="#f2eae0" stroke-width="1"/>`);
      out.push(`<text x="${x.toFixed(1)}" y="${H - padB + 18}" text-anchor="middle" fill="#786f66" font-size="11" font-family="ui-monospace,monospace">${val.toFixed(val < 10 ? 1 : 0)}с</text>`);
    }

    // Axes
    out.push(`<line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#d2c0ab" stroke-width="1.2"/>`);
    out.push(`<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#d2c0ab" stroke-width="1.2"/>`);
    out.push(`<text x="${padL + plotW / 2}" y="${H - 10}" text-anchor="middle" fill="#48423d" font-size="11.5" font-weight="700">Латентность · с/стр (← быстрее)</text>`);
    out.push(`<text x="16" y="${padT + plotH / 2}" text-anchor="middle" fill="#48423d" font-size="11.5" font-weight="700" transform="rotate(-90 16 ${padT + plotH / 2})">${metricLabels[metric] || metric} ↑</text>`);

    // Pareto frontier line
    if (frontier.length >= 2) {
      const d = frontier.map((p, idx) => `${idx === 0 ? "M" : "L"}${sx(p.avg_time_s).toFixed(1)},${sy(p[metric]).toFixed(1)}`).join(" ");
      out.push(`<path d="${d}" fill="none" stroke="#f08329" stroke-width="2.2" stroke-dasharray="6 4" opacity="0.85"/>`);
    }

    // Points
    pts.forEach(p => {
      const x = sx(p.avg_time_s);
      const y = sy(p[metric]);
      const hasFlags = Object.keys(p.flag_counts || {}).length > 0;
      const isWin = p.is_winner;
      const isPar = frontierIds.has(p.id);

      let fill = "#1c1a19";
      if (isWin) fill = "#f08329";
      else if (hasFlags) fill = "#b8322c";
      else if (isPar) fill = "#1d6f4b";

      const r = isWin ? 8 : (isPar ? 6.5 : 5.5);
      const anchor = x > W - padR - 140 ? "end" : "start";
      const dx = anchor === "end" ? -11 : 11;
      const shortLabel = p.label.length > 26 ? p.label.slice(0, 24) + "…" : p.label;

      out.push(`<g class="pt-node" data-id="${esc(p.id)}" tabindex="0" style="cursor:pointer">`);
      if (isWin) {
        out.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="13" fill="#f08329" opacity="0.18"/>`);
      }
      out.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r}" fill="${fill}" stroke="#fffcf8" stroke-width="2.2"/>`);
      out.push(`<text x="${(x + dx).toFixed(1)}" y="${(y + 4).toFixed(1)}" text-anchor="${anchor}" fill="#1c1a19" font-size="11.5" font-weight="${isWin ? 800 : 600}">${esc(shortLabel)}</text>`);
      out.push(`</g>`);
    });

    svg.innerHTML = out.join("");

    function showTip(id, clientX, clientY) {
      const c = COMBO_MAP[id];
      if (!c) return;
      const flags = Object.entries(c.flag_counts || {})
        .map(([k, n]) => `<span class="flag-pill">${esc(k)} ×${n}</span>`)
        .join("");

      tooltip.innerHTML = `
        <div class="tt-name">${c.is_winner ? "★ " : ""}${esc(c.label)}</div>
        <div class="tt-pipe">${esc(pipelineText(c))} · ${esc(c.adapter)}</div>
        <div class="tt-grid">
          <div class="tt-row"><span>Composite</span><b>${fmt(c.composite, 1)}</b></div>
          <div class="tt-row"><span>Num-F1</span><b>${fmt(c.num_f1, 1, "%")}</b></div>
          <div class="tt-row"><span>Diacritics</span><b>${fmt(c.diacritic_f1, 1, "%")}</b></div>
          <div class="tt-row"><span>Health</span><b>${fmt(c.health, 1)}</b></div>
          <div class="tt-row"><span>Скорость</span><b>${fmt(c.avg_time_s, 2, " с/стр")}</b></div>
          <div class="tt-row"><span>RAM</span><b>${c.peak_ram_gb != null ? fmt(c.peak_ram_gb, 2, " GB") : "—"}</b></div>
        </div>
        ${flags ? `<div class="tt-flags">${flags}</div>` : ""}
        <div class="tt-hint">Клик → сравнить с победителем в A vs B</div>
      `;

      const rect = wrap.getBoundingClientRect();
      let left = clientX - rect.left + 14;
      let top = clientY - rect.top - 16;
      if (left + 260 > rect.width) left = Math.max(8, clientX - rect.left - 265);
      if (top + 170 > rect.height) top = Math.max(8, rect.height - 178);
      if (top < 8) top = 8;

      tooltip.style.left = left + "px";
      tooltip.style.top = top + "px";
      tooltip.classList.add("show");
    }

    svg.querySelectorAll(".pt-node").forEach(node => {
      const id = node.dataset.id;
      node.addEventListener("mousemove", e => showTip(id, e.clientX, e.clientY));
      node.addEventListener("mouseenter", e => showTip(id, e.clientX, e.clientY));
      node.addEventListener("focus", () => {
        const b = node.getBoundingClientRect();
        showTip(id, b.left + 10, b.top + 10);
      });
      node.addEventListener("mouseleave", () => tooltip.classList.remove("show"));
      node.addEventListener("blur", () => tooltip.classList.remove("show"));
      node.addEventListener("click", () => {
        const winId = META.winner_id || (LEADERBOARD[0] && LEADERBOARD[0].id);
        if (id === winId && LEADERBOARD[1]) openCompare(winId, LEADERBOARD[1].id);
        else openCompare(winId || id, id);
      });
    });
  }

  /* ---------- TAB 1: Sortable Leaderboard Table ---------- */
  function renderLeaderboardTable() {
    const tbody = document.getElementById("lb-tbody");
    const key = state.sortKey;
    const dir = state.sortDir === "asc" ? 1 : -1;

    const sorted = [...LEADERBOARD].sort((a, b) => {
      if (key === "label") return a.label.localeCompare(b.label) * dir;
      if (key === "pipeline") return pipelineText(a).localeCompare(pipelineText(b)) * dir;
      const av = a[key];
      const bv = b[key];
      if (av == null && bv == null) return 0;
      if (av == null) return 1;
      if (bv == null) return -1;
      return (Number(av) - Number(bv)) * dir;
    });

    document.querySelectorAll("#lb-table th.sortable").forEach(th => {
      const active = th.dataset.sort === key;
      th.classList.toggle("sorted", active);
      const base = th.dataset.baseLabel || th.textContent.replace(/\s*[▲▼]$/, "");
      th.dataset.baseLabel = base;
      th.textContent = active ? `${base} ${state.sortDir === "asc" ? "▲" : "▼"}` : base;
    });

    if (!sorted.length) {
      tbody.innerHTML = `<tr><td colspan="8"><div class="empty-state">Нет комбинаций для отображения.</div></td></tr>`;
      return;
    }

    tbody.innerHTML = sorted.map(c => {
      const pipeChips = (c.dla === "none" && c.rectify === "none")
        ? `<span class="chip">whole-page</span>`
        : `<span class="chip">${esc(c.dla)}</span> <span class="chip accent">${esc(c.rectify)}</span>`;

      const compHtml = c.composite !== null
        ? `<div class="metric-cell">
             <span class="metric-val ${c.composite >= 90 ? "good" : (c.composite < 60 ? "bad" : "")}">${fmt(c.composite, 1)}</span>
             <div class="bar-track"><div class="bar-fill ${c.composite >= 90 ? "ok" : (c.composite < 60 ? "bad" : "")}" style="width:${Math.max(0, Math.min(100, c.composite))}%"></div></div>
           </div>`
        : `<span class="metric-val muted">—</span>`;

      const numHtml = c.num_f1 !== null
        ? `<span class="metric-val ${c.num_f1 >= 90 ? "good" : (c.num_f1 < 60 ? "bad" : "")}">${fmt(c.num_f1, 1, "%")}</span>`
        : `<span class="metric-val muted">—</span>`;

      const diacHtml = c.diacritic_f1 !== null
        ? `<span class="metric-val ${c.diacritic_f1 >= 90 ? "good" : (c.diacritic_f1 < 60 ? "bad" : "")}">${fmt(c.diacritic_f1, 1, "%")}</span>`
        : `<span class="metric-val muted">—</span>`;

      const flagBadges = Object.entries(c.flag_counts || {}).map(([tag, cnt]) => {
        const detail = (c.flag_examples && c.flag_examples[tag] ? c.flag_examples[tag].join("\n") : tag);
        return `<span class="flag-pill" title="${esc(detail)}">${esc(tag)}${cnt > 1 ? " ×" + cnt : ""}</span>`;
      }).join("");

      const healthValClass = c.health == null ? "muted" : (c.health >= 90 ? "good" : (c.health < 70 ? "bad" : ""));
      const healthHtml = `
        <div class="metric-cell">
          <span class="metric-val ${healthValClass}">${fmt(c.health, 1)}</span>
          ${c.health != null ? `<div class="bar-track"><div class="bar-fill ${c.health >= 90 ? "ok" : (c.health < 70 ? "bad" : "")}" style="width:${Math.max(0, Math.min(100, c.health))}%"></div></div>` : ""}
        </div>
        ${flagBadges ? `<div class="flags-wrap">${flagBadges}</div>` : ""}
      `;

      const timeSub = c.avg_dla_ms > 0 ? `<div class="combo-cell-sub">DLA ${Math.round(c.avg_dla_ms)} ms</div>` : "";
      const ramHtml = c.peak_ram_gb != null ? `${fmt(c.peak_ram_gb, 2)} GB` : `<span class="metric-val muted">—</span>`;

      return `
        <tr class="${c.is_winner ? "winner-row" : ""}" data-combo-id="${esc(c.id)}">
          <td>
            <div class="combo-cell-name">
              ${c.is_winner ? `<span class="chip accent">★ Winner</span>` : ""}
              ${!c.is_winner && c.pareto ? `<span class="chip ok">Pareto</span>` : ""}
              <span>${esc(c.label)}</span>
            </div>
            <div class="combo-cell-sub">${esc(c.model_id)}${c.knobs_short ? " · " + esc(c.knobs_short) : ""}</div>
          </td>
          <td>${pipeChips}</td>
          <td class="num">${compHtml}</td>
          <td class="num">${numHtml}</td>
          <td class="num">${diacHtml}</td>
          <td class="num">${healthHtml}</td>
          <td class="num">
            <span class="metric-val">${c.avg_time_s != null ? fmt(c.avg_time_s, 2, " с") : "—"}</span>
            ${timeSub}
          </td>
          <td class="num">${ramHtml}</td>
        </tr>
      `;
    }).join("");

    tbody.querySelectorAll("tr[data-combo-id]").forEach(tr => {
      tr.addEventListener("click", () => {
        const id = tr.dataset.comboId;
        const winId = META.winner_id || (LEADERBOARD[0] && LEADERBOARD[0].id);
        if (id === winId && LEADERBOARD[1]) openCompare(winId, LEADERBOARD[1].id);
        else openCompare(winId || id, id);
      });
    });
  }

  function initLeaderboardSort() {
    document.querySelectorAll("#lb-table th.sortable").forEach(th => {
      th.addEventListener("click", () => {
        const k = th.dataset.sort;
        if (state.sortKey === k) {
          state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
        } else {
          state.sortKey = k;
          state.sortDir = (k === "avg_time_s" || k === "peak_ram_gb" || k === "label" || k === "pipeline") ? "asc" : "desc";
        }
        renderLeaderboardTable();
      });
    });
  }

  /* ---------- TAB 2: Side-by-Side A vs B ---------- */
  function initABControls() {
    const pageSel = document.getElementById("ab-page");
    const selA = document.getElementById("ab-combo-a");
    const selB = document.getElementById("ab-combo-b");

    pageSel.innerHTML = PAGES.map((p, idx) =>
      `<option value="${esc(p.page_id)}">${idx + 1}. ${esc(p.page_id)} · ${esc(p.page_type)} (p.${p.page_number})</option>`
    ).join("");

    const comboOpts = LEADERBOARD.map(c =>
      `<option value="${esc(c.id)}">${c.is_winner ? "★ " : ""}${esc(c.label)}</option>`
    ).join("");
    selA.innerHTML = comboOpts;
    selB.innerHTML = comboOpts;

    pageSel.addEventListener("change", () => { state.abPageId = pageSel.value; renderAB(); });
    selA.addEventListener("change", () => { state.abComboA = selA.value; renderAB(); });
    selB.addEventListener("change", () => { state.abComboB = selB.value; renderAB(); });

    document.getElementById("ab-prev-page").addEventListener("click", () => {
      const idx = PAGES.findIndex(p => p.page_id === state.abPageId);
      if (idx > 0) { state.abPageId = PAGES[idx - 1].page_id; renderAB(); }
    });
    document.getElementById("ab-next-page").addEventListener("click", () => {
      const idx = PAGES.findIndex(p => p.page_id === state.abPageId);
      if (idx >= 0 && idx < PAGES.length - 1) { state.abPageId = PAGES[idx + 1].page_id; renderAB(); }
    });

    document.getElementById("ab-swap").addEventListener("click", () => {
      const tmp = state.abComboA;
      state.abComboA = state.abComboB;
      state.abComboB = tmp;
      renderAB();
    });

    document.getElementById("ab-view-seg").querySelectorAll("button").forEach(btn => {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        state.abView = btn.dataset.view;
        renderAB();
      });
    });

    document.getElementById("ab-wrap-toggle").addEventListener("click", () => {
      state.wrapLines = !state.wrapLines;
      renderAB();
    });

    document.getElementById("ab-img-frame").addEventListener("click", () => {
      const p = PAGE_MAP[state.abPageId];
      if (p) openLightbox(p.image_data_uri, `${p.source_file} · стр. ${p.page_number} (${p.page_id})`);
    });
  }

  function deltaBadge(a, b, higherIsBetter = true, digits = 1, suffix = "") {
    if (a == null || b == null) return "";
    const diff = Number(a) - Number(b);
    if (Math.abs(diff) < 0.05) return "";
    const good = higherIsBetter ? diff > 0 : diff < 0;
    const sign = diff > 0 ? "+" : "";
    return `<span class="delta ${good ? "pos" : "neg"}">${sign}${diff.toFixed(digits)}${suffix}</span>`;
  }

  function renderAB() {
    const pageSel = document.getElementById("ab-page");
    const selA = document.getElementById("ab-combo-a");
    const selB = document.getElementById("ab-combo-b");
    if (!PAGES.length || !LEADERBOARD.length) {
      document.getElementById("ab-outputs-mount").innerHTML = `<div class="empty-state">Нет данных для сравнения.</div>`;
      return;
    }

    pageSel.value = state.abPageId;
    selA.value = state.abComboA;
    selB.value = state.abComboB;

    const pIdx = PAGES.findIndex(p => p.page_id === state.abPageId);
    document.getElementById("ab-prev-page").disabled = pIdx <= 0;
    document.getElementById("ab-next-page").disabled = pIdx < 0 || pIdx >= PAGES.length - 1;

    const page = PAGE_MAP[state.abPageId];
    const comboA = COMBO_MAP[state.abComboA];
    const comboB = COMBO_MAP[state.abComboB];
    const recA = (RUNS[state.abComboA] || {})[state.abPageId] || null;
    const recB = (RUNS[state.abComboB] || {})[state.abPageId] || null;

    // Preview
    const img = document.getElementById("ab-img");
    img.src = page.image_data_uri;
    img.alt = page.source_file + " p." + page.page_number;

    const ptClass = page.page_type === "digital-clean" ? "ok" : (page.page_type === "scanned" ? "warn" : "bad");
    document.getElementById("ab-page-meta").innerHTML = `
      <span class="chip">${esc(page.source_file)} · p.${page.page_number}</span>
      <span class="chip ${ptClass}">${esc(page.page_type)}</span>
      <span class="chip">complexity ${fmt(page.complexity_score, 1)}</span>
      ${page.notes ? `<span class="chip">${esc(page.notes)}</span>` : ""}
    `;

    // KPI Cards
    function renderKpiCol(tag, cls, combo, rec, otherRec) {
      if (!rec) {
        return `<div class="ab-kpi-col ${cls}">
          <div class="ab-col-head">
            <span class="ab-col-tag ${tag.toLowerCase()}">${tag}</span>
            <span class="ab-col-name">${esc(combo ? combo.label : "—")}</span>
          </div>
          <div class="empty-state" style="padding:1rem;">Нет прогона для этой страницы</div>
        </div>`;
      }
      const s = rec.scores || {};
      const os = (otherRec && otherRec.scores) || {};
      const h = rec.health || {};
      const oh = (otherRec && otherRec.health) || {};
      const showDelta = tag === "A" && otherRec && rec.status === "ok" && otherRec.status === "ok";

      const flags = (h.flags || []).map(f => `<span class="flag-pill" title="${esc(f)}">${esc(f)}</span>`).join("");
      const statusChip = rec.status === "ok"
        ? (flags || `<span class="chip ok">Health OK</span>`)
        : `<span class="flag-pill">ERROR</span>`;

      return `<div class="ab-kpi-col ${cls}">
        <div class="ab-col-head">
          <span class="ab-col-tag ${tag.toLowerCase()}">${tag}</span>
          <span class="ab-col-name" title="${esc(combo.label)}">${esc(combo.label)}</span>
        </div>
        <div class="kv-list">
          <div class="kv"><span>Composite</span><b>${fmt(s.composite, 1)}${showDelta ? deltaBadge(s.composite, os.composite, true, 1) : ""}</b></div>
          <div class="kv"><span>Num-F1</span><b>${fmt(s.num_f1, 1, "%")}${showDelta ? deltaBadge(s.num_f1, os.num_f1, true, 1) : ""}</b></div>
          <div class="kv"><span>Diacritics</span><b>${fmt(s.diacritic_f1, 1, "%")}${showDelta ? deltaBadge(s.diacritic_f1, os.diacritic_f1, true, 1) : ""}</b></div>
          <div class="kv"><span>Health</span><b>${fmt(h.health_score, 1)}${showDelta ? deltaBadge(h.health_score, oh.health_score, true, 1) : ""}</b></div>
          <div class="kv"><span>Время</span><b>${fmt(rec.elapsed_s, 2, " с")}${showDelta ? deltaBadge(rec.elapsed_s, otherRec.elapsed_s, false, 2, "с") : ""}</b></div>
          <div class="kv"><span>Токены / RAM</span><b>${rec.gen_tokens} tok${rec.peak_ram_gb != null ? " · " + fmt(rec.peak_ram_gb, 1, "G") : ""}</b></div>
        </div>
        <div class="page-meta-list" style="margin-top:0.65rem;">
          ${statusChip}
          ${rec.dla_ms > 0 ? `<span class="chip">DLA ${Math.round(rec.dla_ms)} ms · ${rec.blocks_count} blk</span>` : ""}
          <span class="chip">${h.num_count != null ? h.num_count + " чисел" : ""}</span>
        </div>
      </div>`;
    }

    document.getElementById("ab-kpi-grid").innerHTML =
      renderKpiCol("A", "col-a", comboA, recA, recB) +
      renderKpiCol("B", "col-b", comboB, recB, recA);

    // Output Tabs & Wrap
    const hasGtPage = Boolean(page.gt_text && page.gt_text.trim());
    const gtTab = document.getElementById("ab-gt-tab");
    gtTab.disabled = !hasGtPage;
    gtTab.textContent = hasGtPage ? `Ground Truth (${page.gt_chars} симв.)` : "Ground Truth (нет)";
    if (!hasGtPage && state.abView === "gt") state.abView = "both";

    document.getElementById("ab-view-seg").querySelectorAll("button").forEach(b => {
      b.classList.toggle("on", b.dataset.view === state.abView);
    });
    document.getElementById("ab-wrap-toggle").textContent =
      "Перенос строк: " + (state.wrapLines ? "вкл" : "выкл");

    const mount = document.getElementById("ab-outputs-mount");
    const wrapClass = state.wrapLines ? "" : "nowrap";

    function paneHtml(badge, title, rec, paneId) {
      if (!rec) {
        return `<div class="code-pane">
          <div class="code-pane-head"><div class="code-pane-title"><span class="chip">${badge}</span><span class="label-txt">${esc(title)}</span></div></div>
          <div class="err-banner">Запуск для этой страницы отсутствует.</div>
        </div>`;
      }
      const chars = (rec.text || "").length;
      const errBlock = rec.status !== "ok"
        ? `<div class="err-banner">Status: ${esc(rec.status)} — ${esc(rec.error || "Unknown error")}</div>`
        : "";
      return `<div class="code-pane">
        <div class="code-pane-head">
          <div class="code-pane-title">
            <span class="ab-col-tag ${badge === "A" ? "a" : "b"}">${badge}</span>
            <span class="label-txt" title="${esc(title)}">${esc(title)}</span>
          </div>
          <div class="code-pane-meta">
            <span>${chars} симв.</span>
            <button class="btn btn-dark btn-sm" data-copy-pane="${paneId}">Copy</button>
          </div>
        </div>
        ${errBlock}
        <pre class="${wrapClass}">${esc(rec.text || "(пустой вывод)")}</pre>
      </div>`;
    }

    if (state.abView === "gt" && hasGtPage) {
      mount.innerHTML = `<div class="outputs-grid single">
        <div class="code-pane">
          <div class="code-pane-head">
            <div class="code-pane-title">
              <span class="chip ok">GT</span>
              <span class="label-txt">Ground Truth · ${esc(page.source_file)} (стр. ${page.page_number})</span>
            </div>
            <div class="code-pane-meta">
              <span>${page.gt_text.length} симв. · ${page.gt_numbers} чисел</span>
              <button class="btn btn-dark btn-sm" data-copy-pane="gt">Copy</button>
            </div>
          </div>
          <pre class="${wrapClass}">${esc(page.gt_text)}</pre>
        </div>
      </div>`;
    } else {
      mount.innerHTML = `<div class="outputs-grid">
        ${paneHtml("A", comboA ? comboA.label : state.abComboA, recA, "a")}
        ${paneHtml("B", comboB ? comboB.label : state.abComboB, recB, "b")}
      </div>`;
    }

    mount.querySelectorAll("[data-copy-pane]").forEach(btn => {
      btn.addEventListener("click", () => {
        const k = btn.dataset.copyPane;
        const txt = k === "gt" ? (page.gt_text || "") : (k === "a" ? (recA ? recA.text : "") : (recB ? recB.text : ""));
        copyText(txt, btn);
      });
    });
  }

  /* ---------- TAB 3: Blind Human A/B Arena ---------- */
  function eligibleArenaPages() {
    const filtered = state.arenaFilter === "no-gt"
      ? PAGES.filter(p => !p.gt_text || !p.gt_text.trim())
      : PAGES;
    return filtered.filter(p => {
      const okCombos = LEADERBOARD.filter(c => {
        const r = (RUNS[c.id] || {})[p.page_id];
        return r && r.status === "ok" && (r.text || "").trim().length > 0;
      });
      return okCombos.length >= 2;
    });
  }

  function pickNextArenaPair() {
    const pages = eligibleArenaPages();
    if (!pages.length) return null;

    // Build all valid (page, pair) matchups and prefer unvoted ones
    const votedKeys = new Set(state.votes.map(v => {
      const pair = [v.comboX, v.comboY].sort().join("::");
      return v.pageId + "|" + pair;
    }));

    const unvoted = [];
    const allMatchups = [];
    for (const p of pages) {
      const okIds = LEADERBOARD
        .filter(c => {
          const r = (RUNS[c.id] || {})[p.page_id];
          return r && r.status === "ok" && (r.text || "").trim().length > 0;
        })
        .map(c => c.id);

      for (let i = 0; i < okIds.length; i++) {
        for (let j = i + 1; j < okIds.length; j++) {
          const key = p.page_id + "|" + [okIds[i], okIds[j]].sort().join("::");
          const item = { pageId: p.page_id, a: okIds[i], b: okIds[j] };
          allMatchups.push(item);
          if (!votedKeys.has(key)) unvoted.push(item);
        }
      }
    }

    const pool = unvoted.length ? unvoted : allMatchups;
    if (!pool.length) return null;
    const chosen = pool[Math.floor(Math.random() * pool.length)];
    const flip = Math.random() < 0.5;
    return {
      pageId: chosen.pageId,
      comboX: flip ? chosen.a : chosen.b,
      comboY: flip ? chosen.b : chosen.a,
      totalMatchups: allMatchups.length,
      remainingUnvoted: unvoted.length,
    };
  }

  function computeEloRatings() {
    const K = 32;
    const ratings = {};
    const stats = {};
    LEADERBOARD.forEach(c => {
      ratings[c.id] = 1500;
      stats[c.id] = { id: c.id, wins: 0, ties: 0, losses: 0, games: 0 };
    });

    for (const v of state.votes) {
      if (!(v.comboX in ratings) || !(v.comboY in ratings)) continue;
      const rx = ratings[v.comboX];
      const ry = ratings[v.comboY];
      const ex = 1 / (1 + Math.pow(10, (ry - rx) / 400));
      const ey = 1 - ex;

      let sx = 0.5, sy = 0.5;
      if (v.choice === "X") {
        sx = 1; sy = 0;
        stats[v.comboX].wins++; stats[v.comboY].losses++;
      } else if (v.choice === "Y") {
        sx = 0; sy = 1;
        stats[v.comboY].wins++; stats[v.comboX].losses++;
      } else {
        stats[v.comboX].ties++; stats[v.comboY].ties++;
      }
      stats[v.comboX].games++;
      stats[v.comboY].games++;

      ratings[v.comboX] = rx + K * (sx - ex);
      ratings[v.comboY] = ry + K * (sy - ey);
    }

    return LEADERBOARD.map(c => {
      const st = stats[c.id];
      const winRate = st.games > 0 ? ((st.wins + 0.5 * st.ties) / st.games) * 100 : null;
      return {
        ...c,
        elo: Math.round(ratings[c.id]),
        wins: st.wins,
        ties: st.ties,
        losses: st.losses,
        games: st.games,
        winRate,
      };
    }).sort((a, b) => {
      if (b.games === 0 && a.games > 0) return -1;
      if (a.games === 0 && b.games > 0) return 1;
      return b.elo - a.elo || b.wins - a.wins;
    });
  }

  function recordArenaVote(choice) {
    if (!state.arenaPair) return;
    const vote = {
      ts: new Date().toISOString(),
      pageId: state.arenaPair.pageId,
      comboX: state.arenaPair.comboX,
      comboY: state.arenaPair.comboY,
      choice, // "X" | "tie" | "Y"
    };
    state.votes.push(vote);
    state.arenaLastVoted = vote;
    saveVotes();

    const label = choice === "X" ? "Model X" : (choice === "Y" ? "Model Y" : "Ничья");
    showToast(`Голос учтён: ${label} (всего ${state.votes.length})`);
    state.arenaPair = pickNextArenaPair();
    renderArena();
  }

  function initArenaControls() {
    const seg = document.getElementById("arena-filter-seg");
    const hasNoGt = PAGES.some(p => !p.gt_text || !p.gt_text.trim());
    const noGtBtn = seg.querySelector('[data-filter="no-gt"]');
    if (!hasNoGt && noGtBtn) {
      noGtBtn.disabled = true;
      noGtBtn.title = "В этом наборе все страницы имеют Ground Truth";
      noGtBtn.style.opacity = "0.45";
    }

    seg.querySelectorAll("button").forEach(btn => {
      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        state.arenaFilter = btn.dataset.filter;
        seg.querySelectorAll("button").forEach(b => b.classList.toggle("on", b === btn));
        state.arenaPair = pickNextArenaPair();
        renderArena();
      });
    });

    document.getElementById("arena-reveal-btn").addEventListener("click", () => {
      state.arenaReveal = !state.arenaReveal;
      renderArena();
    });
  }

  function renderArena() {
    const revealBtn = document.getElementById("arena-reveal-btn");
    revealBtn.textContent = state.arenaReveal
      ? "Скрыть имена и рейтинг"
      : `Открыть имена и рейтинг голосов (${state.votes.length})`;

    const revealMount = document.getElementById("arena-reveal-mount");
    if (state.arenaReveal) {
      const eloRows = computeEloRatings();
      const last = state.arenaLastVoted;
      const cur = state.arenaPair;

      const lastHtml = last
        ? `<div class="reveal-pair-box">
             <span class="chip accent">Последний голос</span>
             <span><b>Model X</b> = ${esc((COMBO_MAP[last.comboX] || {}).label || last.comboX)}</span>
             <span>vs</span>
             <span><b>Model Y</b> = ${esc((COMBO_MAP[last.comboY] || {}).label || last.comboY)}</span>
             <span class="chip ok">Выбор: ${last.choice === "tie" ? "Ничья" : "Model " + last.choice}</span>
           </div>`
        : (cur
          ? `<div class="reveal-pair-box">
               <span class="chip warn">Текущая пара (спойлер!)</span>
               <span><b>Model X</b> = ${esc((COMBO_MAP[cur.comboX] || {}).label || cur.comboX)}</span>
               <span>vs</span>
               <span><b>Model Y</b> = ${esc((COMBO_MAP[cur.comboY] || {}).label || cur.comboY)}</span>
             </div>`
          : "");

      const historyHtml = state.votes.length
        ? `<div class="history-list">
            ${[...state.votes].reverse().slice(0, 12).map(v => {
              const cx = (COMBO_MAP[v.comboX] || {}).label || v.comboX;
              const cy = (COMBO_MAP[v.comboY] || {}).label || v.comboY;
              const winTxt = v.choice === "X" ? cx : (v.choice === "Y" ? cy : "Ничья");
              return `<div class="history-row">
                <span><span class="mono">${esc(v.pageId)}</span> · ${esc(cx)} vs ${esc(cy)}</span>
                <span class="chip ${v.choice === "tie" ? "" : "ok"}">${esc(winTxt)}</span>
              </div>`;
            }).join("")}
          </div>`
        : "";

      revealMount.innerHTML = `
        <div class="card reveal-panel">
          <div class="card-head">
            <div>
              <h3 class="card-title">Human Blind Elo &amp; Win-Rate</h3>
              <p class="card-desc">Elo рассчитывается по истории ваших слепых голосов (база 1500, K=32) и сохраняется в <code>localStorage</code>.</p>
            </div>
            <div style="display:flex;gap:0.45rem;flex-wrap:wrap;">
              <button class="btn btn-sm" id="arena-export-btn" ${state.votes.length ? "" : "disabled"}>Экспорт голосов JSON</button>
              <button class="btn btn-sm" id="arena-reset-btn" ${state.votes.length ? "" : "disabled"}>Сбросить голоса</button>
            </div>
          </div>
          ${lastHtml}
          <div class="table-wrap">
            <table class="lb" style="min-width:620px;">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Combo</th>
                  <th class="num">Human Elo ↑</th>
                  <th class="num">Win-Rate ↑</th>
                  <th class="num">W / T / L</th>
                  <th class="num">${META.has_gt ? "Auto Composite" : "Auto Health"}</th>
                </tr>
              </thead>
              <tbody>
                ${eloRows.map((r, i) => `
                  <tr class="${i === 0 && r.games > 0 ? "winner-row" : ""}">
                    <td class="mono">${i + 1}</td>
                    <td><b>${esc(r.label)}</b><div class="combo-cell-sub">${esc(pipelineText(r))}</div></td>
                    <td class="num"><span class="metric-val ${r.games > 0 && r.elo >= 1520 ? "good" : ""}">${r.elo}</span></td>
                    <td class="num">${r.winRate != null ? fmt(r.winRate, 1, "%") : "—"}</td>
                    <td class="num mono">${r.wins} / ${r.ties} / ${r.losses}</td>
                    <td class="num">${META.has_gt ? fmt(r.composite, 1) : fmt(r.health, 1)}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
          ${historyHtml}
        </div>
      `;

      const expBtn = document.getElementById("arena-export-btn");
      if (expBtn) {
        expBtn.addEventListener("click", () => {
          const blob = new Blob([JSON.stringify({ meta: META, elo: eloRows.map(r => ({ id: r.id, label: r.label, elo: r.elo, wins: r.wins, ties: r.ties, losses: r.losses })), votes: state.votes }, null, 2)], { type: "application/json" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = "parsebench_blind_votes.json";
          a.click();
          URL.revokeObjectURL(url);
        });
      }
      const resetBtn = document.getElementById("arena-reset-btn");
      if (resetBtn) {
        resetBtn.addEventListener("click", () => {
          if (!confirm("Очистить все сохранённые голоса Blind Arena для этого отчёта?")) return;
          state.votes = [];
          state.arenaLastVoted = null;
          saveVotes();
          state.arenaPair = pickNextArenaPair();
          renderArena();
          showToast("Голоса очищены");
        });
      }
    } else {
      revealMount.innerHTML = "";
    }

    const stageMount = document.getElementById("arena-stage-mount");
    if (!state.arenaPair) state.arenaPair = pickNextArenaPair();
    if (!state.arenaPair) {
      stageMount.innerHTML = `<div class="card"><div class="empty-state">Для Blind Arena нужно минимум 2 комбинации с успешным выводом на одной странице.</div></div>`;
      return;
    }

    const pair = state.arenaPair;
    const page = PAGE_MAP[pair.pageId];
    const recX = (RUNS[pair.comboX] || {})[pair.pageId];
    const recY = (RUNS[pair.comboY] || {})[pair.pageId];
    const ptClass = page.page_type === "digital-clean" ? "ok" : (page.page_type === "scanned" ? "warn" : "bad");

    stageMount.innerHTML = `
      <div class="arena-stage">
        <div class="card preview-card" style="margin:0;">
          <div class="img-frame" id="arena-img-frame" title="Нажмите, чтобы увеличить">
            <img src="${page.image_data_uri}" alt="Страница для слепого сравнения" />
            <span class="zoom-pill">🔍 Zoom</span>
          </div>
          <div class="page-meta-list">
            <span class="chip">${esc(page.source_file)} · p.${page.page_number}</span>
            <span class="chip ${ptClass}">${esc(page.page_type)}</span>
            <span class="chip">Новых пар: ${pair.remainingUnvoted}/${pair.totalMatchups}</span>
          </div>
        </div>

        <div style="min-width:0;">
          <div class="outputs-grid">
            <div class="code-pane">
              <div class="code-pane-head">
                <div class="code-pane-title">
                  <span class="ab-col-tag a">X</span>
                  <span class="label-txt">Model X</span>
                </div>
                <div class="code-pane-meta"><span>${(recX.text || "").length} симв.</span></div>
              </div>
              <pre>${esc(recX.text || "")}</pre>
            </div>

            <div class="code-pane">
              <div class="code-pane-head">
                <div class="code-pane-title">
                  <span class="ab-col-tag b">Y</span>
                  <span class="label-txt">Model Y</span>
                </div>
                <div class="code-pane-meta"><span>${(recY.text || "").length} симв.</span></div>
              </div>
              <pre>${esc(recY.text || "")}</pre>
            </div>
          </div>

          <div class="vote-bar">
            <button class="btn vote-btn x" id="vote-x">Model X лучше</button>
            <button class="btn vote-btn tie" id="vote-tie">Ничья</button>
            <button class="btn vote-btn y" id="vote-y">Model Y лучше</button>
          </div>
          <div class="vote-subbar">
            <span>Клавиши: <kbd class="kbd">A</kbd> Model X · <kbd class="kbd">S</kbd> Ничья · <kbd class="kbd">D</kbd> Model Y · <kbd class="kbd">N</kbd> Пропустить</span>
            <button class="btn btn-sm" id="arena-skip-btn">Пропустить пару →</button>
          </div>
        </div>
      </div>
    `;

    document.getElementById("arena-img-frame").addEventListener("click", () => {
      openLightbox(page.image_data_uri, `${page.source_file} · стр. ${page.page_number}`);
    });
    document.getElementById("vote-x").addEventListener("click", () => recordArenaVote("X"));
    document.getElementById("vote-tie").addEventListener("click", () => recordArenaVote("tie"));
    document.getElementById("vote-y").addEventListener("click", () => recordArenaVote("Y"));
    document.getElementById("arena-skip-btn").addEventListener("click", () => {
      state.arenaPair = pickNextArenaPair();
      renderArena();
    });
  }

  /* ---------- Global Events ---------- */
  function initGlobalEvents() {
    document.querySelectorAll(".tab").forEach(btn => {
      btn.addEventListener("click", () => setTab(btn.dataset.tab));
    });

    document.getElementById("lightbox-close-btn").addEventListener("click", closeLightbox);
    document.getElementById("lightbox").addEventListener("click", e => {
      if (e.target.id === "lightbox") closeLightbox();
    });
    document.getElementById("lightbox-zoom-btn").addEventListener("click", e => {
      const body = document.getElementById("lightbox-body");
      const z = body.classList.toggle("zoomed");
      e.currentTarget.textContent = z ? "Вписать в экран" : "100% масштаб";
    });

    document.addEventListener("keydown", e => {
      if (e.key === "Escape") { closeLightbox(); return; }
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "SELECT" || tag === "INPUT" || tag === "TEXTAREA") return;

      if (e.key === "1") setTab("leaderboard");
      else if (e.key === "2") setTab("ab");
      else if (e.key === "3") setTab("arena");
      else if (state.tab === "arena" && state.arenaPair) {
        const k = e.key.toLowerCase();
        if (k === "a") recordArenaVote("X");
        else if (k === "s") recordArenaVote("tie");
        else if (k === "d") recordArenaVote("Y");
        else if (k === "n") { state.arenaPair = pickNextArenaPair(); renderArena(); }
      }
    });
  }

  /* ---------- Boot ---------- */
  initHeader();
  initGlobalEvents();
  renderWinnerCard();
  initParetoControls();
  renderPareto();
  initLeaderboardSort();
  renderLeaderboardTable();
  initABControls();
  initArenaControls();
})();
</script>
</body>
</html>
"""
