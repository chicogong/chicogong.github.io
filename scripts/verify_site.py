#!/usr/bin/env python3
"""Automated pre-deploy verification for realtime-ai.chat (Hugo + Voice AI Radar)."""
import json
import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "voice_radar.json"
CALC_FILE = ROOT / "layouts" / "partials" / "voice_calculator.html"
COMPARE_DIR = ROOT / "content" / "en" / "compare"
PUBLIC_DIR = ROOT / "public"

errors = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        errors.append(msg)


def verify_radar_json() -> None:
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    check("updated_at" in data and re.match(r"^\d{4}-\d{2}-\d{2}$", data["updated_at"]), "voice_radar.json: invalid updated_at")
    seen_ids = set()
    req_item_fields = [
        "id", "date", "category", "category_en", "title", "title_en",
        "metrics", "metrics_en", "verdict", "verdict_en", "source_name", "url",
    ]
    for item in data.get("items", []):
        iid = item.get("id", "<missing>")
        check(iid not in seen_ids, f"Duplicate radar item id: {iid}")
        seen_ids.add(iid)
        for field in req_item_fields:
            check(bool(item.get(field)), f"Item {iid} missing bilingual/required field: {field}")
        check(str(item.get("url", "")).startswith("https://"), f"Item {iid} url must start with https://")

    req_matrix_fields = [
        "name", "category", "category_en", "latency", "latency_en",
        "license", "license_en", "best_for", "best_for_en", "url",
    ]
    for row in data.get("stack_matrix", []):
        name = row.get("name", "<missing>")
        for field in req_matrix_fields:
            check(bool(row.get(field)), f"stack_matrix '{name}' missing field: {field}")


def verify_calculator_preset_links() -> None:
    calc_src = CALC_FILE.read_text(encoding="utf-8")
    valid_ids = set(re.findall(r"id:\s*'([a-z0-9-]+)'", calc_src))
    check(len(valid_ids) >= 15, f"Expected >=15 calculator provider IDs, found {len(valid_ids)}")

    for md in COMPARE_DIR.glob("*.md"):
        if md.name == "_index.md":
            continue
        text = md.read_text(encoding="utf-8")
        for url in re.findall(r'calc_url_[ab]:\s*"([^"]+)"', text):
            qs = parse_qs(urlparse(url).query)
            for key in ("asr", "llm", "tts", "turn", "e2e", "rtc"):
                if key in qs:
                    val = qs[key][0]
                    check(val in valid_ids, f"{md.name}: calc preset {key}={val} not found in voice_calculator.html")


def verify_built_html() -> None:
    check(PUBLIC_DIR.exists(), "public/ not found — run `hugo --gc --minify` first")
    if not PUBLIC_DIR.exists():
        return

    route_checks = [
        ("index.html", "zh", True, False),
        ("radar/index.html", "zh", True, False),
        ("calculator/index.html", "zh", True, True),
        ("en/index.html", "en", True, False),
        ("en/calculator/index.html", "en", True, True),
        ("en/compare/livekit-vs-pipecat/index.html", "en", True, False),
        ("en/compare/qwen3-tts-vs-cosyvoice-3/index.html", "en", True, False),
        ("en/compare/openai-realtime-vs-gemini-live/index.html", "en", True, False),
        ("en/compare/deepgram-flux-vs-assemblyai/index.html", "en", True, False),
    ]
    for rel, lang, want_connect, want_calc in route_checks:
        f = PUBLIC_DIR / rel
        check(f.exists(), f"Missing built page: public/{rel}")
        if not f.exists():
            continue
        html = f.read_text(encoding="utf-8")
        check("ZgotmplZ" not in html, f"Template error ZgotmplZ in public/{rel}")
        check("<!-- raw HTML omitted -->" not in html, f"Raw HTML omitted in public/{rel}")
        check(f"lang={lang}" in html or f'lang="{lang}"' in html, f"Wrong html lang in public/{rel} (expected {lang})")
        if want_connect:
            check("rt-connect-band" in html, f"Missing connect_band in public/{rel}")
        if want_calc:
            check("rt-calc-page" in html and "rt-sources-card" in html, f"Missing calculator/sources in public/{rel}")

    # Preserved legacy routes & ICP filing
    home_html = (PUBLIC_DIR / "index.html").read_text(encoding="utf-8")
    check("京ICP备2025144402号-1" in home_html, "Missing ICP filing on homepage")
    for legacy in ("posts/index.html", "about/index.html", "projects/index.html"):
        check((PUBLIC_DIR / legacy).exists(), f"Preserved legacy route missing: public/{legacy}")

    llms_file = PUBLIC_DIR / "llms.txt"
    check(llms_file.exists(), "Missing public/llms.txt")
    if llms_file.exists():
        llms = llms_file.read_text(encoding="utf-8")
        for needle in ("/en/", "/calculator/", "/en/calculator/", "/en/compare/livekit-vs-pipecat/"):
            check(needle in llms, f"public/llms.txt missing {needle}")


def main() -> int:
    verify_radar_json()
    verify_calculator_preset_links()
    verify_built_html()
    if errors:
        print(f"FAILED ({len(errors)} issues):")
        for e in errors:
            print(" -", e)
        return 1
    print("ALL CHECKS PASSED: voice_radar.json (bilingual), calculator preset links, HTML lang/routes, ICP, and llms.txt verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
