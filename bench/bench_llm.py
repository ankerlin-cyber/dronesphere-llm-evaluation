#!/usr/bin/env python3
"""
DroneSphere LLM Command Benchmark
- Aligns prompt to mcp-server/core/llm_handler.py (sequencing + navigation rules)
- Scores models on: json_valid, structure_valid, exact_match
- (Enhanced) Can print per-case status per model
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# -----------------------------
# Prompt (aligned with LLMHandler)
# -----------------------------
def build_system_prompt(telemetry: Dict[str, Any], safety_rules: str = "") -> str:
    current_altitude = telemetry.get("position", {}).get("relative_altitude", 0.0)
    battery_percent = telemetry.get("battery", {}).get("remaining_percent", 100.0)
    armed = telemetry.get("armed", False)

    # Mirrors the prompt structure in mcp-server/core/llm_handler.py
    # Key load-bearing rules: sequencing, rtl vs goto-home, NED down sign, offset_up sign, maintain_altitude
    return f"""You are an expert drone control system.

CURRENT DRONE STATE:
- Altitude: {current_altitude:.1f}m
- Battery: {battery_percent:.0f}%
- Armed: {armed}

AVAILABLE COMMANDS:
1. takeoff: {{"name": "takeoff", "params": {{"altitude": 1-50}}}}
2. land: {{"name": "land", "params": {{}}}}
3. rtl: {{"name": "rtl", "params": {{}}}}
4. wait: {{"name": "wait", "params": {{"duration": seconds}}}}

5. goto - SMART NAVIGATION (handles all coordinate types):
   a) GPS: {{"name": "goto", "params": {{"latitude": deg, "longitude": deg, "altitude": m}}}}
   b) NED from origin: {{"name": "goto", "params": {{"north": m, "east": m, "down": m}}}}
   c) Body frame: {{"name": "goto", "params": {{"forward": m, "right": m, "up_body": m}}}}
   d) Offset from current: {{"name": "goto", "params": {{"offset_north": m, "offset_east": m, "offset_up": m, "reference": "current"}}}}
   e) Offset from home: {{"name": "goto", "params": {{"offset_north": m, "offset_east": m, "offset_up": m, "reference": "home"}}}}

NAVIGATION RULES:
- "fly forward X": Use body frame: {{"forward": X, "maintain_altitude": true}}
- "go north X": Use offset: {{"offset_north": X, "reference": "current", "maintain_altitude": true}}
- "go X meters north from home": Use offset: {{"offset_north": X, "reference": "home"}}
- "move right X": Use body frame: {{"right": X, "maintain_altitude": true}}
- "go up X": Use offset: {{"offset_up": X, "reference": "current"}}
- "return home" / "go home" / "return to launch": Use rtl command (PX4 native)
- "go back to home" / "fly home": Use rtl command (NOT goto home position)
- NED down is NEGATIVE for altitude (e.g., down=-20 means 20m high)
- offset_up is POSITIVE for altitude (e.g., offset_up=20 means 20m up)
- Always add "maintain_altitude": true for horizontal-only movements

CRITICAL RULES:
- Detect sequences: "then", "after", "next" = multiple commands
- Return ONLY valid JSON array of commands
- Do NOT include markdown, code fences, or explanations
- Output MUST be an array of objects with keys "name" and "params"
- BAD EXAMPLE: ["rtl", {{}}]
- GOOD EXAMPLE: [{{"name":"rtl","params":{{}}}}]

{safety_rules}

OUTPUT: Return ONLY the JSON array, no explanation."""


# -----------------------------
# Normalization + comparison
# -----------------------------
def extract_json_array(text: str) -> str:
    """Like LLMHandler: tolerate garbage around JSON by extracting first [ ... last ]."""
    s = text.strip()
    if "[" in s and "]" in s:
        start = s.find("[")
        end = s.rfind("]") + 1
        return s[start:end]
    return s


def normalize_commands(obj: Any) -> List[Dict[str, Any]]:
    """Strictly want list[{'name': str, 'params': dict}]. Repair common shorthand."""
    if isinstance(obj, dict):
        if "name" in obj and "params" in obj and isinstance(obj["params"], dict):
            return [obj]
        raise ValueError("Dict is not a valid command object")

    if not isinstance(obj, list):
        raise ValueError("Root is neither list nor command dict")

    # list of dicts
    if all(isinstance(x, dict) for x in obj):
        out: List[Dict[str, Any]] = []
        for i, cmd in enumerate(obj):
            if "name" not in cmd or "params" not in cmd or not isinstance(cmd["params"], dict):
                raise ValueError(f"Command[{i}] missing name/params")
            out.append({"name": cmd["name"], "params": cmd["params"]})
        return out

    # shorthand pair ["rtl", {}]
    if len(obj) == 2 and isinstance(obj[0], str) and isinstance(obj[1], dict):
        return [{"name": obj[0], "params": obj[1]}]

    # shorthand single ["rtl"]
    if len(obj) == 1 and isinstance(obj[0], str):
        return [{"name": obj[0], "params": {}}]

    # list of shorthand pairs
    if all(
        isinstance(x, list) and len(x) == 2 and isinstance(x[0], str) and isinstance(x[1], dict)
        for x in obj
    ):
        return [{"name": x[0], "params": x[1]} for x in obj]

    raise ValueError("Unrecognized command format")


def canon(cmds: List[Dict[str, Any]]) -> Any:
    """Canonical form for exact compare (sort keys)."""
    return json.loads(json.dumps(cmds, sort_keys=True))


def exact_match(got: List[Dict[str, Any]], exp: List[Dict[str, Any]]) -> bool:
    return canon(got) == canon(exp)


@dataclass
class ModelConfig:
    name: str
    base_url: str
    api_key: str


def load_models_from_yaml(path: Path) -> List[ModelConfig]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))

    defaults = cfg.get("defaults", {})
    base_url_default = defaults.get("base_url")
    api_key_default = defaults.get("api_key")

    models: List[ModelConfig] = []
    for m in cfg.get("models", []):
        name = m["name"]
        base_url = m.get("base_url", base_url_default)
        api_key = m.get("api_key", api_key_default)

        if not base_url or not api_key:
            raise ValueError(f"Model {name} missing base_url or api_key")

        models.append(ModelConfig(name=name, base_url=base_url, api_key=api_key))

    return models


def parse_models_arg(models_arg: str) -> List[ModelConfig]:
    """
    models_arg format:
      model@base_url@api_key,model2@base_url@api_key
    Example:
      qwen2.5:7b-instruct@http://localhost:11434/v1@ollama,llama3.1:8b@http://localhost:11434/v1@ollama
    """
    out: List[ModelConfig] = []
    for part in models_arg.split(","):
        part = part.strip()
        if not part:
            continue
        pieces = part.split("@")
        if len(pieces) != 3:
            raise ValueError(f"Bad model spec: {part}")
        out.append(ModelConfig(name=pieces[0], base_url=pieces[1], api_key=pieces[2]))
    return out


def run_one(
    client: OpenAI, model: str, system_prompt: str, user_input: str
) -> Tuple[str, List[Dict[str, Any]] | None, str | None]:
    resp = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
    )
    content = (resp.choices[0].message.content or "").strip()
    try:
        json_str = extract_json_array(content)
        raw = json.loads(json_str)
        cmds = normalize_commands(raw)
        return content, cmds, None
    except Exception as e:
        return content, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default=str(PROJECT_ROOT / "bench" / "tests.yaml"))
    ap.add_argument(
        "--models",
        help="Override models: model@base_url@api_key (comma-separated)",
    )
    ap.add_argument(
        "--models-config",
        default=str(PROJECT_ROOT / "bench" / "models.yaml"),
        help="Path to models.yaml",
    )
    ap.add_argument("--out", default=str(PROJECT_ROOT / "bench" / "results.jsonl"))

    # Per-case printing controls
    ap.add_argument(
        "--per-case",
        action="store_true",
        help="Print per-case status for each model",
    )
    ap.add_argument(
        "--fail-only",
        action="store_true",
        help="When used with --per-case, only print failed cases",
    )
    ap.add_argument(
        "--max-rows",
        type=int,
        default=200,
        help="Max per-case rows to print per model",
    )

    args = ap.parse_args()

    tests = yaml.safe_load(Path(args.tests).read_text(encoding="utf-8"))
    telemetry = tests["telemetry"]
    cases = tests["cases"]

    if args.models:
        # CLI override（臨時測模型）
        models = parse_models_arg(args.models)
    else:
        # 預設從設定檔讀
        models = load_models_from_yaml(Path(args.models_config))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    system_prompt = build_system_prompt(telemetry, safety_rules="")

    results: List[Dict[str, Any]] = []
    for m in models:
        client = OpenAI(base_url=m.base_url, api_key=m.api_key)

        stats = {"json_ok": 0, "structure_ok": 0, "exact_ok": 0, "total": len(cases)}
        per_case_rows: List[Dict[str, Any]] = []

        for case in cases:
            cid = case["id"]
            user_input = case["input"]
            expected = case["expect"]

            raw_text, cmds, err = run_one(client, m.name, system_prompt, user_input)

            json_ok = err is None
            structure_ok = cmds is not None
            exact_ok = False

            if cmds is not None:
                exact_ok = exact_match(cmds, expected)

            stats["json_ok"] += 1 if json_ok else 0
            stats["structure_ok"] += 1 if structure_ok else 0
            stats["exact_ok"] += 1 if exact_ok else 0

            results.append(
                {
                    "model": m.name,
                    "case_id": cid,
                    "input": user_input,
                    "raw_output": raw_text,
                    "parse_error": err,
                    "parsed": cmds,
                    "expected": expected,
                    "json_ok": json_ok,
                    "structure_ok": structure_ok,
                    "exact_ok": exact_ok,
                }
            )

            per_case_rows.append(
                {
                    "id": cid,
                    "json_ok": json_ok,
                    "structure_ok": structure_ok,
                    "exact_ok": exact_ok,
                    "parse_error": err,
                    "raw_output": raw_text,
                }
            )

        # Print quick summary per model
        def pct(x: int) -> str:
            return f"{(x / stats['total'] * 100):.1f}%"

        print("\n" + "=" * 80)
        print(f"MODEL: {m.name}")
        print(f"JSON parse ok:     {stats['json_ok']}/{stats['total']} ({pct(stats['json_ok'])})")
        print(f"Structure ok:      {stats['structure_ok']}/{stats['total']} ({pct(stats['structure_ok'])})")
        print(f"Exact match gold:  {stats['exact_ok']}/{stats['total']} ({pct(stats['exact_ok'])})")

        # Print per-case status
        if args.per_case:
            print("\nPer-case results:")
            print("ID | JSON | STRUCT | EXACT | ERROR")
            print("-" * 80)

            shown = 0
            for row in per_case_rows:
                failed = not (row["json_ok"] and row["structure_ok"] and row["exact_ok"])
                if args.fail_only and not failed:
                    continue
                if shown >= args.max_rows:
                    print(f"... truncated (max {args.max_rows} rows). Use --max-rows to increase.")
                    break

                def mark(ok: bool) -> str:
                    return "OK" if ok else "FAIL"

                err_msg = ""
                if row["parse_error"]:
                    err_msg = f"parse: {row['parse_error']}"
                elif failed:
                    err_msg = "mismatch"

                print(
                    f"{row['id']} | {mark(row['json_ok'])} | {mark(row['structure_ok'])} | "
                    f"{mark(row['exact_ok'])} | {err_msg}"
                )
                shown += 1

    # Write JSONL
    with out_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\nSaved detailed results to:", str(out_path))


if __name__ == "__main__":
    # Ensure run from repo root or anywhere
    sys.path.insert(0, str(PROJECT_ROOT))
    main()

