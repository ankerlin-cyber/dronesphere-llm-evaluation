import json
from openai import OpenAI

# Ollama 的 OpenAI-compatible base_url
BASE_URL = "http://localhost:11434/v1"
MODEL = "qwen2.5:7b-instruct"

client = OpenAI(
    base_url=BASE_URL,
    api_key="ollama",  # Ollama 可用任意字串當 key（dummy key）
)

SYSTEM_PROMPT = """You are a drone command parser.
Return ONLY valid JSON (no markdown, no backticks, no explanation).
Output must be a JSON array of commands. Each command is:
{"name": <string>, "params": <object>}

Allowed commands:
- takeoff params: {"altitude": number}
- land params: {}
- rtl params: {}
- wait params: {"duration": number}
- smart_navigate params examples:
  - {"forward": number, "maintain_altitude": true}
  - {"offset_north": number, "offset_east": number, "maintain_altitude": true}

Rules:
- If user asks multiple steps ("then/after/next"), output multiple commands in order.
- If altitude not specified for movement, set maintain_altitude=true.
"""

TESTS = [
    "takeoff to 10 meters then wait 3 seconds then land",
    "go forward 5 meters then wait 2 seconds",
    "return to launch",
]

def main():
    for text in TESTS:
        print("\n" + "=" * 80)
        print("USER:", text)

        resp = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        )

        content = resp.choices[0].message.content
        print("\nRAW MODEL OUTPUT:\n", content)

        # 嚴格檢查：必須是 JSON array
        try:
            parsed = json.loads(content)
            if not isinstance(parsed, list):
                raise ValueError("Root is not a JSON array")
            for i, cmd in enumerate(parsed):
                if not isinstance(cmd, dict) or "name" not in cmd or "params" not in cmd:
                    raise ValueError(f"Command[{i}] missing name/params")
            print("\nPARSED JSON OK:\n", json.dumps(parsed, indent=2, ensure_ascii=False))
        except Exception as e:
            print("\n❌ JSON PARSE FAILED:", e)

if __name__ == "__main__":
    main()
