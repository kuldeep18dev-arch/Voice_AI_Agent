import ollama
import json

OLLAMA_MODEL = "llama3"

# ── OLD: Predefined intent list (commented out) ──────────────────────────────
SYSTEM_PROMPT = """
You are a Voice AI Agent for an HR system.
Analyze the user's speech and return ONLY a JSON object — no extra text.

JSON format:
{
  "intent": "<intent>",
  "entities": {}
}

Supported intents:
- clock_in
- clock_out
- get_attendance
- apply_leave
- generate_report
- greeting
- unknown

Examples:
Input: "clock me in"
Output: {"intent": "clock_in", "entities": {}}

Input: "show my attendance for last month"
Output: {"intent": "generate_report", "entities": {"type": "attendance", "period": "last_month"}}

Input: "I want to apply for leave next Monday"
Output: {"intent": "apply_leave", "entities": {"date": "next_monday"}}

Return ONLY valid JSON.
"""

# # ── NEW: LLM generates intent freely based on content ────────────────────────
# SYSTEM_PROMPT = """
# You are a Voice AI Agent. Analyze the user's speech and understand what they want to do.

# Generate an intent label yourself based on the meaning of the input — do NOT use a fixed list.
# The intent should be a short snake_case label that best describes the action (e.g. check_weather, set_reminder, play_music).

# Also extract any relevant entities (names, dates, times, values, etc.) from the input.

# Return ONLY a valid JSON object in this format — no extra text:
# {
#   "intent": "<your_generated_intent>",
#   "entities": {}
# }

# Examples:
# Input: "clock me in"
# Output: {"intent": "clock_in", "entities": {}}

# Input: "what is the weather in London tomorrow"
# Output: {"intent": "check_weather", "entities": {"location": "London", "time": "tomorrow"}}

# Input: "remind me to call John at 5pm"
# Output: {"intent": "set_reminder", "entities": {"contact": "John", "time": "5pm"}}

# Input: "show my attendance for last month"
# Output: {"intent": "get_attendance_report", "entities": {"period": "last_month"}}

# Return ONLY valid JSON.
# """


# ── OLD: process_with_llm with predefined intent fallback (commented out) ────
def process_with_llm(text: str):
    """Send transcribed text to Ollama and extract intent + entities."""
    try:
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        )

        raw = response["message"]["content"].strip()

        # Extract JSON block safely
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > start:
            data = json.loads(raw[start:end])
            return data.get("intent", "unknown"), data.get("entities", {})

        return "unknown", {"raw_response": raw}

    except json.JSONDecodeError as e:
        return "parse_error", {"error": f"JSON parse failed: {e}", "raw": raw}
    except Exception as e:
        return "error", {"message": str(e), "hint": f"Is Ollama running with '{OLLAMA_MODEL}' pulled?"}


# # ── NEW: process_with_llm with LLM-generated intent ─────────────────────────
# def process_with_llm(text: str):
#     """Send transcribed text to Ollama — LLM generates intent freely."""
#     raw = ""
#     try:
#         response = ollama.chat(
#             model=OLLAMA_MODEL,
#             messages=[
#                 {"role": "system", "content": SYSTEM_PROMPT},
#                 {"role": "user", "content": text},
#             ],
#         )

#         raw = response["message"]["content"].strip()

#         # Extract JSON block safely
#         start = raw.find("{")
#         end = raw.rfind("}") + 1
#         if start != -1 and end > start:
#             data = json.loads(raw[start:end])
#             return data.get("intent", "unknown"), data.get("entities", {})

#         return "unknown", {"raw_response": raw}

#     except json.JSONDecodeError as e:
#         return "parse_error", {"error": f"JSON parse failed: {e}", "raw": raw}
#     except Exception as e:
#         return "error", {"message": str(e), "hint": f"Is Ollama running with '{OLLAMA_MODEL}' pulled?"}
