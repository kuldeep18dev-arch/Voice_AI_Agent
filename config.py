# ── VAD Configuration ────────────────────────────────────────────────────────
# Aggressiveness: 0 (least aggressive) to 3 (most aggressive)
# Higher value filters more background noise but may miss soft speech
VAD_AGGRESSIVENESS = 2

# Silence timeout in seconds — stops recording after this much continuous silence
VAD_SILENCE_TIMEOUT = 1.5

# Max recording duration in seconds — hard stop regardless of VAD
VAD_MAX_DURATION = 20
