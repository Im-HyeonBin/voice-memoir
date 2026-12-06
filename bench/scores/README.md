Scoreboard (tools/scoreboard.py) records. Each folder holds the evaluation tool output (<set>.txt) and a summary (summary.json). The raw outputs keep the Korean labels printed by the tools.

- chain0_vad621: before the short-cluster rule (CHAIN_MIN_SEC=0), with the silero-vad 6.2.1 in use now - 2026-11-30, server GPU
- chain8_vad621: after adding it (8 s), 6.2.1 - same day, server GPU
- chain8_vad63: after adding it, measured with silero-vad 6.3 to see what happens when segments shift - same day, server GPU
- chain0_vad63: before adding it, 6.3 - 2026-11-29, server CPU (GPU and CPU results were confirmed to be identical under the same conditions on the example set)
