점수판(tools/scoreboard.py) 기록. 폴더마다 평가 도구 출력(세트.txt)과 요약(summary.json).

- chain0_vad621: 짧은 묶음 규칙 넣기 전(CHAIN_MIN_SEC=0), 지금 쓰는 silero-vad 6.2.1 — 2026-11-30 서버 GPU
- chain8_vad621: 넣은 뒤(8초), 6.2.1 — 같은 날 서버 GPU
- chain8_vad63: 넣은 뒤, 구간이 흔들릴 때를 보려고 silero-vad 6.3으로 잼 — 같은 날 서버 GPU
- chain0_vad63: 넣기 전, 6.3 — 2026-11-29 서버 CPU(같은 조건에서 GPU와 CPU 결과가 같음을 예시 세트로 확인)
