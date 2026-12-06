"""That the scoreboard (tools/scoreboard.py) reads numbers correctly from the evaluation tool output and points out the cells that got worse."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import scoreboard as sb  # noqa: E402

DEMO = """== 기준별 정확도 ==
방식                    기준    찾은 비율    (말소리만)     잘못 담은 시간  잘못 담은 상대
참고 녹음 7초            0.62      63%       73%        1.7초  잡음 0.6초
참고 녹음 7초            0.67      65%       75%        1.7초  잡음 0.6초
자동 발견(1개 고름)        0.67      63%       73%        1.1초  삼촌 0.5초
자동 발견(1개 고름)        0.74      59%       68%        0.7초  삼촌 0.5초

== 파일별 (기본 기준 0.674) ==
"""
COND = """### 참고 방식 — 찾은 비율(말소리) / 잘못 담은 시간 (사람 10명 합)
1 조용한 방                     100%   0.0초
합계                           93%   0.7초

### 자동 방식 — 찾은 비율(말소리) / 잘못 담은 시간 (사람 10명 합)
합계                           94%   3.6초
"""
OVERLAP = """### 참고 방식, 추출 후보 하한 0.34
녹음                         기본            기본+확인            추출+확인
1 조용한 대화          100%   0.0초      100%   0.0초      100%   0.0초
2 겹친 대화            70%   0.0초       71%   0.0초       82%   0.4초
3 작게 겹친 대화         43%   0.0초       44%   0.3초       64%   0.9초
4 함정 겹침              -   0.0초         -   0.0초         -   0.0초
"""
AMI = """합계 참고: 12명, 찾은 비율 62%, 잘못 담은 시간 2.3분, 담은 것 중 다른 사람 1.4%
합계 자동1: 12명, 찾은 비율 62%, 잘못 담은 시간 2.3분, 담은 것 중 다른 사람 1.4%
"""
MSD = "자동(카드 1개): 26명, 찾은 비율 80% (사람별 가운데값 84%), 잘못 담은 시간 1.2분, 담은 것 중 다른 사람 15.3%\n"
PUBLIC = "참고 녹음: 찾은 비율(말소리) 94.3% 잘못 담음 0.0초\n목소리 하나 고르기: 찾은 비율(말소리) 93.9% 잘못 담음 0.1초\n"


def test_parsers_read_default_rows():
    d = sb.parse_demo_hard(DEMO)
    assert d == {"참고": {"찾은 비율": 65, "말소리만": 75, "잘못 담음(초)": 1.7},
                 "자동": {"찾은 비율": 63, "말소리만": 73, "잘못 담음(초)": 1.1}}
    assert sb.parse_cond(COND) == {"참고": {"찾은 비율": 93, "잘못 담음(초)": 0.7},
                                   "자동": {"찾은 비율": 94, "잘못 담음(초)": 3.6}}
    assert sb.parse_overlap(OVERLAP) == {"참고": {"잘못 담음(초)": 1.3, "겹친 대화": 82, "작게 겹친 대화": 64}}
    assert sb.parse_ami(AMI)["자동1"] == {"찾은 비율": 62, "잘못 담음(분)": 2.3, "다른 사람": 1.4}
    assert sb.parse_msdwild(MSD) == {"자동": {"찾은 비율": 80, "사람별 가운데값": 84, "잘못 담음(분)": 1.2,
                                             "다른 사람": 15.3}}
    assert sb.parse_public(PUBLIC)["자동"] == {"찾은 비율": 93.9, "잘못 담음(초)": 0.1}


def test_worse_thresholds():
    assert sb.worse("찾은 비율", 62, 57) and not sb.worse("찾은 비율", 62, 61.5)
    assert sb.worse("잘못 담음(초)", 0.7, 7.2) and not sb.worse("잘못 담음(초)", 0.0, 0.1)
    assert sb.worse("잘못 담음(분)", 2.3, 19.8) and not sb.worse("잘못 담음(분)", 1.8, 1.7)
    assert sb.better("다른 사람", 11.7, 1.4)


def test_compare_counts_worse_cells(tmp_path, capsys):
    for tag, ami in (("a", AMI), ("b", AMI.replace("62%, 잘못 담은 시간 2.3분", "57%, 잘못 담은 시간 19.8분", 1))):
        (tmp_path / tag).mkdir()
        (tmp_path / tag / "ami.txt").write_text(ami, encoding="utf-8")
    assert sb.compare(str(tmp_path / "a"), str(tmp_path / "b")) == 2
    assert "▼" in capsys.readouterr().out
