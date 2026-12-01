"""정량 평가: 결과 맵의 지시 준수율 채점 + 모델 비교 벤치마크 (Streamlit에 의존하지 않음)"""
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.ndimage as ndimage
from openai import APIError

from terrain import (GRID_X, GRID_Y, biome_to_idx, generate_terrain, sanitize_regions, core_region)
from llm import llm_complete, parse_json, validate_plan, build_user_message, build_messages

ZONES = {
    "north": lambda X, Y: Y >= 60, "south": lambda X, Y: Y <= 40,
    "east": lambda X, Y: X >= 60, "west": lambda X, Y: X <= 40,
    "center": lambda X, Y: (X >= 30) & (X <= 70) & (Y >= 30) & (Y <= 70),
}
DIRECTIONS = {"ew": 0, "ne-sw": 45, "ns": 90, "nw-se": 135}   # 주축 각도 (0 = 동서)
ZONE_SHARE = 0.5      # 해당 바이옴 면적의 50% 이상이 지정 구역 안에 있어야 통과
EXIST_AREA = 0.3      # 맵 면적의 0.3% 미만이면 "없음"으로 판정
ISLAND_MIN = 1.0      # 섬으로 세는 최소 면적 (맵의 1%)
BENCH_LAYERS = 3      # 벤치마크 렌더링은 속도를 위해 레이어 3개

def check_expectation(e, final_map):
    """기대 조건 1개를 결과 맵에서 검사 → (통과 여부, 설명)
    지원 조건: biome(+zone/min_area/direction) · absent · islands"""
    if "solidity_max" in e:
        # 가장 큰 섬의 볼록도 = 섬 면적 / 볼록 껍질 면적. 초승달·L자처럼 오목하면 작아짐 (원 ≈ 0.95)
        from scipy.spatial import ConvexHull
        land = ~np.isin(final_map, [biome_to_idx['Ocean'], biome_to_idx['Lake']])
        labels, n = ndimage.label(land)
        if n == 0:
            return False, "섬 없음"
        biggest = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
        pts = np.column_stack([GRID_X[biggest], GRID_Y[biggest]])
        cell = (GRID_X[0, 1] - GRID_X[0, 0]) ** 2
        solidity = biggest.sum() * cell / ConvexHull(pts).volume
        return bool(solidity <= e["solidity_max"]), f"볼록도 {solidity:.2f} (기대 ≤ {e['solidity_max']})"
    if "islands" in e:
        land = ~np.isin(final_map, [biome_to_idx['Ocean'], biome_to_idx['Lake']])
        labels, _ = ndimage.label(land)
        sizes = np.bincount(labels.ravel())[1:] / final_map.size * 100
        count = int((sizes >= ISLAND_MIN).sum())
        return count == e["islands"], f"섬 {count}개 (기대 {e['islands']}개)"

    names = e["biome"] if isinstance(e["biome"], list) else [e["biome"]]
    label = "/".join(names)
    mask = np.isin(final_map, [biome_to_idx[b] for b in names])
    area = mask.mean() * 100
    if e.get("absent"):
        return bool(area < EXIST_AREA), f"{label} {area:.1f}% (없어야 함)"
    if area < EXIST_AREA:
        return False, f"{label} 없음"
    ok, notes = True, [f"{label} {area:.1f}%"]
    if "min_area" in e:
        ok &= area >= e["min_area"]
        notes.append(f"최소 {e['min_area']}%")
    if "zone" in e:
        zmask = np.ones_like(mask)
        for part in e["zone"].split("-"):
            zmask &= ZONES[part](GRID_X, GRID_Y)
        share = (mask & zmask).sum() / mask.sum()
        ok &= share >= ZONE_SHARE
        notes.append(f"{e['zone']} 안 {share:.0%}")
    if "direction" in e:
        # 픽셀 좌표의 주성분 분석: 길쭉함(장축/단축 비)과 장축 방향 각도
        pts = np.stack([GRID_X[mask], GRID_Y[mask]], axis=1)
        evals, evecs = np.linalg.eigh(np.cov(pts.T))
        ratio = math.sqrt(evals[1] / max(evals[0], 1e-9))
        ang = math.degrees(math.atan2(evecs[1, 1], evecs[0, 1])) % 180
        target = DIRECTIONS[e["direction"]]
        diff = min(abs(ang - target), 180 - abs(ang - target))
        ok &= ratio >= 2.0 and diff <= 30
        notes.append(f"장단축비 {ratio:.1f}, 방향 {ang:.0f}° (기대 {target}°)")
    return bool(ok), ", ".join(notes)

def score_map(final_map, expects):
    """모든 기대 조건 검사 → (준수율 0~1, 조건별 결과 목록)"""
    results = [check_expectation(e, final_map) for e in expects]
    score = sum(ok for ok, _ in results) / len(results) if results else 0.0
    return float(score), results

def _r(rid, biome, x, y, rad):
    return {"id": rid, "biome": biome, "shape": "circle", "center_x": x, "center_y": y,
            "radius": rad, "length": 0, "angle": 0}

MODIFY_BASE = [_r("p1", "Plains", 50, 50, 40), _r("d1", "Desert", 35, 50, 12), _r("f1", "Forest", 65, 50, 12)]

# 기본 벤치마크. 기대 조건의 바이옴 이름은 '결과 맵' 기준 (Mountain_Snow → Snow 픽셀).
BENCHMARK_CASES = [
    {"name": "대륙-3지형", "mode": "new",
     "prompt": "북쪽 끝에 험준한 설산이 있고 중앙에 거대한 사막, 남쪽은 숲으로 채운 대륙을 만들어줘",
     "expect": [{"biome": "Snow", "zone": "north"}, {"biome": "Desert", "zone": "center"},
                {"biome": "Forest", "zone": "south"}]},
    {"name": "군도-3섬", "mode": "new", "prompt": "작은 섬 3개로 이루어진 군도를 만들어줘",
     "expect": [{"islands": 3}]},
    {"name": "동서-대비", "mode": "new", "prompt": "서쪽에는 숲, 동쪽에는 사막이 있는 대륙을 만들어줘",
     "expect": [{"biome": "Forest", "zone": "west"}, {"biome": "Desert", "zone": "east"}]},
    {"name": "산맥-방향", "mode": "new",
     "prompt": "북서쪽에서 남동쪽으로 길게 뻗은 산맥이 가로지르는 대륙을 만들어줘",
     "expect": [{"biome": ["Mountain", "Snow"], "direction": "nw-se"}]},
    {"name": "중앙-호수", "mode": "new", "prompt": "가운데에 큰 호수가 있는 둥근 대륙을 만들어줘",
     "expect": [{"biome": "Lake", "zone": "center"}]},
    {"name": "남북-기후", "mode": "new", "prompt": "북쪽에는 눈 덮인 평원, 남쪽에는 사막이 있는 대륙을 만들어줘",
     "expect": [{"biome": "Snow", "zone": "north"}, {"biome": "Desert", "zone": "south"}]},
    {"name": "대륙+섬", "mode": "new", "prompt": "동쪽에 큰 대륙이 있고 서쪽에 작은 섬이 하나 있어",
     "expect": [{"islands": 2}, {"biome": "Plains", "zone": "east"}]},
    {"name": "산-없음", "mode": "new", "prompt": "산이 하나도 없는 평평한 초원 섬을 만들어줘",
     "expect": [{"biome": "Plains"}, {"biome": "Mountain", "absent": True}, {"biome": "Snow", "absent": True}]},
    {"name": "수정-이동", "mode": "modify", "initial": MODIFY_BASE, "prompt": "사막을 북쪽으로 옮겨줘",
     "expect": [{"biome": "Desert", "zone": "north"}, {"biome": "Forest"}]},
    {"name": "수정-삭제", "mode": "modify", "initial": MODIFY_BASE, "prompt": "숲을 없애줘",
     "expect": [{"biome": "Forest", "absent": True}, {"biome": "Desert"}]},
    {"name": "수정-추가", "mode": "modify", "initial": MODIFY_BASE, "prompt": "남쪽에 설산을 추가해줘",
     "expect": [{"biome": "Snow", "zone": "south"}, {"biome": "Desert"}, {"biome": "Forest"}]},
]

# 모양·우선도·대륙 구성 케이스 (v2.2에서 추가, 기본 11개와 따로 선택)
SHAPE_PRIORITY_CASES = [
    {"name": "고리-환초", "mode": "new", "prompt": "가운데에 호수가 있는 고리 모양의 섬(환초)을 만들어줘",
     "expect": [{"islands": 1}, {"biome": "Lake", "zone": "center"}]},
    {"name": "초승달-섬", "mode": "new", "prompt": "초승달 모양의 섬을 하나 만들어줘",
     "expect": [{"islands": 1}, {"solidity_max": 0.75}]},
    {"name": "타원-동서", "mode": "new", "prompt": "동서로 길쭉한 타원형 섬을 만들어줘",
     "expect": [{"islands": 1}, {"biome": ["Plains", "Beach"], "direction": "ew"}]},
    {"name": "우선도-덮기", "mode": "new",
     "prompt": "한 대륙 위, 맵 중앙에 큰 숲이 있고 그 한가운데에 작은 사막이 숲보다 우선해서 확실히 보이게 해줘",
     "expect": [{"biome": "Desert", "zone": "center"}, {"biome": "Forest"}]},
    {"name": "대륙-연결", "mode": "new",
     "prompt": "북쪽 끝에 설산, 서쪽 끝에 숲, 동쪽 끝에 사막을 두되 모두 하나의 대륙 위에 있게 해줘",
     "expect": [{"islands": 1}, {"biome": "Snow", "zone": "north"}, {"biome": "Forest", "zone": "west"},
                {"biome": "Desert", "zone": "east"}]},
    {"name": "섬-분리", "mode": "new", "prompt": "숲으로 덮인 섬, 사막 섬, 설산 섬을 각각 따로 떨어진 섬으로 만들어줘",
     "expect": [{"islands": 3}, {"biome": "Forest"}, {"biome": "Desert"}, {"biome": "Snow"}]},
]

def run_benchmark_case(client, model, case, seed=0, log=None):
    """벤치마크 1건: 대화 기록 없이 호출 → 정제·자동 배치 → 지형 계산 → 채점. 결과 1행(dict) 반환.
    log: 호출 기록을 받을 함수(선택)."""
    rng = np.random.default_rng(seed)
    initial = [dict(r) for r in case.get("initial") or []]
    content = build_user_message(case["prompt"], case.get("mode", "new"), initial)
    row = {"time": datetime.now().isoformat(timespec="seconds"), "source": "benchmark",
           "model": model, "case": case["name"], "mode": case.get("mode", "new"),
           "prompt": case["prompt"], "seed": seed, "status": None, "error": None,
           "score": 0.0, "passed": 0, "total": len(case["expect"]), "details": ""}
    try:
        text, meta = llm_complete(client, model, build_messages(content))
        row.update(meta)
        data = validate_plan(parse_json(text))
        row["status"] = data["status"]
        row["n_regions"] = len(data["regions"])
        if data["status"] != "success":
            row["details"] = f"역질문: {data['message']}"
        else:
            regions = sanitize_regions(data["regions"], existing=initial, rng=rng)
            final_map, _ = generate_terrain(regions, BENCH_LAYERS, False, seed, 1.0)
            score, results = score_map(final_map, case["expect"])
            row.update(score=round(score, 3), passed=int(sum(ok for ok, _ in results)),
                       details=" | ".join(("O " if ok else "X ") + note for ok, note in results),
                       regions=json.dumps([core_region(r) for r in regions], ensure_ascii=False))
    except APIError as e:
        row.update(status="api_error", error=f"{type(e).__name__}: {e}")
    except (ValueError, json.JSONDecodeError) as e:
        row.update(status="format_error", error=f"{type(e).__name__}: {e}")
    if log:
        log({k: v for k, v in row.items() if k != "regions"})
    return row

def summarize_benchmark(df):
    """모델별 요약: 준수율(오류·역질문은 0점으로 포함), 완전 통과율, 오류율, 평균 토큰·응답 시간"""
    g = df.groupby("model")
    rate = lambda col, val: g[col].apply(lambda s: (s == val).mean()).round(3)
    out = pd.DataFrame({
        "실행 수": g.size(),
        "평균 준수율": g["score"].mean().round(3),
        "완전 통과율": rate("score", 1.0),
        "형식 오류율": rate("status", "format_error"),
        "API 오류율": rate("status", "api_error"),
        "역질문율": rate("status", "need_info"),
    })
    for col, name in [("total_tokens", "평균 총 토큰"), ("prompt_tokens", "평균 입력 토큰"),
                      ("completion_tokens", "평균 출력 토큰"), ("latency_s", "평균 응답 시간(초)")]:
        if col in df:
            out[name] = g[col].mean().round(2)
    return out.reset_index()
