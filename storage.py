"""파일 입출력: 프로젝트 저장/불러오기, 언리얼 내보내기, 호출 기록 (Streamlit에 의존하지 않음)"""
import json
from datetime import datetime

import numpy as np

from terrain import (MAP_SIZE, RESOLUTION, ELEV_MIN, ELEV_MAX, WATER_LEVEL, BIOMES,
                     to_heightmap, core_region, normalize_regions)

PROJECT_VERSION = 1

def json_default(o):
    """numpy 숫자 등 JSON이 모르는 값을 기본 파이썬 값으로"""
    return o.item() if hasattr(o, "item") else str(o)

def project_to_bytes(regions, settings):
    """지형 목록 + 설정(레이어 수, 왜곡, 위도 옵션, 시드) → 프로젝트 JSON 바이트"""
    data = {"version": PROJECT_VERSION, "saved_at": datetime.now().isoformat(timespec="seconds"),
            "map_size": MAP_SIZE, "settings": settings,
            "regions": [{"id": r.get("id"), **core_region(r)} for r in regions]}
    return json.dumps(data, ensure_ascii=False, indent=2, default=json_default).encode("utf-8")

def project_from_bytes(raw):
    """프로젝트 JSON 바이트 → (지형 목록, 설정). 형식이 틀리면 ValueError."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"JSON을 읽을 수 없습니다: {e}")
    if not isinstance(data, dict) or "regions" not in data:
        raise ValueError("프로젝트 파일이 아닙니다 ('regions' 없음).")
    regions = normalize_regions(data["regions"])          # 값 검증, 새 id 부여
    s = data.get("settings") or {}
    settings = {
        "n_layers": int(np.clip(s.get("n_layers", 5), 1, 15)),
        "distortion": float(np.clip(s.get("distortion", 1.0), 0.0, 2.0)),
        # 평지 기복이 없던 예전 프로젝트는 0으로 불러와 저장 당시와 같은 맵이 나오게 함
        "relief": float(np.clip(s.get("relief", 0.0), 0.0, 0.2)),
        "continent_fix": bool(s.get("continent_fix", True)),
        "use_latitude": bool(s.get("use_latitude", False)),
        "seed": int(s.get("seed", 0)),
    }
    return regions, settings

def export_unreal_bytes(final_map, final_elevation):
    """언리얼 엔진용 JSON 바이트: 바이옴 인덱스, 원본 고도, 0~1 하이트맵, 수면 높이"""
    data = {
        "map_size": MAP_SIZE,
        "resolution": RESOLUTION,
        "biomes": BIOMES,                                   # biome_grid 인덱스 → 이름
        "biome_grid": final_map.tolist(),
        "elevation_grid": np.round(final_elevation, 4).tolist(),   # -1~1, 0 = 평지, 음수 = 물
        "elevation_range": [ELEV_MIN, ELEV_MAX],
        "heightmap": np.round(to_heightmap(final_elevation), 4).tolist(),   # 고정 범위 정규화 0~1
        "sea_level": round(float(to_heightmap(WATER_LEVEL)), 4),          # heightmap 기준 수면 높이
    }
    return json.dumps(data, separators=(",", ":")).encode("utf-8")

VIEWER_STEP = 2   # 3D 뷰어용 축소 배율: 400×400 → 200×200 (정점 4만 개, 웹에서도 가벼움)

VIEWER_HEIGHT_SCALE = 20.0   # Godot 뷰어의 HEIGHT_SCALE과 같게 (하이트맵 1.0 = 20 단위)

def _smooth_noise(n, cells, rng):
    """n×n 부드러운 잡음 (-1~1 근처). cells = 맵 전체에 놓일 무작위 격자 수 (클수록 잘게)"""
    import scipy.ndimage as ndimage
    k = max(int(cells), 2) + 3
    z = ndimage.zoom(rng.standard_normal((k, k)), n / (k - 3), order=3)
    return z[:n, :n] / (z[:n, :n].std() + 1e-9)

def _fbm(n, cells, rng, octaves=4):
    out, amp, total = np.zeros((n, n)), 1.0, 0.0
    for o in range(octaves):
        out += amp * _smooth_noise(n, cells * 2 ** o, rng)
        total += amp
        amp *= 0.5
    return out / total

def viewer_detail(h, b, sea, seed=0):
    """3D 뷰어에서만 쓰는 바이옴별 미세 지형 (2D 지도·바이옴 경계는 그대로).
    단위: 3D 높이(하이트맵 × VIEWER_HEIGHT_SCALE). 해안 가까이에서는 약하게 해서 해안선이 바뀌지 않게 함.
    - 산: 날카로운 능선 (ridged noise)        - 설원: 완만한 눈 둔덕
    - 사막: 바람 방향으로 늘어선 사구          - 숲: 잔잔한 울퉁불퉁함
    - 평원: 아주 완만한 구릉                   - 해변: 평평하게 둠"""
    import scipy.ndimage as ndimage
    from terrain import biome_to_idx
    n = h.shape[0]
    rng = np.random.default_rng(seed)
    cell = 100.0 / (n - 1)
    yy, xx = np.mgrid[0:n, 0:n] * cell                      # 맵 좌표 (행 = 남→북)

    ridged = (1.0 - np.abs(np.clip(_fbm(n, 6, rng, 5) / 2.2, -1, 1))) ** 2.2       # 0~1, 능선에서 1
    warp = _smooth_noise(n, 5, rng)
    dune_dir = np.array([np.cos(0.6), np.sin(0.6)])
    dunes = (0.5 + 0.5 * np.sin((xx * dune_dir[0] + yy * dune_dir[1]) * 1.3 + 2.5 * warp)) ** 1.6
    styles = {   # 바이옴 → (높이 변화, 한쪽만 솟는지)
        "Mountain": 3.2 * ridged + 0.6 * _fbm(n, 30, rng, 3),
        "Snow": 0.9 * _smooth_noise(n, 12, rng) + 1.2 * ridged,
        "Desert": 0.75 * dunes + 0.25 * _smooth_noise(n, 8, rng),
        "Forest": 0.35 * _fbm(n, 40, rng, 2),
        "Plains": 0.45 * _smooth_noise(n, 7, rng),
    }
    disp = np.zeros((n, n))
    for name, d in styles.items():
        w = ndimage.gaussian_filter((b == biome_to_idx[name]).astype(float), 1.5)   # 경계에서 부드럽게 섞음
        disp += w * d

    y = (h - sea) * VIEWER_HEIGHT_SCALE
    land = y > 0
    coast = np.clip(y / 1.5, 0.0, 1.0)                      # 수면 근처일수록 약하게
    y2 = np.where(land, np.maximum(y + disp * coast, 0.04), y)
    return sea + y2 / VIEWER_HEIGHT_SCALE

def export_viewer_bytes(final_map, final_elevation, version, step=VIEWER_STEP, detail=True):
    """Godot 3D 뷰어용 경량 JSON: 하이트맵(0~1)과 바이옴 인덱스를 1/step로 줄여 한 줄 배열로.
    - Voronoi 칸의 계단이 메시에 각지게 드러나지 않도록 고도를 살짝 흐린 뒤 축소
    - 바다·호수 칸은 수면보다 조금 낮게 눌러, 흐림 때문에 물이 수면 위로 솟지 않게 함"""
    import scipy.ndimage as ndimage
    from terrain import biome_to_idx
    h = to_heightmap(ndimage.gaussian_filter(final_elevation, 1.5))[::step, ::step]
    b = final_map[::step, ::step]
    sea = float(to_heightmap(WATER_LEVEL))
    water = np.isin(b, [biome_to_idx['Ocean'], biome_to_idx['Lake']])
    h = np.where(water, np.minimum(h, sea - 0.01), np.maximum(h, sea + 0.002))
    if detail:
        h = viewer_detail(h, b, sea)
    data = {"version": version, "n": int(h.shape[0]), "sea_level": round(sea, 4), "detail": bool(detail),
            "biomes_order": BIOMES,
            "heights": np.round(h, 3).ravel().tolist(),   # 행 = 남→북, 열 = 서→동
            "biomes": b.ravel().astype(int).tolist()}
    return json.dumps(data, separators=(",", ":")).encode("utf-8")

def append_log(path, entry):
    """호출 기록 한 줄 추가 (JSON Lines). 쓸 수 없는 환경이면 조용히 넘어감."""
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=json_default) + "\n")
    except OSError:
        pass
