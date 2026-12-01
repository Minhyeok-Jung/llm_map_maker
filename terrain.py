"""지형 계산 · 렌더링 · 지형 목록 정제/자동 배치 (Streamlit에 의존하지 않음)"""
import json
import math
import uuid

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib import font_manager
from scipy.spatial import cKDTree, Voronoi
from matplotlib.path import Path as MplPath
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import scipy.ndimage as ndimage

# --- 한글 폰트: 설치된 것만 골라 지정 (없는 폰트 이름은 경고만 쏟아내므로 제외) ---
_installed = {f.name for f in font_manager.fontManager.ttflist}
_korean = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR",
                       "Noto Sans KR", "Noto Serif CJK KR") if f in _installed]
matplotlib.rcParams["font.family"] = _korean + ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# --- 맵 상수 ---
MAP_SIZE = 100
NUM_POINTS = 2000
RESOLUTION = 400

# 고도 기준: 0 = 평지, 음수 = 물, 양수 = 산. 시작 지도는 전부 바다(OCEAN_BASE_LEVEL).
OCEAN_BASE_LEVEL = -0.6   # 아무 지형도 없는 곳의 고도 (바다)
LAND_SHARPNESS = 3.0      # 클수록 육지 가장자리가 가파름 (반경의 바깥 약 1/6만 물/해변)
WATER_LEVEL = -0.3        # 이보다 낮으면 물
BEACH_LEVEL = -0.15       # 물과 평지 사이 띠 = 해변
MOUNTAIN_LEVEL = 0.4      # 이보다 높으면 산
SNOW_LEVEL = 0.75         # 이보다 높으면 설산
ELEV_MIN, ELEV_MAX = -1.0, 1.0   # 고도 값의 고정 범위 (내보내기 정규화 기준)

# 결과 맵 바이옴 (인덱스는 언리얼 내보내기 biome_grid 값 — 순서를 바꾸지 말 것)
BIOMES = ['Ocean', 'Lake', 'River', 'Frozen_Beach', 'Beach', 'Snow', 'Mountain', 'Desert', 'Forest', 'Plains']
BIOME_COLORS = {
    'Ocean': '#1E90FF', 'Lake': '#4169E1', 'River': '#00BFFF',
    'Frozen_Beach': '#E0FFFF', 'Beach': '#FFE4B5', 'Snow': '#FFFFFF',
    'Mountain': '#8B4513', 'Desert': '#EDC9AF', 'Forest': '#228B22', 'Plains': '#7CFC00'
}
BIOME_LABELS = {
    'Ocean': '바다', 'Lake': '호수', 'River': '강', 'Frozen_Beach': '언 해변', 'Beach': '해변',
    'Snow': '눈', 'Mountain': '산', 'Desert': '사막', 'Forest': '숲', 'Plains': '평원'
}
biome_to_idx = {b: i for i, b in enumerate(BIOMES)}
cmap = mcolors.ListedColormap([BIOME_COLORS[b] for b in BIOMES])

# 배치용 지형 (LLM·에디터가 쓰는 이름)
EDITOR_BIOMES = ['Mountain', 'Mountain_Snow', 'Plains', 'Plains_Snow', 'Forest', 'Desert', 'Ocean']
LAND_BASE_BIOMES = ('Plains', 'Plains_Snow')   # 대륙의 바탕이 되는 지형

def to_heightmap(e):
    """고도(-1~1)를 0~1 하이트맵 값으로. 고정 범위라 맵이 달라도 같은 높이 = 같은 값."""
    return (np.clip(e, ELEV_MIN, ELEV_MAX) - ELEV_MIN) / (ELEV_MAX - ELEV_MIN)

# --- 지형 왜곡용 프랙탈 노이즈 ---
NOISE_GRID = 128
WARP_FACTOR = 0.55     # 공간 왜곡 크기 (지형 크기 대비 비율)
EDGE_FACTOR = 0.35     # 해안선 거칠기 (반경을 ±몇 %까지 흔들지)

def make_fractal_noise(rng, octaves=5, base_freq=3):
    """큰 굴곡 + 잔물결을 겹친 2D 프랙탈 노이즈 (-1~1). 옥타브마다 주파수 2배, 세기 절반."""
    field = np.zeros((NOISE_GRID, NOISE_GRID))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = base_freq * 2 ** o + 1
        coarse = rng.uniform(-1, 1, (n, n))
        field += amp * ndimage.zoom(coarse, NOISE_GRID / n, order=3)[:NOISE_GRID, :NOISE_GRID]
        total += amp
        amp *= 0.5
    field /= total
    return field / (np.abs(field).max() + 1e-9)

def sample_noise(field, pts):
    """맵 좌표(pts)에서 노이즈 값을 보간해 읽기"""
    c = pts / MAP_SIZE * (NOISE_GRID - 1)
    return ndimage.map_coordinates(field, [c[:, 1], c[:, 0]], order=1, mode='nearest')

# --- 지형 모양 ---
# 모든 지형은 "가중치 w = 1 - d/r"로 영향력을 정함 (뼈대 위 1, 경계 0).
# distance_to_region은 모양마다 이 식이 맞도록 '등가 거리' d를 돌려줌.
#   circle  : 중심(center)·반경(radius)
#   ellipse : 중심·장반경(radius)·단장비(aspect, 0.15~1)·회전(angle)
#   ring    : 중심·고리 반지름(size)·띠 폭의 절반(radius)          예) 환초, 고리 모양 섬
#   line    : 중심·길이(length)·방향(angle)·폭의 절반(radius)       예) 곧은 산맥, 반도
#   path    : 중심·크기(size)·회전(angle)·꺾은선 점(points, -1~1)·폭의 절반(radius)  예) S자로 휜 산맥
#   polygon : 중심·크기(size)·회전(angle)·꼭짓점(points, -1~1)·경계 부드러움(radius) 예) 초승달·하트·별 모양 섬
SHAPES = ('circle', 'ellipse', 'ring', 'line', 'path', 'polygon')
SHAPE_LABELS = {'circle': '원형', 'ellipse': '타원', 'ring': '고리', 'line': '선형',
                'path': '곡선 경로', 'polygon': '다각형'}
POINT_SHAPES = ('path', 'polygon')
SPECIAL_SHAPES = ('ellipse', 'ring', 'path', 'polygon')
SHAPE_DISTORTION = 0.5    # 특별한 모양의 왜곡 배율 (1 = 원형과 같은 왜곡)
# 원형은 해안선이 반경의 5/6 지점에 생김(기존 방식 유지). 특별한 모양은 거리에 5/6을 곱해
# 해안선이 지정한 윤곽선(타원 둘레, 고리 띠 가장자리, 경로 폭)과 일치하게 함.
OUTLINE_FIT = 5 / 6
PRIORITY_DEFAULT, PRIORITY_MIN, PRIORITY_MAX = 5, 0, 10

def _rot(deg):
    th = math.radians(deg)
    return np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])

def line_endpoints(region):
    """선형 지형의 양 끝점. 원형 등 길이가 없는 지형은 두 점이 중심으로 같음.
    선형은 중심 ± (길이/2) × (cos 각도, sin 각도). 각도 0 = 동서 방향, 90 = 남북 방향."""
    c = np.array([region['center_x'], region['center_y']], dtype=float)
    half = region.get('length', 0) / 2.0
    th = math.radians(region.get('angle', 0))
    d = np.array([math.cos(th), math.sin(th)]) * half
    return c - d, c + d

def shape_points(region):
    """path/polygon의 꼭짓점을 맵 좌표로: 중심 + 회전(angle) × (점 × size)"""
    pts = np.asarray(region.get('points') or [], dtype=float).reshape(-1, 2)
    c = np.array([region['center_x'], region['center_y']], dtype=float)
    return c + (pts * region.get('size', 20)) @ _rot(region.get('angle', 0)).T

def region_extent(region):
    """지형이 차지하는 대략적인 반경 (자동 배치에서 겹침·여백 계산용)"""
    shape, r = region.get('shape', 'circle'), region['radius']
    if shape == 'line':
        return r + region.get('length', 0) / 2.0
    if shape == 'ring':
        return region.get('size', 20) + r
    if shape == 'path':
        return region.get('size', 20) + r
    if shape == 'polygon':
        return region.get('size', 20)
    return r   # circle, ellipse(장반경)

def _segments_distance(pts, a, b):
    """점들에서 선분 a-b까지의 거리"""
    d = b - a
    L2 = float(d @ d)
    if L2 == 0:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ d) / L2, 0.0, 1.0)      # 선분 위로 투영한 위치 (0=시작, 1=끝)
    return np.linalg.norm(pts - (a + t[:, None] * d), axis=1)

def _polyline_distance(pts, verts, closed=False):
    n = len(verts)
    pairs = [(verts[i], verts[i + 1]) for i in range(n - 1)]
    if closed:
        pairs.append((verts[-1], verts[0]))
    return np.min([_segments_distance(pts, a, b) for a, b in pairs], axis=0)

def distance_to_region(pts, region):
    """점들에서 지형까지의 '등가 거리' d (가중치 w = 1 - d/radius가 되도록)"""
    shape = region.get('shape', 'circle')
    c = np.array([region['center_x'], region['center_y']], dtype=float)
    if shape == 'ellipse':
        # 회전을 되돌린 좌표에서 (u/a)² + (v/b)²의 제곱근 = 정규화 거리. 경계에서 1.
        a = float(region['radius'])
        b = max(a * region.get('aspect', 0.5), 1e-3)
        uv = (pts - c) @ _rot(region.get('angle', 0))
        return np.sqrt((uv[:, 0] / a) ** 2 + (uv[:, 1] / b) ** 2) * a * OUTLINE_FIT
    if shape == 'ring':
        # 고리 중심선(반지름 size)까지의 거리 → 띠 모양
        return np.abs(np.linalg.norm(pts - c, axis=1) - region.get('size', 20)) * OUTLINE_FIT
    if shape in POINT_SHAPES:
        verts = shape_points(region)
        if shape == 'path' and len(verts) >= 2:
            return _polyline_distance(pts, verts) * OUTLINE_FIT
        if shape == 'polygon' and len(verts) >= 3:
            # 부호 거리 s(안쪽 음수) 사용: w = 1/6 - s/radius → 윤곽선(s=0)에서 육지 융기가 정확히 수면 높이가 되어
            # 해안선 = 그린 윤곽선. 안쪽으로 radius의 5/6만큼 들어가면 w=1 (경계 부드러움)
            edge = _polyline_distance(pts, verts, closed=True)
            inside = MplPath(verts).contains_points(pts)
            return region['radius'] * 5 / 6 + np.where(inside, -edge, edge)
        return np.linalg.norm(pts - c, axis=1)      # 점이 모자라면 원형으로
    a, b = line_endpoints(region)                    # circle, line
    return _segments_distance(pts, a, b)

def region_depth(pts, region):
    """점이 지형 안쪽으로 얼마나 들어가 있는지 (경계 = 0, 바깥 음수). 자동 배치용."""
    return region['radius'] - distance_to_region(pts, region)
# --- 지형 계산 ---
_px = (np.arange(RESOLUTION) + 0.5) / RESOLUTION * MAP_SIZE
GRID_X, GRID_Y = np.meshgrid(_px, _px)                    # 결과 배열[row, col]의 맵 좌표 (row = y)
GRID_COORDS = np.column_stack([GRID_X.ravel(), GRID_Y.ravel()])

def _apply_regions(points, regions, warp, edge, distortion, temperature, relief_noise=None):
    """지형 목록을 점들의 육지 융기·고도·습도·온도에 반영.
    우선도: 겹친 곳에서 더 높은 우선도의 지형이 있으면, 그 지형이 차지하는 만큼 낮은 지형의 영향을 줄임.
    우선도가 같은 지형끼리는 지금처럼 영향을 그대로 더함(섞임)."""
    n = len(points)
    land = np.zeros(n)              # 0=바다 그대로, 1=완전한 평지 높이까지 융기
    elevation_delta = np.zeros(n)   # 평지 위로 더해지는 고도 (산) 또는 깎이는 고도 (바다)
    moisture = np.full(n, 0.5)

    # 1단계: 지형별 가중치
    weights = []
    for region in regions:
        r = region['radius']
        # 공간 왜곡(Domain Warping): 거리를 재기 전에 좌표 자체를 노이즈로 밀어 원형을 찌그러뜨림.
        # 왜곡 크기는 지형 크기에 비례 (길쭉하거나 큰 모양은 전체 크기의 15%를 더해 자연스럽게 휘게 함).
        # 모양을 직접 지정한 지형(타원·고리·경로·다각형)은 모양이 알아보이도록 왜곡을 절반으로.
        fidelity = SHAPE_DISTORTION if region.get('shape', 'circle') in SPECIAL_SHAPES else 1.0
        warp_scale = r + 0.15 * max(region_extent(region) - r, 0) * 2
        warped = points + warp * (distortion * fidelity * WARP_FACTOR * warp_scale)
        dist = distance_to_region(warped, region)
        dist = dist * (1.0 + distortion * fidelity * EDGE_FACTOR * edge)     # 해안선 거칠기
        weights.append(np.clip(1.0 - dist / r, 0.0, 1.0))         # 뼈대 위 1 → 경계 0

    # 2단계: 우선도. '차지 정도' = 육지 융기와 같은 곡선(min(1, k·w)) → 지형 안쪽 대부분에서 1
    prios = [int(r.get('priority', PRIORITY_DEFAULT)) for r in regions]
    cover = [np.minimum(1.0, w * LAND_SHARPNESS) for w in weights]
    for i, region in enumerate(regions):
        higher = [cover[j] for j in range(len(regions)) if prios[j] > prios[i]]
        w = weights[i] * (1.0 - np.max(higher, axis=0)) if higher else weights[i]
        biome = region['biome']
        if biome not in ('Ocean', 'Deep_Ocean'):
            # 육지 융기: 겹쳐도 평지 높이를 넘지 않도록 max로 합침 (산 높이는 아래에서 따로 더함)
            land = np.maximum(land, np.minimum(1.0, w * LAND_SHARPNESS))
        if biome == 'Mountain_Snow':
            elevation_delta += w * 0.9; temperature -= w * 0.8; moisture -= w * 0.2
        elif biome == 'Plains_Snow': temperature -= w * 0.9
        elif biome == 'Mountain': elevation_delta += w * 0.8
        elif biome == 'Desert': temperature += w * 0.5; moisture -= w * 0.8
        elif biome == 'Forest': moisture += w * 0.6
        elif biome in ('Ocean', 'Deep_Ocean'): elevation_delta -= w * 0.9  # 육지 안쪽을 깎아 만/호수

    # 값 범위 고정: 지형이 여러 겹 쌓여도 고도는 -1~1, 습도·온도는 0~1을 넘지 않음
    elevation = OCEAN_BASE_LEVEL * (1.0 - land) + elevation_delta
    if relief_noise is not None:
        # 평지 기복: 평지 안쪽에만 잔잔한 고도 노이즈를 더해 평지가 완전히 평평하지 않게 함.
        # - 해안 근처(육지 융기 < 1)에서는 서서히 0으로 → 해안선이 흔들리거나 내륙 웅덩이가 생기지 않음
        # - 산·바다로 고도를 바꾼 곳(|elevation_delta| > 0)에서도 서서히 0으로 → 산비탈에 점박이가 생기지 않음
        inland = np.clip((land - 0.75) / 0.25, 0.0, 1.0)
        flat = np.clip(1.0 - np.abs(elevation_delta) / 0.25, 0.0, 1.0)
        elevation = elevation + relief_noise * inland * flat
    elevation = np.clip(elevation, ELEV_MIN, ELEV_MAX)
    return elevation, np.clip(moisture, 0, 1), np.clip(temperature, 0, 1)

def _ocean_mask(points, ridge_points, is_water):
    """맵 가장자리의 물과 이어진 물 = 바다, 갇힌 물 = 호수.
    물끼리 맞닿은 Voronoi 이웃만 간선으로 둔 희소 그래프의 연결 성분으로 한 번에 계산."""
    n = len(points)
    both = is_water[ridge_points[:, 0]] & is_water[ridge_points[:, 1]]
    e = ridge_points[both]
    graph = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    near_border = ((points[:, 0] < 5) | (points[:, 0] > MAP_SIZE - 5) |
                   (points[:, 1] < 5) | (points[:, 1] > MAP_SIZE - 5))
    border_labels = np.unique(labels[is_water & near_border])
    return is_water & np.isin(labels, border_labels)

def _classify(elevation, moisture, temperature, is_water, is_ocean):
    """점별 바이옴 판정 (위에서부터 처음 맞는 조건)"""
    e, m, t = elevation, moisture, temperature
    conds = [is_water & is_ocean, is_water,
             (e < BEACH_LEVEL) & (t < 0.2), e < BEACH_LEVEL,
             (e > SNOW_LEVEL) | (t < 0.25), e > MOUNTAIN_LEVEL,
             (m < 0.3) & (t > 0.6), m > 0.6]
    names = ['Ocean', 'Lake', 'Frozen_Beach', 'Beach', 'Snow', 'Mountain', 'Desert', 'Forest']
    return np.select(conds, [biome_to_idx[b] for b in names], default=biome_to_idx['Plains'])

# --- 대륙 묶음 보정 ---
CONTINENT_MAX = 9
_cg = (np.arange(100) + 0.5) * MAP_SIZE / 100
_COARSE = np.column_stack([a.ravel() for a in np.meshgrid(_cg, _cg)])   # 연결성 판정용 100×100 격자

def _land_mask(region):
    """왜곡 없이 계산한 지형 하나의 육지 영역 (해안선 기준 w ≥ 1/6)"""
    w = 1.0 - distance_to_region(_COARSE, region) / region['radius']
    return (w >= 1.0 / 6.0).reshape(100, 100)

def continent_report(regions):
    """대륙 묶음별 상태 → {번호: {"members": [목록 순번], "connected": bool}}. 바다(Ocean)는 제외."""
    groups = {}
    for i, r in enumerate(regions):
        k = r.get("continent")
        if k is not None and k >= 1 and r["biome"] not in ("Ocean", "Deep_Ocean"):
            groups.setdefault(k, []).append(i)
    report = {}
    for k, idx in sorted(groups.items()):
        union = np.zeros((100, 100), dtype=bool)
        for i in idx:
            union |= _land_mask(regions[i])
        n_parts = ndimage.label(union)[1] if union.any() else 0
        report[k] = {"members": idx, "connected": n_parts <= 1}
    return report

def continent_bases(regions):
    """같은 대륙 번호인데 땅이 끊어진 묶음마다, 그 지형들을 감싸는 다각형 Plains 바탕을 하나 만듦.
    바탕은 우선도 0(가장 낮음)이라 묶음 안 지형의 효과를 가리지 않고 땅만 이어 줌."""
    from scipy.spatial import ConvexHull
    bases = []
    for k, info in continent_report(regions).items():
        if info["connected"] or len(info["members"]) < 2:
            continue
        union = np.zeros(len(_COARSE), dtype=bool)
        for i in info["members"]:
            union |= _land_mask(regions[i]).ravel()
        pts = _COARSE[union]
        hull = pts[ConvexHull(pts).vertices]
        if len(hull) > 48:
            hull = hull[np.linspace(0, len(hull) - 1, 48).astype(int)]
        center = (hull.max(0) + hull.min(0)) / 2
        size = float(np.abs(hull - center).max()) + 1e-6
        bases.append({"id": f"auto-base-{k}", "biome": "Plains", "shape": "polygon",
                      "center_x": float(center[0]), "center_y": float(center[1]), "size": size,
                      "radius": 6, "angle": 0, "priority": 0, "continent": k, "auto_base": True,
                      "points": _round_points((hull - center) / size)})
    return bases

RELIEF_DEFAULT = 0.1    # 평지 기복 노이즈 세기 (0 = 완전히 평평, 이전 버전과 같음). 슬라이더 최대 0.2

def _relief_shape(noise, std):
    """표준편차 기준으로 맞춘 노이즈를 [-0.7, +1.0] 범위로: 언덕은 relief만큼 솟고, 골은 0.7배만 꺼짐.
    → relief 0.2에서도 가장 낮은 곳이 -0.14로 해변 경계(-0.15) 위라 내륙에 해변 얼룩이 생기지 않음."""
    return np.clip(noise / std, -1.4, 2.0) / 2.0

def generate_terrain(regions, n_layers, use_latitude=False, seed=0, distortion=1.0, relief=RELIEF_DEFAULT,
                     continent_fix=True):
    """지형 목록 → (바이옴 인덱스 배열, 고도 배열), 둘 다 RESOLUTION×RESOLUTION.
    같은 입력 + 같은 시드 → 항상 같은 결과."""
    rng = np.random.default_rng(seed)
    if continent_fix:
        regions = list(regions) + continent_bases(regions)   # 끊어진 대륙 묶음을 잇는 바탕 추가
    # 왜곡 노이즈는 모든 레이어가 공유해야 투표 후에도 모양이 유지됨
    noise_rng = np.random.default_rng(seed + 9973)
    warp_x_field, warp_y_field, edge_field = (make_fractal_noise(noise_rng) for _ in range(3))
    # 평지 기복용 노이즈: 왜곡 노이즈보다 촘촘한 언덕 크기 (기존 세 노이즈 뒤에 만들어 기존 모양은 그대로 유지)
    relief_field = make_fractal_noise(noise_rng, octaves=4, base_freq=5)
    relief_std = float(relief_field.std()) + 1e-9

    n_pix = RESOLUTION * RESOLUTION
    votes = np.zeros((len(BIOMES), n_pix), dtype=np.int32)
    elevation_sum = np.zeros(n_pix)
    pix = np.arange(n_pix)

    for _ in range(n_layers):
        points = rng.random((NUM_POINTS, 2)) * MAP_SIZE
        vor = Voronoi(points)
        if use_latitude:
            # 위도 기후: 적도 따뜻, 극지방 추움 → 극지방 자동 눈
            equator_dist = np.abs(points[:, 1] - MAP_SIZE / 2) / (MAP_SIZE / 2)
            temperature = np.clip(1.0 - equator_dist + rng.uniform(-0.1, 0.1, NUM_POINTS), 0, 1)
        else:
            temperature = np.full(NUM_POINTS, 0.5)
        warp = np.column_stack([sample_noise(warp_x_field, points), sample_noise(warp_y_field, points)])
        edge = sample_noise(edge_field, points)

        relief_noise = _relief_shape(sample_noise(relief_field, points), relief_std) * relief if relief > 0 else None
        elevation, moisture, temperature = _apply_regions(points, regions, warp, edge, distortion,
                                                          temperature, relief_noise)
        is_water = elevation < WATER_LEVEL
        is_ocean = _ocean_mask(points, vor.ridge_points, is_water)
        point_biomes = _classify(elevation, moisture, temperature, is_water, is_ocean)

        # 픽셀마다 가장 가까운 점 (계산 시간의 대부분 → 모든 CPU 코어로 병렬 검색, 결과는 동일)
        _, nearest = cKDTree(points).query(GRID_COORDS, workers=-1)
        votes[point_biomes[nearest], pix] += 1             # 픽셀마다 한 표
        elevation_sum += elevation[nearest]

    votes[biome_to_idx['Lake']] *= 3   # 호수 가중치
    final_map = votes.argmax(axis=0).reshape(RESOLUTION, RESOLUTION)
    final_elevation = (elevation_sum / n_layers).reshape(RESOLUTION, RESOLUTION)
    return final_map, final_elevation

# --- 렌더링 ---
def _draw_outline(ax, r):
    """지형 번호 표시 모드에서 모양의 뼈대·윤곽을 점선으로"""
    style = dict(ls='--', lw=1.1, color='black', alpha=0.65, fill=False)
    shape, c = r.get('shape', 'circle'), (r['center_x'], r['center_y'])
    if shape == 'line':
        a, b = line_endpoints(r)
        ax.plot([a[0], b[0]], [a[1], b[1]], ls='--', lw=1.2, color='black', alpha=0.7)
    elif shape == 'ellipse':
        ax.add_patch(mpatches.Ellipse(c, 2 * r['radius'], 2 * r['radius'] * r.get('aspect', 0.5),
                                      angle=r.get('angle', 0), **style))
    elif shape == 'ring':
        ax.add_patch(mpatches.Circle(c, r.get('size', 20), **style))
    elif shape == 'path':
        v = shape_points(r)
        ax.plot(v[:, 0], v[:, 1], ls='--', lw=1.2, color='black', alpha=0.7)
    elif shape == 'polygon':
        ax.add_patch(mpatches.Polygon(shape_points(r), closed=True, **style))

SHADE_EXAGGERATION = 25   # 음영 계산 시 고도 과장 배율 (클수록 산이 도드라짐)

def _hillshade(rgb, final_map, final_elevation, azimuth=315, altitude=45):
    """고도 음영: 북서쪽 빛을 기준으로 빛을 받는 경사는 밝게, 반대쪽은 어둡게.
    평지는 원래 색 그대로 두고 경사면만 바꿔 색이 바래지 않게 함. 물(평평한 바다·호수)은 제외."""
    z = ndimage.gaussian_filter(final_elevation, 3.5) * SHADE_EXAGGERATION   # Voronoi 칸 계단 제거
    gy, gx = np.gradient(z)                      # 배열 행 방향 = 북쪽(+y), 열 방향 = 동쪽(+x)
    normal = np.stack([-gx, -gy, np.ones_like(z)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    az, alt = math.radians(azimuth), math.radians(altitude)
    light = np.array([math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)])
    intensity = normal @ light                   # 평지 = sin(고도각)
    factor = np.clip(1.0 + 1.3 * (intensity - math.sin(alt)), 0.68, 1.25)
    land = ~np.isin(final_map, [biome_to_idx['Ocean'], biome_to_idx['Lake']])
    return np.where(land[..., None], np.clip(rgb * factor[..., None], 0, 1), rgb)

def map_rgb_image(final_map, final_elevation, shade=True):
    """여백·축 없는 지도 그림(uint8 RGB, 북쪽이 위). 클릭 편집 지도의 배경으로 씀."""
    rgb = cmap(final_map)[..., :3]
    if shade:
        rgb = _hillshade(rgb, final_map, final_elevation)
    edges = np.zeros(final_map.shape, dtype=bool)
    edges[:-1, :] |= final_map[:-1, :] != final_map[1:, :]
    edges[:, :-1] |= final_map[:, :-1] != final_map[:, 1:]
    rgb = np.where(edges[..., None], rgb * 0.55, rgb)
    return (np.clip(rgb, 0, 1)[::-1] * 255).astype(np.uint8)   # 배열 행 0 = 남쪽 → 그림 위쪽이 북쪽이 되게 뒤집음

def hit_grid(regions, step=2):
    """드래그 편집 화면용 '이 칸을 누르면 어느 지형인가' 표. region_at과 같은 규칙
    (안쪽에 있는 지형 중 우선도 높은 것 → 작은 것 → 나중 것). 칸 순서: 남쪽 행부터, 각 행은 서→동. 없으면 -1."""
    n = int(MAP_SIZE // step)
    c = (np.arange(n) + 0.5) * step
    gx, gy = np.meshgrid(c, c)                          # 행 = y(남→북), 열 = x(서→동)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    best = np.full(len(pts), -1)
    best_key = [None] * len(pts)
    for i, r in enumerate(regions):
        inside = np.flatnonzero(region_depth(pts, r) >= 0)
        key = (r.get('priority', PRIORITY_DEFAULT), -region_extent(r), i)
        for j in inside:
            if best_key[j] is None or key > best_key[j]:
                best[j], best_key[j] = i, key
    return best.tolist()

def region_at(regions, x, y, near=8.0):
    """클릭한 점 (x, y)에 있는 지형의 목록 순번. 여러 개면 가장 안쪽(깊이 최대), 없으면 near 이내 가장 가까운 중심.
    아무것도 없으면 None."""
    if not regions:
        return None
    pt = np.array([[x, y]], dtype=float)
    depth = np.array([region_depth(pt, r)[0] for r in regions])
    inside = np.flatnonzero(depth >= 0)
    if len(inside):
        # 겹친 곳에서는 더 구체적인 지형을 고름: 우선도 높은 것 → 크기가 작은 것 → 목록에서 나중 것
        # (가장 깊은 것을 고르면 아래 깔린 큰 대륙 바탕이 항상 선택되어 버림)
        return int(max(inside, key=lambda i: (regions[i].get('priority', PRIORITY_DEFAULT),
                                              -region_extent(regions[i]), i)))
    d = np.array([math.hypot(r['center_x'] - x, r['center_y'] - y) for r in regions])
    return int(np.argmin(d)) if d.min() <= near else None

CONTINENT_COLORS = ['#ffffff', '#ffb347', '#b39ddb', '#80deea', '#f48fb1', '#c5e1a5', '#fff59d', '#bcaaa4', '#90caf9', '#ef9a9a']

def render_map(final_map, final_elevation, regions=(), shade=True, grid=True, legend=True, labels=False,
               bases=()):
    """바이옴 맵 그림. shade=고도 음영, grid=좌표 격자·방위, legend=범례, labels=지형 번호."""
    rgb = cmap(final_map)[..., :3]
    if shade:
        rgb = _hillshade(rgb, final_map, final_elevation)

    fig, ax = plt.subplots(figsize=(10, 10))
    ext = [0, MAP_SIZE, 0, MAP_SIZE]
    ax.imshow(rgb, origin='lower', extent=ext, interpolation='nearest')

    edges = np.zeros(final_map.shape, dtype=bool)
    edges[:-1, :] |= final_map[:-1, :] != final_map[1:, :]
    edges[:, :-1] |= final_map[:, :-1] != final_map[:, 1:]
    edge_img = np.zeros(final_map.shape + (4,))
    edge_img[edges] = [0, 0, 0, 0.45 if shade else 0.6]
    ax.imshow(edge_img, origin='lower', extent=ext, interpolation='nearest')

    if grid:
        ticks = range(0, MAP_SIZE + 1, 10)
        ax.set_xticks(ticks); ax.set_yticks(ticks)
        ax.tick_params(labelsize=9, length=3)
        ax.grid(color='white', alpha=0.35, linewidth=0.6)
        ax.set_xlabel("X (서 → 동)", fontsize=10); ax.set_ylabel("Y (남 → 북)", fontsize=10)
        ax.annotate("N", xy=(95, 98), xytext=(95, 88), ha='center', va='center', fontsize=14,
                    fontweight='bold', arrowprops=dict(arrowstyle='-|>', color='black', lw=1.5),
                    bbox=dict(boxstyle='circle,pad=0.2', fc='white', ec='black', lw=0.8))
    else:
        ax.axis('off')

    if labels:
        for b in bases:   # 자동 보정한 대륙 바탕: 묶음 색 점선
            ax.add_patch(mpatches.Polygon(shape_points(b), closed=True, fill=False, ls=':', lw=1.6,
                                          ec=CONTINENT_COLORS[b['continent']], alpha=0.95))
            ax.add_patch(mpatches.Polygon(shape_points(b), closed=True, fill=False, ls=':', lw=0.6, ec='black'))
        used = []   # 이미 놓은 번호 위치: 중심이 겹치는 지형은 번호를 아래로 비켜 놓음
        for i, r in enumerate(regions, start=1):
            _draw_outline(ax, r)
            x, y = r['center_x'], r['center_y']
            while any(abs(x - ux) < 4 and abs(y - uy) < 3.5 for ux, uy in used):
                y -= 4
            used.append((x, y))
            k = r.get('continent')
            box = CONTINENT_COLORS[k] if k else 'white'          # 대륙 묶음마다 번호 상자 색
            ax.text(x, y, str(i) if not k else f"{i}·{k}", ha='center', va='center', fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.25', fc=box, ec='black', lw=0.8, alpha=0.9))

    if legend:
        present = [b for b in BIOMES if (final_map == biome_to_idx[b]).any()]
        handles = [mpatches.Patch(facecolor=BIOME_COLORS[b], edgecolor='black', linewidth=0.5,
                                  label=BIOME_LABELS[b]) for b in present]
        ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, -0.06 if grid else -0.01),
                  ncol=min(len(handles), 6), frameon=False, fontsize=11)

    ax.set_xlim(0, MAP_SIZE); ax.set_ylim(0, MAP_SIZE)
    return fig

# --- 지형 목록 표현 ---
def _round_points(points):
    return [[round(float(x), 3), round(float(y), 3)] for x, y in points]

def core_region(r):
    """렌더링에 영향을 주는 값만 (UI용 id 등은 제외)"""
    shape = r.get("shape", "circle")
    out = {"biome": r["biome"], "shape": shape,
           "center_x": int(r["center_x"]), "center_y": int(r["center_y"]),
           "radius": int(r["radius"]), "length": int(r.get("length", 0)),
           "angle": int(r.get("angle", 0)), "priority": int(r.get("priority", PRIORITY_DEFAULT)),
           "continent": r.get("continent")}
    if shape in ("ring",) + POINT_SHAPES:
        out["size"] = int(r.get("size", 20))
    if shape == "ellipse":
        out["aspect"] = round(float(r.get("aspect", 0.5)), 2)
    if shape in POINT_SHAPES:
        out["points"] = _round_points(r.get("points") or [])
    return out

def regions_to_key(regions):
    """렌더링 입력을 정렬된 JSON 문자열로 → 캐시 키"""
    return json.dumps([core_region(r) for r in regions], sort_keys=True)

def new_id():
    return uuid.uuid4().hex[:8]

def _coord(v):
    """좌표 하나를 0~MAP_SIZE 정수로. 비었거나 숫자가 아니면 None."""
    try:
        return int(np.clip(float(v), 0, MAP_SIZE))
    except (TypeError, ValueError):
        return None

def _num(v, lo, hi, default, cast=int):
    try:
        return cast(np.clip(float(v), lo, hi))
    except (TypeError, ValueError):
        return default

def _angle(v, period, default=0):
    """각도는 회전값이므로 범위를 넘으면 잘라내지 않고 감쌈 (200° → 타원 20°, 다각형 200°)"""
    try:
        return int(round(float(v))) % period
    except (TypeError, ValueError):
        return default

def _polygon_area(points):
    p = np.asarray(points, dtype=float)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))

def _clean_points(points, min_n, max_n=64):
    """[-1, 1] 범위 꼭짓점 목록 검증. 형식이 틀리거나 점이 모자라면 None."""
    if not isinstance(points, list):
        return None
    out = []
    for p in points[:max_n]:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                out.append([float(np.clip(float(p[0]), -1, 1)), float(np.clip(float(p[1]), -1, 1))])
            except (TypeError, ValueError):
                continue
    if len(out) < min_n:
        return None
    if min_n >= 3 and _polygon_area(out) < 0.05:   # 점이 한쪽으로 몰린 찌그러진 다각형 (지도 좌표를 넣은 경우 등)
        return None
    return _round_points(out)

# 모양별 값 범위: (radius 최소, 최대, 기본) — radius의 의미는 모양마다 다름 (SHAPES 설명 참고)
RADIUS_RANGE = {"circle": (5, 50, 15), "ellipse": (5, 50, 20), "ring": (2, 20, 6),
                "line": (3, 25, 8), "path": (3, 25, 7), "polygon": (3, 20, 8)}
SIZE_RANGE = (5, 50)
SIZE_DEFAULT = {"ring": 20, "path": 25, "polygon": 20}

def _continent(v):
    """대륙 묶음 번호: None = 지정 안 함(예전 방식), 0 = 따로 떨어진 섬, 1~CONTINENT_MAX = 같은 번호끼리 한 대륙"""
    if v is None:
        return None
    try:
        return int(np.clip(int(float(v)), 0, CONTINENT_MAX))
    except (TypeError, ValueError):
        return None

def _finish(r, shape, rid, biome, x, y, rng, **vals):
    """모양별 필드를 범위 안으로 정리한 내부 표현 하나"""
    lo, hi, d = RADIUS_RANGE[shape]
    out = {"id": rid, "biome": biome, "shape": shape, "center_x": x, "center_y": y,
           "continent": _continent(r.get("continent")),
           "radius": _num(r.get("radius"), lo, hi, d), "length": 0, "angle": 0,
           "priority": _num(r.get("priority"), PRIORITY_MIN, PRIORITY_MAX, PRIORITY_DEFAULT)}
    if shape == "ellipse":
        out["aspect"] = _num(r.get("aspect"), 0.15, 1.0, 0.5, float)
        out["angle"] = _angle(r.get("angle"), 180)
    elif shape == "ring":
        out["size"] = _num(r.get("size"), *SIZE_RANGE, SIZE_DEFAULT["ring"])
    elif shape == "line":
        out["length"], out["angle"] = vals["length"], vals["angle"]
    elif shape in POINT_SHAPES:
        out["size"] = _num(r.get("size"), *SIZE_RANGE, SIZE_DEFAULT[shape])
        out["angle"] = _angle(r.get("angle"), 360)
        out["points"] = vals["points"]
    return out

def normalize_regions(regions, keep_ids=False):
    """내부 형식 지형 목록 검증 — 프로젝트 파일 불러오기용"""
    out = []
    for r in regions if isinstance(regions, list) else []:
        if not isinstance(r, dict) or r.get("biome") not in EDITOR_BIOMES:
            continue
        x, y = _coord(r.get("center_x")), _coord(r.get("center_y"))
        if x is None or y is None:
            continue
        shape = r.get("shape") if r.get("shape") in SHAPES else "circle"
        vals = {}
        if shape == "line":
            vals = {"length": _num(r.get("length"), 5, 120, 40), "angle": _angle(r.get("angle"), 180)}
        elif shape in POINT_SHAPES:
            vals["points"] = _clean_points(r.get("points"), 2 if shape == "path" else 3)
            if vals["points"] is None:
                shape = "circle"
        rid = r.get("id") if keep_ids and r.get("id") else new_id()
        out.append(_finish(r, shape, rid, r["biome"], x, y, None, **vals))
    return out

def sanitize_regions(regions, existing=None, rng=None):
    """LLM이 준 지형 목록 정제: 잘못된 바이옴·누락 값·범위 밖 좌표 처리,
    선형(시작점/끝점)을 내부 형식(중심·길이·각도)으로 변환, 점 목록 검증, 빈 위치는 자동 배치."""
    rng = rng or np.random.default_rng()
    existing_ids = {r.get("id") for r in existing or []}
    clean = []
    for r in regions:
        if not isinstance(r, dict):
            continue
        biome = r.get("biome")
        if biome == "Snow":
            biome = "Mountain_Snow"
        if biome not in EDITOR_BIOMES:
            continue
        shape = r.get("shape") if r.get("shape") in SHAPES else "circle"
        x, y = _coord(r.get("center_x")), _coord(r.get("center_y"))
        vals = {}
        if shape == "line":
            ends = [_coord(r.get(k)) for k in ("x1", "y1", "x2", "y2")]
            if None not in ends:
                x1, y1, x2, y2 = ends
                x, y = round((x1 + x2) / 2), round((y1 + y2) / 2)
                vals = {"length": int(np.clip(math.hypot(x2 - x1, y2 - y1), 5, 120)),
                        "angle": int(round(math.degrees(math.atan2(y2 - y1, x2 - x1)))) % 180}
            else:   # 끝점이 없으면 길이 40, 방향은 주어진 각도 또는 무작위
                vals = {"length": 40, "angle": _angle(r.get("angle"), 180, int(rng.integers(0, 180)))}
        elif shape in POINT_SHAPES:
            vals["points"] = _clean_points(r.get("points"), 2 if shape == "path" else 3)
            if vals["points"] is None:      # 점이 없거나 잘못됐으면 원형으로 대체
                shape = "circle"
        if x is None or y is None:
            x = y = None  # 위치 미지정 → auto_place가 배치
        rid = r.get("id") if r.get("id") and r.get("id") in existing_ids else new_id()
        clean.append(_finish(r, shape, rid, biome, x, y, rng, **vals))
    return auto_place(clean, rng=rng)

def auto_place(regions, n_candidates=300, rng=None):
    """위치(center_x/center_y)가 None인 지형을 맵 전체에 고르게 흩어 배치.
    - Mitchell's best-candidate 변형: 후보 점을 여러 개 뽑아 기존 지형과 겹치지 않는 후보 중 무작위 선택
    - 산/숲/사막 등은 이미 배치된 대륙(Plains) 안의 후보만 사용 (대륙이 없으면 맵 전체)
    - 큰 지형부터 배치해 대륙이 먼저 자리 잡게 함. 모양마다 실제 크기(region_extent)로 계산"""
    rng = rng or np.random.default_rng()
    for r in regions:
        r.setdefault("shape", "circle"); r.setdefault("length", 0); r.setdefault("angle", 0)
        r.setdefault("priority", PRIORITY_DEFAULT); r.setdefault("continent", None)
    placed = [r for r in regions if r["center_x"] is not None]
    pending = [r for r in regions if r["center_x"] is None]
    pending.sort(key=lambda r: (r["biome"] not in LAND_BASE_BIOMES, -region_extent(r)))

    for r in pending:
        ext = region_extent(r)
        margin = min(ext + 3, 45)             # 지형 전체가 맵 안에 들어오게
        cand = rng.uniform(margin, MAP_SIZE - margin, size=(n_candidates, 2))

        k = r.get("continent")
        if r["biome"] not in LAND_BASE_BIOMES and k != 0:      # 독립 섬(0)은 대륙 안에 넣지 않음
            # 대륙 묶음이 있으면 같은 묶음의 대륙 바탕 안에만, 지정 안 함이면 아무 대륙 바탕 안에
            lands = [p for p in placed if p["biome"] in LAND_BASE_BIOMES
                     and (k is None or p.get("continent") == k)]
            if lands:
                # 대륙 안에 완전히 들어가는 후보만 (깊이 ≥ 자기 크기). 없으면 대륙 안이기만 하면 됨
                depth = np.max([region_depth(cand, p) for p in lands], axis=0)
                for need in (ext, 0.0):
                    if (depth >= need).any():
                        cand = cand[depth >= need]
                        break

        if k is not None:
            # 대륙 묶음: 같은 묶음 지형 가까이(가장자리 간 10 이내), 다른 묶음·독립 섬과는 8 이상 떨어지게
            same = [p for p in placed if k >= 1 and p.get("continent") == k]
            diff = [p for p in placed if p.get("continent") is not None and (k == 0 or p.get("continent") != k)]
            ok = np.ones(len(cand), dtype=bool)
            if diff:
                ok &= np.min([-region_depth(cand, p) - ext for p in diff], axis=0) >= 8
            if same:
                ok &= np.min([-region_depth(cand, p) - ext for p in same], axis=0) <= 10
            if ok.any():
                cand = cand[ok]

        others = [p for p in placed
                  if not (p["biome"] in LAND_BASE_BIOMES and r["biome"] not in LAND_BASE_BIOMES)]
        if others:
            # 다른 지형과의 '가장자리 간 거리'(= -깊이 - 내 크기). 겹치지 않는 후보(gap ≥ 0) 중 무작위.
            # 그런 후보가 없으면 가장 덜 겹치는 상위 10% 중 무작위. (대륙 바탕과는 겹쳐야 하므로 제외)
            gap = np.min([-region_depth(cand, p) - ext for p in others], axis=0)
            good = np.flatnonzero(gap >= 0)
            if len(good) == 0:
                good = np.flatnonzero(gap >= np.quantile(gap, 0.9))
            best = cand[rng.choice(good)]
        else:
            best = cand[rng.integers(len(cand))]

        r["center_x"], r["center_y"] = int(round(best[0])), int(round(best[1]))
        placed.append(r)
    return regions

# --- 에디터용 모양 프리셋 (꼭짓점 좌표는 -1~1, 동쪽 +x, 북쪽 +y) ---
def _arc(cx, cy, rad, a0, a1, n):
    t = np.radians(np.linspace(a0, a1, n))
    return np.column_stack([cx + rad * np.cos(t), cy + rad * np.sin(t)])

def _normalize_preset(pts):
    pts = np.asarray(pts, dtype=float)
    pts = pts - (pts.max(0) + pts.min(0)) / 2
    return _round_points(pts / np.abs(pts).max())

_heart_t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
POLYGON_PRESETS = {
    "초승달": _normalize_preset(np.vstack([_arc(0, 0, 1.0, 40, 320, 14), _arc(0.45, 0, 0.75, 290, 70, 10)])),
    "하트": _normalize_preset(np.column_stack([16 * np.sin(_heart_t) ** 3,
                                             13 * np.cos(_heart_t) - 5 * np.cos(2 * _heart_t)
                                             - 2 * np.cos(3 * _heart_t) - np.cos(4 * _heart_t)])),
    "별": _normalize_preset([[(1.0 if i % 2 == 0 else 0.45) * math.cos(math.radians(90 + 36 * i)),
                             (1.0 if i % 2 == 0 else 0.45) * math.sin(math.radians(90 + 36 * i))] for i in range(10)]),
    "L자": _normalize_preset([[-1, 1], [-0.35, 1], [-0.35, -0.35], [1, -0.35], [1, -1], [-1, -1]]),
    "삼각형": _normalize_preset([[0, 1], [-0.9, -0.7], [0.9, -0.7]]),
}
PATH_PRESETS = {
    "S자": _normalize_preset(np.column_stack([np.linspace(-1, 1, 12), 0.55 * np.sin(np.linspace(-np.pi, np.pi, 12))])),
    "ㄱ자": _normalize_preset([[-1, 0.8], [0.8, 0.8], [0.8, -1]]),
    "반원 호": _normalize_preset(_arc(0, 0, 1, 180, 0, 10)),
}
