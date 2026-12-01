"""드래그 편집 지도: 화면에 보낼 데이터 만들기 + 화면에서 온 이벤트 처리 (Streamlit에 의존하지 않음)

화면(components/terrain_canvas/index.html)에서는 모드를 고르지 않고 바로 조작한다.
- 지형을 누르면 선택, 끌면 이동
- 선택한 지형의 테두리 손잡이(■)를 끌면 크기 조절
- 빈 곳을 더블클릭하면 새 지형 추가, 빈 곳을 클릭하면 선택 해제
- Delete 키로 선택한 지형 삭제
화면은 동작이 끝날 때(마우스를 놓을 때) 이벤트 하나를 보내고, 앱은 seq로 같은 이벤트를 한 번만 처리한다.
"""
import base64

import terrain as T

SELECTED_COLOR = "#ff1744"
HIT_STEP = 2                      # 누른 곳 판정 표의 칸 크기 (맵 단위)
EVENT_TYPES = ("select", "move", "resize", "add", "delete")

def canvas_args(png_bytes, regions, selected_id=None, size=600):
    """드래그 편집 화면에 넘길 값 (JSON으로 보낼 수 있는 것만)"""
    items = []
    for i, r in enumerate(regions, start=1):
        k = r.get("continent")
        items.append({"id": r.get("id", ""), "num": i, "x": r["center_x"], "y": r["center_y"],
                      "extent": round(float(T.region_extent(r)), 2),
                      "label": f"#{i} {r['biome']}" + (f" · 대륙 {k}" if k else " · 독립 섬" if k == 0 else ""),
                      "color": T.CONTINENT_COLORS[k] if k else "#ffffff"})
    return {"image": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
            "regions": items, "selected": selected_id, "hit": T.hit_grid(regions, HIT_STEP),
            "hit_step": HIT_STEP, "map_size": T.MAP_SIZE, "size": size, "selected_color": SELECTED_COLOR}

def parse_event(value, last_seq):
    """화면에서 온 값 → 처리할 이벤트 (이미 처리한 seq이거나 형식이 틀리면 None)"""
    if not isinstance(value, dict) or value.get("type") not in EVENT_TYPES:
        return None
    try:
        seq = float(value.get("seq"))
    except (TypeError, ValueError):
        return None
    if last_seq is not None and seq <= last_seq:
        return None
    return dict(value, seq=seq)

def _coord(v):
    return int(round(min(max(float(v), 0), T.MAP_SIZE)))

def resize_region(region, extent):
    """대략적인 반경(region_extent)이 extent가 되도록 모양에 맞는 값 하나를 바꿈 (띠 폭 등 나머지는 유지)"""
    shape, r = region.get("shape", "circle"), region["radius"]
    lo, hi, _ = T.RADIUS_RANGE[shape]
    if shape in ("circle", "ellipse"):
        region["radius"] = int(round(min(max(extent, lo), hi)))
    elif shape == "polygon":
        region["size"] = int(round(min(max(extent, T.SIZE_RANGE[0]), T.SIZE_RANGE[1])))
    elif shape in ("ring", "path"):
        region["size"] = int(round(min(max(extent - r, T.SIZE_RANGE[0]), T.SIZE_RANGE[1])))
    elif shape == "line":
        region["length"] = int(round(min(max(2 * (extent - r), 5), 120)))
    return region

def apply_event(regions, ev, quick):
    """이벤트 하나 처리 → (새 지형 목록, 선택 id, 안내 메시지, 지형 목록이 바뀌었는지)"""
    regions = [dict(r) for r in regions]
    by_id = {r.get("id"): i for i, r in enumerate(regions)}
    kind, rid = ev["type"], ev.get("id")

    if kind == "add":
        x, y = _coord(ev["x"]), _coord(ev["y"])
        new = T.normalize_regions([{"biome": quick["biome"], "shape": "circle", "center_x": x, "center_y": y,
                                    "radius": quick["radius"], "continent": quick["continent"]}])[0]
        regions.append(new)
        return regions, new["id"], f"({x}, {y})에 {quick['biome']} 지형을 추가했습니다.", True

    if kind == "select" and rid is None:
        return regions, None, None, False
    if rid not in by_id:      # 그 사이 지워진 지형 등
        return regions, None, None, False
    idx = by_id[rid]
    r = regions[idx]
    name = f"#{idx + 1} {r['biome']}"

    if kind == "select":
        return regions, rid, None, False
    if kind == "move":
        x, y = _coord(ev["x"]), _coord(ev["y"])
        if (x, y) == (r["center_x"], r["center_y"]):
            return regions, rid, None, False
        r["center_x"], r["center_y"] = x, y
        return regions, rid, f"{name}을(를) ({x}, {y})로 옮겼습니다.", True
    if kind == "resize":
        before = T.region_extent(r)
        resize_region(r, float(ev["extent"]))
        if T.region_extent(r) == before:
            return regions, rid, None, False
        return regions, rid, f"{name}의 크기를 바꿨습니다 (반경 약 {T.region_extent(r):.0f}).", True
    if kind == "delete":
        regions.pop(idx)
        return regions, None, f"{name}을(를) 삭제했습니다.", True
    return regions, rid, None, False
