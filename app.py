"""AI Interactive Map Editor — Streamlit 화면 (실행: streamlit run app.py)
모듈 구성: terrain.py(지형 계산·렌더링) · llm.py(LLM 연동) · evaluation.py(평가) · storage.py(파일 입출력)"""
import hashlib
import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components
from openai import APIError

import terrain as T
import llm as L
import evaluation as E
import storage as S
import viewer_server as V
import clickmap as CM
from pathlib import Path
from PIL import Image

st.set_page_config(page_title="AI Interactive Map Editor", layout="wide")

# BAZE API Gateway. 키는 코드에 넣지 말고 환경 변수로 설정 (PowerShell: $env:BAZE_API_KEY="...")
BAZE_API_KEY = os.getenv("BAZE_API_KEY")
BAZE_BASE_URL = os.getenv("BAZE_BASE_URL", L.DEFAULT_BASE_URL)
DEFAULT_MODEL = os.getenv("BAZE_MODEL", "gemini-3.5-flash-lite")
LOG_PATH = "llm_log.jsonl"   # LLM 호출 기록이 한 줄씩 쌓이는 파일 (앱 실행 폴더)
HISTORY_LIMIT = 50           # 되돌리기 최대 단계

# 드래그 편집 지도: 빌드 도구 없이 만든 양방향 컴포넌트 (components/terrain_canvas/index.html)
terrain_canvas = components.declare_component(
    "terrain_canvas", path=str(Path(__file__).parent / "components" / "terrain_canvas"))

# ---------------------------------------------------------------------------
# 캐시: 지형 계산(무거움)과 그림(보기 옵션)을 따로 캐시 → 보기 옵션만 바꾸면 지형은 재계산하지 않음
# ---------------------------------------------------------------------------
@st.cache_resource
def get_client():
    return L.make_client(BAZE_API_KEY, BAZE_BASE_URL)

@st.cache_data(ttl=600, show_spinner=False)
def cached_model_ids():
    return L.list_model_ids(get_client())

@st.cache_data(max_entries=30, show_spinner=False)
def cached_terrain(regions_key, n_layers, use_latitude, seed, distortion, relief, continent_fix):
    return T.generate_terrain(json.loads(regions_key), n_layers, use_latitude, seed, distortion, relief,
                              continent_fix)

@st.cache_data(max_entries=60, show_spinner=False)
def cached_png(regions_key, n_layers, use_latitude, seed, distortion, relief, continent_fix,
               shade, grid, legend, labels):
    final_map, final_elevation = cached_terrain(regions_key, n_layers, use_latitude, seed, distortion, relief,
                                                continent_fix)
    regions = json.loads(regions_key)
    fig = T.render_map(final_map, final_elevation, regions, shade=shade, grid=grid, legend=legend, labels=labels,
                       bases=T.continent_bases(regions) if continent_fix else ())
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
    plt.close(fig)  # 그림 객체를 닫아 메모리 누적 방지
    return buf.getvalue()

@st.cache_resource
def start_viewer_server():
    """Godot 3D 뷰어용 로컬 서버를 앱 실행 동안 한 번만 시작 → (서버, 오류 메시지)"""
    return V.start()

def sync_viewer_data(terrain_args):
    """맵이 바뀌었을 때만 3D 뷰어용 데이터 파일을 갱신 (Godot이 1초마다 버전을 확인해 다시 그림)"""
    version = hashlib.sha1(repr(terrain_args).encode()).hexdigest()[:12]
    if st.session_state.get("viewer_version") != version:
        final_map, final_elevation = cached_terrain(*terrain_args)
        V.write_terrain(S.export_viewer_bytes(final_map, final_elevation, version), version)
        st.session_state.viewer_version = version
    return version

@st.cache_data(max_entries=30, show_spinner=False)
def cached_click_png(regions_key, n_layers, use_latitude, seed, distortion, relief, continent_fix, shade):
    """드래그 편집 지도의 배경: 축·여백 없는 지도 그림 (차트 좌표와 정확히 겹치도록)"""
    final_map, final_elevation = cached_terrain(regions_key, n_layers, use_latitude, seed, distortion, relief,
                                                continent_fix)
    buf = io.BytesIO()
    Image.fromarray(T.map_rgb_image(final_map, final_elevation, shade)).save(buf, format="PNG", optimize=True)
    return buf.getvalue()

@st.cache_data(max_entries=3, show_spinner=False)
def cached_unreal_export(regions_key, n_layers, use_latitude, seed, distortion, relief, continent_fix):
    return S.export_unreal_bytes(*cached_terrain(regions_key, n_layers, use_latitude, seed, distortion, relief,
                                                 continent_fix))

# ---------------------------------------------------------------------------
# 세션 상태
# ---------------------------------------------------------------------------
DEFAULTS = {
    "regions": [], "chat_history": [], "seed": 0, "llm_log": [], "last_call": None,
    "history": [], "history_pos": -1, "bench_results": None, "export_key": None,
    "pending_question": None, "pending_mode": "new", "ai_notice": None,
    "selected_region": None, "canvas_seq": None, "click_notice": None, "widget_gen": 0,
    "map_view": "🖱️ 드래그 편집", "quick_biome": "Plains", "quick_radius": 15, "quick_ct": 1,
    # 위젯 값 (key로 연결 — 프로젝트 불러오기에서 코드로 바꿀 수 있도록 기본값은 여기서만 지정)
    "set_layers": 5, "set_distortion": 1.0, "set_latitude": False, "set_relief": T.RELIEF_DEFAULT, "set_continent_fix": True,
    "view_shade": True, "view_grid": True, "view_legend": True, "view_labels": True,
}
REGION_WIDGET_PREFIX = "rg_"   # 지형별 슬라이더 key 접두사: rg_<필드>_<지형id>_<세대>
REGION_FIELDS = (("center_x", "x"), ("center_y", "y"), ("radius", "r"), ("length", "l"), ("angle", "a"),
                 ("size", "sz"), ("aspect", "asp"), ("priority", "pr"), ("continent", "ct"))

def init_state():
    for k, v in DEFAULTS.items():
        if k not in st.session_state:
            st.session_state[k] = v.copy() if isinstance(v, list) else v

def region_widget_key(short, uid):
    """지형 슬라이더 key. 코드로 지형을 바꿀 때마다 '세대' 번호를 올려 완전히 새 위젯으로 만든다.
    (key가 같으면 최신 Streamlit은 브라우저 쪽 위젯이 예전 값을 기억했다가 다음 조작 때 되돌려 보내,
     드래그·AI 수정·되돌리기로 바꾼 값이 다시 옛 값으로 돌아가는 문제가 있었음)"""
    return f"{REGION_WIDGET_PREFIX}{short}_{uid}_{st.session_state.widget_gen}"

def sync_regions_from_widgets():
    """직전 상호작용에서 움직인 슬라이더 값을 실행 초반에 지형 목록에 반영.
    (사이드바의 저장 버튼 등이 한 박자 늦은 값을 쓰지 않도록)"""
    for r in st.session_state.regions:
        for field, short in REGION_FIELDS:
            k = region_widget_key(short, r.get('id'))
            if k in st.session_state:
                r[field] = st.session_state[k]

def set_regions(regions):
    """지형 목록을 코드로 교체 (AI 결과, 되돌리기, 불러오기).
    Streamlit은 key가 같은 슬라이더의 이전 값을 기억해 새 값을 덮어쓰므로, 지형 슬라이더 상태를 비움."""
    st.session_state.regions = regions
    st.session_state.widget_gen += 1        # 새 key → 슬라이더가 새 값으로 다시 만들어짐
    for k in [k for k in st.session_state.keys() if isinstance(k, str) and k.startswith(REGION_WIDGET_PREFIX)]:
        del st.session_state[k]             # 옛 세대 상태 정리

def _snapshot(regions):
    return json.dumps([{"id": r.get("id"), **T.core_region(r)} for r in regions], ensure_ascii=False)

def record_history():
    """실행이 끝날 때 지형 목록이 직전 기록과 다르면 새 단계로 저장 (되돌린 뒤 바꾸면 '다시 실행' 기록은 버림)"""
    snap = _snapshot(st.session_state.regions)
    hist, pos = st.session_state.history, st.session_state.history_pos
    if pos >= 0 and hist[pos] == snap:
        return
    del hist[pos + 1:]
    hist.append(snap)
    if len(hist) > HISTORY_LIMIT:
        del hist[0]
    st.session_state.history_pos = len(hist) - 1

def restore_history(pos):
    st.session_state.history_pos = pos
    set_regions(json.loads(st.session_state.history[pos]))

def log_llm_call(entry):
    st.session_state.llm_log.append(entry)
    S.append_log(LOG_PATH, entry)

def ask_llm(client, model, user_input, mode):
    """에디터용 호출: 대화 기록을 이어 붙이고 측정값을 기록 → (계획 데이터, 측정값)"""
    history = st.session_state.chat_history
    content = L.build_user_message(user_input, mode, st.session_state.regions)
    entry = {"time": datetime.now().isoformat(timespec="seconds"), "source": "editor",
             "mode": mode, "prompt": user_input, "model": model}
    try:
        text, meta = L.llm_complete(client, model, L.build_messages(content, history))
        entry.update(meta)
        data = L.validate_plan(L.parse_json(text))
        entry.update(status=data["status"], n_regions=len(data["regions"]), error=None)
    except Exception as e:
        entry.update(status="error", error=f"{type(e).__name__}: {e}")
        log_llm_call(entry)
        raise
    log_llm_call(entry)
    history += [{"role": "user", "content": content}, {"role": "assistant", "content": text}]
    return data, entry

def current_settings():
    return {"n_layers": st.session_state.set_layers, "distortion": st.session_state.set_distortion,
            "relief": st.session_state.set_relief, "continent_fix": st.session_state.set_continent_fix,
            "use_latitude": st.session_state.set_latitude, "seed": st.session_state.seed}

# ---------------------------------------------------------------------------
# 사이드바: 모델 · 되돌리기 · 프로젝트 저장/불러오기
# ---------------------------------------------------------------------------
def sidebar(client):
    model_ids = []
    with st.sidebar:
        st.header("🤖 LLM (BAZE)")
        try:
            model_ids = cached_model_ids()
            default_idx = model_ids.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_ids else 0
            model = st.selectbox("모델", model_ids, index=default_idx)
        except Exception as e:
            st.warning(f"모델 목록 조회 실패: {e}")
            model = st.text_input("모델 ID 직접 입력", DEFAULT_MODEL)
        if st.button("대화 기록 초기화"):
            st.session_state.chat_history = []
            st.session_state.pending_question = None

        st.divider()
        st.header("↩️ 편집 기록")
        pos, n = st.session_state.history_pos, len(st.session_state.history)
        c1, c2 = st.columns(2)
        if c1.button("↶ 되돌리기", disabled=pos <= 0, use_container_width=True):
            restore_history(pos - 1)
        if c2.button("↷ 다시 실행", disabled=pos >= n - 1, use_container_width=True):
            restore_history(pos + 1)
        st.caption(f"{st.session_state.history_pos + 1} / {len(st.session_state.history)} 단계 "
                   f"(지형 추가·삭제·이동·AI 결과마다 저장)")

        st.divider()
        st.header("💾 프로젝트")
        st.download_button("프로젝트 저장 (.json)", S.project_to_bytes(st.session_state.regions, current_settings()),
                           f"map_project_{datetime.now():%Y%m%d_%H%M}.json", "application/json",
                           use_container_width=True, help="지형 목록과 설정·시드를 저장합니다. 불러오면 같은 맵이 다시 만들어집니다.")
        up = st.file_uploader("프로젝트 불러오기", type="json", key="project_upload")
        if up is not None and st.button("불러오기 적용", use_container_width=True):
            try:
                regions, s = S.project_from_bytes(up.getvalue())
            except ValueError as e:
                st.error(str(e))
            else:
                set_regions(regions)
                st.session_state.set_layers = s["n_layers"]
                st.session_state.set_distortion = s["distortion"]
                st.session_state.set_relief = s["relief"]
                st.session_state.set_continent_fix = s["continent_fix"]
                st.session_state.set_latitude = s["use_latitude"]
                st.session_state.seed = s["seed"]
                st.session_state.chat_history = []
                st.success(f"지형 {len(regions)}개를 불러왔습니다.")
    return model, model_ids

# ---------------------------------------------------------------------------
# 에디터 탭
# ---------------------------------------------------------------------------
def render_llm_metrics(entry):
    if not entry:
        return
    tok = (f"입력 {entry.get('prompt_tokens')} / 출력 {entry.get('completion_tokens')} 토큰"
           if entry.get("total_tokens") is not None else "토큰 정보 없음")
    st.caption(f"마지막 호출 · {entry.get('model')} · {tok} · {entry.get('latency_s')}초 · 형식 {entry.get('format')}")

def run_ai(client, model, text, mode):
    """AI 호출 → 결과를 지형 목록에 반영. 화면 메시지는 ai_notice에 남겨 다시 그려도 보이게 함."""
    ss = st.session_state
    if mode == "modify" and not ss.regions:
        ss.ai_notice = ("warning", "수정할 지형이 없습니다. '새로 기획'으로 먼저 맵을 만드세요.")
        return
    data = None
    with st.spinner("AI가 기획 중입니다..."):
        try:
            data, ss.last_call = ask_llm(client, model, text, mode)
        except APIError as e:
            ss.ai_notice = ("error", f"LLM 서버 오류 (자동 재시도 후에도 실패): {e}  → 잠시 후 다시 시도하세요.")
        except (ValueError, json.JSONDecodeError) as e:
            ss.ai_notice = ("error", f"LLM 응답 형식 오류: {e}  → 다시 시도하거나 다른 모델을 골라 보세요.")
    if not data:
        return
    if data["status"] != "success":
        # need_info: 대화 기록을 유지하므로 빠른 답변이나 직접 입력으로 이어서 진행됨
        ss.pending_question, ss.pending_mode, ss.ai_notice = data.get("message") or "추가 정보가 필요합니다.", mode, None
        return
    old = ss.regions
    before = {r["id"]: T.core_region(r) for r in old}
    regions = T.sanitize_regions(data["regions"], existing=old if mode == "modify" else None)
    set_regions(regions)
    ss.chat_history, ss.pending_question = [], None   # 완료 → 다음 요청은 새 대화
    if mode == "modify":
        after = {r["id"]: T.core_region(r) for r in regions}
        kept = set(after) & set(before)
        changed = sum(after[k] != before[k] for k in kept)
        ss.ai_notice = ("success", f"수정 완료! 추가 {len(set(after) - set(before))} · 삭제 {len(set(before) - set(after))}"
                                   f" · 변경 {changed} · 유지 {len(kept) - changed}")
    else:
        groups = sorted({r["continent"] for r in regions if r.get("continent")})
        islands = sum(1 for r in regions if r.get("continent") == 0)
        layout = (f" · 대륙 {len(groups)}개" if groups else "") + (f" · 독립 섬 {islands}개" if islands else "")
        ss.ai_notice = ("success", f"AI 기획 완료! ({len(regions)}개 지형{layout}) 아래 에디터에서 자유롭게 수정하세요.")

def ai_panel(client, model):
    ss = st.session_state
    mode_label = st.radio("AI 모드", ["🆕 새로 기획", "✏️ 현재 맵 수정"], horizontal=True,
                          help="수정 모드는 현재 지형 목록을 AI에게 보여주고, 요청한 부분만 바꾼 목록을 돌려받습니다.")
    mode = "modify" if mode_label.startswith("✏️") else "new"
    placeholder = ("예: 사막을 더 크게 하고 동쪽으로 옮겨줘 / 북쪽에 산맥 추가" if mode == "modify"
                   else "예: 중앙에 사막, 북서쪽에서 남동쪽으로 뻗은 산맥")
    user_input = st.text_input("AI에게 요청하세요:", placeholder=placeholder)
    if st.button("AI 실행") and user_input:
        # 역질문에 직접 답하는 경우에는 질문을 받았던 모드로 이어감
        run_ai(client, model, user_input, ss.pending_mode if ss.pending_question else mode)

    if ss.pending_question:
        st.info(f"🤖 AI 질문: {ss.pending_question}")
        cols = st.columns(len(L.QUICK_REPLIES) + 1)
        for i, (label, answer) in enumerate(L.QUICK_REPLIES.items()):
            if cols[i].button(label, key=f"quick_reply_{i}", use_container_width=True):
                run_ai(client, model, answer, ss.pending_mode)
                st.rerun()
        cols[-1].caption("또는 입력란에 직접 답하고 'AI 실행' (예: 숲과 사막은 한 대륙, 설산은 따로 섬)")

    if ss.ai_notice:   # AI 결과 메시지는 한 번만 보여주고 지움 (이후 다른 작업 화면에 남지 않게)
        kind, msg = ss.ai_notice
        getattr(st, kind)(msg)
        ss.ai_notice = None
    render_llm_metrics(ss.last_call)

SHAPE_CHOICES = {"원형": "circle", "타원": "ellipse", "고리 (환초)": "ring", "선형 (곧은 산맥)": "line",
                 "곡선 경로 (휜 산맥)": "path", "다각형 (특별한 모양)": "polygon"}
PRESET_CHOICES = {f"다각형 · {k}": ("polygon", v) for k, v in T.POLYGON_PRESETS.items()}
PRESET_CHOICES.update({f"곡선 경로 · {k}": ("path", v) for k, v in T.PATH_PRESETS.items()})
RADIUS_LABELS = {"circle": "반경", "ellipse": "긴 반지름", "ring": "띠 폭 (절반)", "line": "폭 (절반)",
                 "path": "띠 폭 (절반)", "polygon": "경계 부드러움"}
SIZE_LABELS = {"ring": "고리 반지름", "path": "크기 (반지름)", "polygon": "크기 (반지름)"}
CONTINENT_OPTIONS = [None, 0] + list(range(1, 6))

def continent_label(k):
    return "지정 안 함" if k is None else ("독립 섬" if k == 0 else f"대륙 {k}")

def continent_panel():
    """대륙 묶음 요약 + 일괄 변경"""
    ss = st.session_state
    st.subheader("대륙 묶음")
    report = T.continent_report(ss.regions)
    if report:
        for k, info in report.items():
            names = ", ".join(f"#{i + 1} {ss.regions[i]['biome']}" for i in info["members"])
            state = ("이어져 있음" if info["connected"]
                     else ("끊어짐 → 육지로 이어 보정" if ss.set_continent_fix else "끊어짐 (보정 꺼짐)"))
            st.markdown(f"**대륙 {k}** · {names} — {state}")
    islands = [f"#{i + 1}" for i, r in enumerate(ss.regions) if r.get("continent") == 0]
    unset = [f"#{i + 1}" for i, r in enumerate(ss.regions) if r.get("continent") is None]
    if islands:
        st.caption("독립 섬: " + ", ".join(islands))
    if unset:
        st.caption("지정 안 함 (보정하지 않음): " + ", ".join(unset))
    c1, c2, c3 = st.columns(3)
    bulk = None
    if c1.button("모두 대륙 1로", use_container_width=True, disabled=not ss.regions):
        bulk = 1
    if c2.button("모두 독립 섬", use_container_width=True, disabled=not ss.regions):
        bulk = 0
    if c3.button("묶음 해제", use_container_width=True, disabled=not ss.regions):
        bulk = "none"
    if bulk is not None:
        regions = [dict(r, continent=None if bulk == "none" else bulk) for r in ss.regions]
        set_regions(regions)   # 슬라이더·선택 상자 상태를 비워 새 값이 보이게
        st.rerun()

def region_editor():
    st.subheader("새 지형 추가")
    with st.form("add_biome_form"):
        new_biome = st.selectbox("바이옴 종류", T.EDITOR_BIOMES)
        shape = SHAPE_CHOICES[st.selectbox("모양", list(SHAPE_CHOICES))]
        preset = st.selectbox("모양 프리셋 (곡선 경로 · 다각형일 때)", list(PRESET_CHOICES))
        c1, c2 = st.columns(2)
        new_x = c1.number_input("중심 X 좌표", 0, 100, 50)
        new_y = c2.number_input("중심 Y 좌표", 0, 100, 50)
        new_r = st.slider("반경 / 폭 / 경계 부드러움", 2, 50, 15,
                          help="원형·타원은 반지름, 고리·선형·경로는 띠 폭의 절반, 다각형은 경계가 부드러워지는 폭")
        c3, c4 = st.columns(2)
        new_size = c3.slider("크기 (고리·경로·다각형)", 5, 50, 20)
        new_aspect = c4.slider("타원 비율 (짧은/긴)", 0.15, 1.0, 0.5, 0.05)
        c5, c6 = st.columns(2)
        new_len = c5.slider("길이 (선형)", 5, 120, 40)
        new_ang = c6.slider("각도 (0=동서 · 90=남북)", 0, 359, 0)
        new_pr = st.slider("우선도 (겹친 곳에서 높은 쪽이 차지, 같으면 섞임)", T.PRIORITY_MIN, T.PRIORITY_MAX,
                           T.PRIORITY_DEFAULT)
        new_ct = st.selectbox("대륙 묶음", CONTINENT_OPTIONS, format_func=continent_label,
                              index=CONTINENT_OPTIONS.index(1))
        auto_pos = st.checkbox("위치 자동 배치 (기존 지형과 겹치지 않게)", value=False)
        if st.form_submit_button("지형 추가"):
            p_shape, p_points = PRESET_CHOICES[preset]
            if shape in T.POINT_SHAPES and p_shape != shape:   # 모양과 프리셋 종류가 다르면 그 모양의 첫 프리셋
                p_points = next(iter((T.POLYGON_PRESETS if shape == "polygon" else T.PATH_PRESETS).values()))
            raw = {"id": T.new_id(), "biome": new_biome, "shape": shape, "center_x": new_x, "center_y": new_y,
                   "radius": new_r, "size": new_size, "aspect": new_aspect, "length": new_len,
                   "angle": new_ang % 180 if shape in ("line", "ellipse") else new_ang,
                   "points": p_points, "priority": new_pr, "continent": new_ct}
            r = T.normalize_regions([raw], keep_ids=True)[0]    # 모양별 값 범위로 정리
            if auto_pos:
                r["center_x"] = r["center_y"] = None
                T.auto_place(st.session_state.regions + [r])     # 위치가 None인 것만 채움
            st.session_state.regions.append(r)
            st.success(f"{new_biome} {T.SHAPE_LABELS[r['shape']]} 지형이 ({r['center_x']}, {r['center_y']})에 추가되었습니다.")

    continent_panel()
    st.subheader("배치된 지형 관리")
    st.caption("번호는 맵 위 번호 표시와 같습니다. 겹친 곳은 우선도가 높은 지형이 차지하고, 같으면 섞입니다.")
    for i, region in enumerate(st.session_state.regions, start=1):
        uid = region.setdefault("id", T.new_id())
        shape = region.get("shape", "circle")
        title = (f"#{i} {region['biome']} · {T.SHAPE_LABELS.get(shape, shape)} · {continent_label(region.get('continent'))}"
                 f" · 우선도 {region.get('priority', T.PRIORITY_DEFAULT)} (X:{region['center_x']}, Y:{region['center_y']})")
        k = lambda short: region_widget_key(short, uid)
        selected = uid == st.session_state.selected_region
        with st.expander(("👉 " if selected else "") + title, expanded=selected):
            region['center_x'] = st.slider("X 좌표", 0, 100, int(region['center_x']), key=k("x"))
            region['center_y'] = st.slider("Y 좌표", 0, 100, int(region['center_y']), key=k("y"))
            lo, hi, _ = T.RADIUS_RANGE[shape]
            region['radius'] = st.slider(RADIUS_LABELS[shape], lo, hi, int(np.clip(region['radius'], lo, hi)), key=k("r"))
            if shape in SIZE_LABELS:
                region['size'] = st.slider(SIZE_LABELS[shape], *T.SIZE_RANGE,
                                           int(np.clip(region.get('size', 20), *T.SIZE_RANGE)), key=k("sz"))
            if shape == "ellipse":
                region['aspect'] = st.slider("타원 비율 (짧은/긴)", 0.15, 1.0,
                                             float(region.get('aspect', 0.5)), 0.05, key=k("asp"))
            if shape == "line":
                region['length'] = st.slider("길이", 5, 120, int(region.get('length', 40)), key=k("l"))
            if shape in ("line", "ellipse"):
                region['angle'] = st.slider("방향 각도 (0=동서, 90=남북)", 0, 179, int(region.get('angle', 0)) % 180, key=k("a"))
            elif shape in T.POINT_SHAPES:
                region['angle'] = st.slider("회전 각도", 0, 359, int(region.get('angle', 0)), key=k("a"))
            region['priority'] = st.slider("우선도", T.PRIORITY_MIN, T.PRIORITY_MAX,
                                           int(region.get('priority', T.PRIORITY_DEFAULT)), key=k("pr"))
            cur = region.get('continent') if region.get('continent') in CONTINENT_OPTIONS else None
            region['continent'] = st.selectbox("대륙 묶음", CONTINENT_OPTIONS, format_func=continent_label,
                                               index=CONTINENT_OPTIONS.index(cur), key=k("ct"))
            if st.button("삭제", key=f"del_{uid}"):
                st.session_state.regions.pop(i - 1)
                st.rerun()

def canvas_editor(terrain_args):
    """지도를 직접 눌러·끌어 편집 (모드 선택 없음)"""
    ss = st.session_state
    if ss.selected_region not in {r.get("id") for r in ss.regions}:
        ss.selected_region = None
    with st.expander("➕ 빈 곳을 더블클릭하면 추가될 지형", expanded=False):
        c = st.columns(3)
        c[0].selectbox("바이옴", T.EDITOR_BIOMES, key="quick_biome")
        c[1].slider("반경", 5, 50, key="quick_radius")
        c[2].selectbox("대륙 묶음", CONTINENT_OPTIONS, format_func=continent_label, key="quick_ct")
        st.caption("원형으로 추가됩니다. 다른 모양은 왼쪽 '새 지형 추가'에서 넣을 수 있습니다.")

    bg = cached_click_png(*terrain_args, ss.view_shade)
    value = terrain_canvas(**CM.canvas_args(bg, ss.regions, ss.selected_region), key="terrain_canvas", default=None)
    ev = CM.parse_event(value, ss.canvas_seq)
    if ev:
        ss.canvas_seq = ev["seq"]          # 같은 이벤트를 다시 처리하지 않게
        quick = {"biome": ss.quick_biome, "radius": ss.quick_radius, "continent": ss.quick_ct}
        regions, selected, msg, changed = CM.apply_event(ss.regions, ev, quick)
        if changed:
            set_regions(regions)           # 슬라이더도 새 값으로 (되돌리기 기록은 실행 끝에 자동 저장)
        ss.selected_region, ss.click_notice = selected, msg
        st.rerun()
    if ss.selected_region and st.button("🗑️ 선택한 지형 삭제"):
        idx = next(i for i, r in enumerate(ss.regions) if r.get("id") == ss.selected_region)
        set_regions([r for r in ss.regions if r.get("id") != ss.selected_region])
        ss.click_notice, ss.selected_region = f"#{idx + 1} 지형을 삭제했습니다.", None
        st.rerun()
    if ss.click_notice:
        st.info(ss.click_notice)
        ss.click_notice = None

def editor_tab(client, model):
    ai_panel(client, model)
    col1, col2 = st.columns([1, 2])

    with col1:
        st.header("🛠️ Map Editor")
        st.subheader("환경 설정")
        st.slider("투표(렌더링) 레이어 수", 1, 15, key="set_layers",
                  help="수치가 높을수록 경계선이 부드러워지지만 렌더링이 오래 걸립니다.")
        st.slider("평지 기복 (고도 노이즈)", 0.0, 0.2, step=0.01, key="set_relief",
                  help="육지에 잔잔한 언덕을 더합니다. 0이면 완전히 평평합니다. 바이옴은 바뀌지 않고 높이만 달라집니다.")
        st.slider("지형 왜곡 강도", 0.0, 2.0, step=0.1, key="set_distortion",
                  help="0이면 원형, 높을수록 해안선과 지형 경계가 불규칙해집니다.")
        st.checkbox("대륙 자동 보정 (같은 묶음인데 끊어진 지형을 육지로 잇기)", key="set_continent_fix")
        st.checkbox("위도 기후 적용 (극지방 자동 눈)", key="set_latitude",
                    help="끄면 지정한 지형의 온도만 반영됩니다.")
        if st.button("🎲 같은 설정으로 새 모양 생성", use_container_width=True):
            st.session_state.seed += 1
        region_editor()

    with col2:
        st.header("🗺️ Map Preview")
        ss = st.session_state
        key = T.regions_to_key(ss.regions)
        terrain_args = (key, ss.set_layers, ss.set_latitude, ss.seed, ss.set_distortion, ss.set_relief,
                        ss.set_continent_fix)
        tab2d, tab3d = st.tabs(["🗺️ 2D 지도", "🧊 3D 뷰 (Godot)"])

        with tab2d:
            view = st.radio("지도 보기", ["🖱️ 드래그 편집", "🖼️ 이미지 (범례·격자)"], horizontal=True, key="map_view")
            # 매번 호출하지만, 입력이 이전과 같으면 저장된 결과를 바로 사용 (재계산 없음)
            with st.spinner("맵을 생성하고 있습니다..."):
                png = cached_png(*terrain_args, ss.view_shade, ss.view_grid, ss.view_legend, ss.view_labels)
            if view.startswith("🖱️"):
                canvas_editor(terrain_args)
            else:
                v = st.columns(4)
                v[0].checkbox("고도 음영", key="view_shade")
                v[1].checkbox("격자·방위", key="view_grid")
                v[2].checkbox("범례", key="view_legend")
                v[3].checkbox("지형 번호", key="view_labels")
                st.image(png, use_container_width=True)
            if not ss.regions:
                st.caption("지형이 없어서 전부 바다입니다. 육지(Plains 등)를 추가하거나 AI에게 요청하세요.")

        with tab3d:
            _, server_error = start_viewer_server()
            if server_error:
                st.warning(server_error + "  → 8765 포트를 쓰는 프로그램을 종료하고 앱을 다시 실행하세요.")
            else:
                version = sync_viewer_data(terrain_args)
                # 맵이 바뀌어도 iframe은 다시 불러오지 않음 (Godot이 스스로 새 데이터를 감지)
                components.iframe(f"http://localhost:{V.PORT}/index.html", height=620)
                st.caption(f"지형 버전 {version} · 맵을 고치면 1초 안에 3D에 반영됩니다. "
                           "왼쪽 드래그 회전 · 오른쪽 드래그 이동 · 휠 확대. "
                           "Godot 웹 빌드가 없으면 godot_viewer/README.md를 참고하세요.")

        st.divider()
        d1, d2 = st.columns(2)
        d1.download_button("🖼️ 맵 이미지 (PNG)", png, f"map_{datetime.now():%Y%m%d_%H%M}.png", "image/png",
                           use_container_width=True)
        # 언리얼 JSON은 수 MB라 매 화면마다 만들지 않고, 요청한 맵에 대해서만 준비
        if ss.export_key == terrain_args:
            d2.download_button("📥 언리얼용 JSON 다운로드", cached_unreal_export(*terrain_args),
                               "unreal_map_data.json", "application/json", use_container_width=True)
        elif d2.button("📦 언리얼용 JSON 만들기", use_container_width=True):
            ss.export_key = terrain_args
            st.rerun()

# ---------------------------------------------------------------------------
# 평가 탭
# ---------------------------------------------------------------------------
def evaluation_tab(client, model, model_ids):
    st.header("📊 정량 평가")

    st.subheader("LLM 호출 기록")
    log = st.session_state.llm_log
    if log:
        log_df = pd.DataFrame(log)
        ok = log_df[log_df["error"].isna()] if "error" in log_df else log_df
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("호출 수", len(log_df))
        c2.metric("평균 총 토큰", f"{ok['total_tokens'].mean():.0f}"
                  if "total_tokens" in ok and ok["total_tokens"].notna().any() else "-")
        c3.metric("평균 응답 시간", f"{ok['latency_s'].mean():.2f}초" if "latency_s" in ok and len(ok) else "-")
        c4.metric("오류율", f"{log_df['error'].notna().mean():.0%}" if "error" in log_df else "-")
        st.dataframe(log_df, use_container_width=True, hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("호출 기록 CSV 다운로드", log_df.to_csv(index=False).encode("utf-8-sig"),
                           "llm_log.csv", "text/csv")
        if d2.button("이번 세션 기록 비우기"):
            st.session_state.llm_log = []
            st.rerun()
        st.caption(f"모든 호출은 앱 실행 폴더의 `{LOG_PATH}`에도 누적 저장됩니다.")
    else:
        st.info("아직 호출 기록이 없습니다. 에디터에서 AI를 실행하거나 아래 벤치마크를 돌리세요.")

    st.divider()
    st.subheader("모델 비교 벤치마크")
    uploaded = st.file_uploader("벤치마크 JSON (선택, 없으면 기본 11개 케이스)", type="json", key="bench_upload",
                                help="형식: [{\"name\", \"mode\": \"new\"|\"modify\", \"prompt\", \"initial\"?, \"expect\": [...]}]")
    cases = E.BENCHMARK_CASES
    if st.checkbox(f"확장 케이스 포함 (+{len(E.SHAPE_PRIORITY_CASES)}개: 환초, 초승달, 타원, 우선도, 대륙 연결, 섬 분리)",
                   value=False,
                   help="기본 11개는 이전 결과와 비교할 수 있도록 그대로 두고, 새 기능 케이스는 따로 켭니다."):
        cases = cases + E.SHAPE_PRIORITY_CASES
    if uploaded:
        try:
            cases = json.load(uploaded)
        except json.JSONDecodeError as e:
            st.error(f"JSON을 읽을 수 없습니다: {e}")
    with st.expander(f"케이스 {len(cases)}개 보기"):
        st.dataframe(pd.DataFrame([{"이름": c["name"], "모드": c.get("mode", "new"), "프롬프트": c["prompt"],
                                    "기대 조건": json.dumps(c["expect"], ensure_ascii=False)} for c in cases]),
                     use_container_width=True, hide_index=True)

    models = st.multiselect("비교할 모델", model_ids or [model], default=[model])
    repeats = st.slider("케이스당 반복 횟수", 1, 5, 1, help="반복마다 자동 배치·렌더링 시드가 달라집니다.")
    n_calls = len(models) * len(cases) * repeats
    st.caption(f"총 {n_calls}회 LLM 호출 (호출마다 토큰이 소모됩니다)")

    if st.button("▶ 벤치마크 실행", type="primary", disabled=not models):
        rows, bar, k = [], st.progress(0.0, text="시작"), 0
        for m in models:
            for c in cases:
                for rep in range(repeats):
                    k += 1
                    bar.progress(k / n_calls, text=f"{m} · {c['name']} ({rep + 1}/{repeats})")
                    rows.append(E.run_benchmark_case(client, m, c, seed=rep, log=log_llm_call))
        bar.empty()
        st.session_state.bench_results = rows

    rows = st.session_state.bench_results
    if rows:
        df = pd.DataFrame(rows)
        st.markdown("**모델별 요약**")
        st.dataframe(E.summarize_benchmark(df), use_container_width=True, hide_index=True)
        st.markdown("**케이스별 준수율** (모델 × 케이스 평균)")
        st.dataframe(df.pivot_table(index="case", columns="model", values="score", aggfunc="mean").round(2),
                     use_container_width=True)
        st.markdown("**전체 결과**")
        show = [c for c in ["model", "case", "seed", "status", "score", "passed", "total", "details",
                            "total_tokens", "latency_s", "format", "error"] if c in df]
        st.dataframe(df[show], use_container_width=True, hide_index=True)
        stamp = f"{datetime.now():%Y%m%d_%H%M}"
        e1, e2 = st.columns(2)
        e1.download_button("결과 CSV 다운로드", df.to_csv(index=False).encode("utf-8-sig"),
                           f"benchmark_{stamp}.csv", "text/csv")
        e2.download_button("결과 JSON 다운로드", df.to_json(orient="records", force_ascii=False).encode("utf-8"),
                           f"benchmark_{stamp}.json", "application/json")

# ---------------------------------------------------------------------------
def main():
    st.title("🌍 Interactive AI Map Editor")
    init_state()
    sync_regions_from_widgets()
    if not BAZE_API_KEY:
        st.error("BAZE_API_KEY 환경 변수가 없습니다. 터미널에서 BAZE_API_KEY를 설정한 뒤 다시 실행하세요.")
        st.stop()
    client = get_client()
    model, model_ids = sidebar(client)

    tab_edit, tab_eval = st.tabs(["🗺️ 에디터", "📊 평가"])
    with tab_edit:
        editor_tab(client, model)
    with tab_eval:
        evaluation_tab(client, model, model_ids)
    record_history()

if __name__ == "__main__":
    main()
