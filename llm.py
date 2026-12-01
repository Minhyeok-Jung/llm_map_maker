"""BAZE API Gateway(OpenAI 호환) LLM 연동: 프롬프트, 출력 스키마, 호출, 응답 검증 (Streamlit에 의존하지 않음)"""
import json
import time

import numpy as np
from openai import OpenAI, BadRequestError

from terrain import MAP_SIZE, EDITOR_BIOMES, SHAPES, POINT_SHAPES, line_endpoints

DEFAULT_BASE_URL = "https://factchat-cloud.mindlogic.ai/v1/gateway"
LLM_TEMPERATURE = 0.2   # 구조화된 출력에는 낮은 temperature가 안정적

SYSTEM_INSTRUCTION = f"""
너는 2D 맵을 기획하는 전문 AI 맵 디자이너야.
맵 좌표계는 0부터 {MAP_SIZE}까지의 X, Y 축이야. (Y 50=적도, 0/100=극지방)
방향: Y=100이 북쪽(위), Y=0이 남쪽(아래), X=0이 서쪽, X=100이 동쪽이야.
[중요] 맵은 처음에 전부 바다야. 육지는 네가 regions로 지정한 곳에만 생겨.
대륙/섬을 만들려면 Plains 등 육지 바이옴을 충분히 큰 반경으로 배치하고, 그 위에 산·숲·사막을 겹쳐 놓아.
Ocean은 육지 안쪽에 만이나 호수를 파낼 때만 써.
[허용 바이옴] Mountain, Mountain_Snow, Plains, Plains_Snow, Forest, Desert, Ocean
(설산은 Mountain_Snow, 눈 덮인 평원은 Plains_Snow로 표기해.)
[모양] 사용자가 모양을 말하지 않으면 shape="circle"(중심 center_x, center_y와 반경 radius).
사용자가 모양을 말하면 그 모양이 지도에 드러나도록 아래 shape 중 가장 알맞은 것을 골라.
- "line": 곧게 뻗은 산맥·반도·해협. 시작점(x1, y1)과 끝점(x2, y2), radius = 띠 폭의 절반(6~10). center는 null.
- "ellipse": 타원·길쭉한 섬. radius = 긴 쪽 반지름, aspect = 짧은 쪽/긴 쪽 비율(0.15~1), angle = 긴 축 방향(0=동서, 90=남북).
- "ring": 고리 모양 섬·환초·분화구. size = 고리 반지름, radius = 띠 폭의 절반(3~8). 가운데는 물이 됨.
- "path": S자·ㄱ자·활 모양처럼 휘거나 꺾인 산맥·강줄기 모양 땅. points = 꺾은선 점 2~16개,
  size = 전체 크기(반지름), radius = 띠 폭의 절반(5~10), angle = 회전 각도.
- "polygon": 초승달·하트·별·L자·삼각형·나라 윤곽 등 그 밖의 특별한 모양. points = 꼭짓점 8~32개를 둘레 순서대로,
  size = 전체 크기(반지름), radius = 경계 부드러움(5~10), angle = 회전 각도.
- path·polygon의 points는 중심 기준 -1~1 범위의 [x, y] 좌표야 (x = 동쪽, y = 북쪽). 지도 좌표가 아님.
- 쓰지 않는 필드는 null로 둬 (circle이면 size·aspect·angle·points·x1~y2 모두 null).
[우선도] 지형이 겹치면 priority(0~10)가 높은 지형이 겹친 자리를 차지하고, 같으면 서로 섞여.
사용자가 "A가 B를 덮게", "B 안에 A가 확실히 보이게", "A 위에 B" 같은 우선 관계를 말하면 앞서는 쪽 priority를 높게(예: 8),
나머지는 null로 둬 (null = 기본값 5). 말하지 않으면 모두 null.
[위치] 사용자가 위치(방향, 좌표, "중앙" 등)를 말한 지형만 좌표에 숫자를 넣어.
위치를 말하지 않은 지형은 좌표를 반드시 null로 둬. 프로그램이 맵 전체에 고르게 배치해.
(위치 언급이 없는데 맵 중앙 50,50 근처에 임의로 몰아 넣지 마.)
[반경] 크기를 숫자로 말하지 않으면 "작은"=8~12, 보통=15~20, "거대한"=30~45 로 정해.
[대륙 구성] 각 지형의 continent는 대륙 묶음 번호야. 같은 대륙 위에 있어야 하는 지형끼리 같은 번호(1, 2, …),
따로 떨어진 섬은 0, 바다(Ocean)는 그 바다가 파고드는 대륙의 번호.
같은 번호의 지형이 서로 떨어져 있으면 프로그램이 그 사이를 육지로 이어 하나의 대륙으로 만들어 줘.
- 새로 기획할 때 육지 지형(Ocean이 아닌 지형)이 2개 이상인데, 사용자가 그 지형들이 한 대륙 위에 있는지
  여러 대륙·섬으로 나뉘는지 전혀 말하지 않았다면: regions는 빈 배열로, status는 "need_info"로 두고
  message에 "이 지형들을 하나의 대륙 위에 둘까요, 아니면 일부를 따로 떨어진 섬으로 둘까요?"처럼 짧게 물어.
- "대륙", "한 섬", "섬들", "군도", "A는 따로 떨어진 섬" 등 구성을 말했거나 질문에 답했다면 그에 맞게 continent를 정하고 진행해.
  "대륙"이라고만 하면 모든 육지 지형이 같은 번호. 육지 지형이 1개뿐이면 묻지 말고 1.
- 수정 모드에서는 묻지 말고 기존 continent를 그대로 두고, 새 지형은 그것이 놓일 대륙의 번호를 따라.
[수정 모드] 메시지에 [현재 맵 상태]가 있으면 기존 맵을 고치는 요청이야.
- 요청과 관계없는 지형은 id, 좌표, 크기를 그대로 둔 채 전체 목록을 다시 반환해.
- 삭제 요청된 지형만 목록에서 빼고, 새로 추가하는 지형은 id를 null로 둬.
- "더 크게/작게"는 반경을 1.3~1.5배/0.6~0.7배로, "~쪽으로 옮겨"는 그 방향으로 15~25만큼 이동해.
[규칙] JSON 외의 텍스트는 절대 출력하지 말고, 반드시 아래 JSON 형식을 따라야 해.
{{
  "regions": [
    {{"id": "기존id또는null", "biome": "지형이름", "shape": "circle|ellipse|ring|line|path|polygon",
      "center_x": X또는null, "center_y": Y또는null, "radius": 반경,
      "x1": null, "y1": null, "x2": null, "y2": null,
      "size": null, "aspect": null, "angle": null, "points": null, "priority": null, "continent": 1}}
  ],
  "message": "질문 (없으면 빈칸)",
  "status": "success" 또는 "need_info"
}}
"""

# 출력 스키마 (strict 모드: 모든 필드 필수, 추가 필드 금지, 좌표·id는 null 허용)
_INT_OR_NULL = {"type": ["integer", "null"]}
REGION_SCHEMA = {
    "name": "map_plan",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["regions", "message", "status"],
        "properties": {
            "regions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "biome", "shape", "center_x", "center_y", "radius",
                                 "x1", "y1", "x2", "y2", "size", "aspect", "angle", "points", "priority", "continent"],
                    "properties": {
                        "id": {"type": ["string", "null"]},
                        "biome": {"type": "string", "enum": EDITOR_BIOMES},
                        "shape": {"type": "string", "enum": list(SHAPES)},
                        "center_x": _INT_OR_NULL, "center_y": _INT_OR_NULL,
                        "radius": _INT_OR_NULL,
                        "x1": _INT_OR_NULL, "y1": _INT_OR_NULL,
                        "x2": _INT_OR_NULL, "y2": _INT_OR_NULL,
                        "size": _INT_OR_NULL, "aspect": {"type": ["number", "null"]},
                        "angle": _INT_OR_NULL, "priority": _INT_OR_NULL, "continent": _INT_OR_NULL,
                        "points": {"type": ["array", "null"],
                                   "items": {"type": "array", "items": {"type": "number"}}},
                    },
                },
            },
            "message": {"type": "string"},
            "status": {"type": "string", "enum": ["success", "need_info"]},
        },
    },
}
# 모델이 지원하는 가장 엄격한 형식부터 시도. 한 번 거절된 형식은 그 모델에 다시 쓰지 않음.
RESPONSE_FORMATS = [
    ("json_schema", {"type": "json_schema", "json_schema": REGION_SCHEMA}),
    ("json_object", {"type": "json_object"}),
    ("none", None),
]
_unsupported_formats = {}   # model -> 거절된 형식 이름 집합

def make_client(api_key, base_url=DEFAULT_BASE_URL):
    # 재시도: OpenAI SDK가 연결 오류·408·409·429·5xx에 대해 지수 백오프로 자동 재시도함.
    # max_retries=3 → 최초 1회 + 재시도 3회. timeout은 1회 요청당 대기 시간(초).
    return OpenAI(api_key=api_key, base_url=base_url, max_retries=3, timeout=60)

def list_model_ids(client):
    ids = sorted(m.id for m in client.models.list())
    if not ids:
        raise ValueError("빈 모델 목록")
    return ids

def parse_json(text):
    """```json ... ``` 코드블록이나 앞뒤 설명이 붙어 와도 JSON 본문만 추출"""
    if not text:
        raise ValueError("LLM 응답이 비어 있습니다.")
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"JSON을 찾을 수 없습니다: {text[:200]}")
    return json.loads(text[start:end + 1])

def validate_plan(data):
    """스키마를 강제하지 못한 모델의 응답도 구조를 검사해, 틀리면 명확한 오류로 알림"""
    if not isinstance(data, dict):
        raise ValueError("응답 최상위가 JSON 객체가 아닙니다.")
    regions = data.get("regions", [])
    if not isinstance(regions, list):
        raise ValueError("'regions'가 리스트가 아닙니다.")
    data["regions"] = [r for r in regions if isinstance(r, dict)]  # 객체가 아닌 항목은 버림
    if data.get("status") not in ("success", "need_info"):
        # 상태가 빠졌거나 이상하면: 지형이 있으면 success, 없으면 need_info로 간주
        data["status"] = "success" if data["regions"] else "need_info"
    if not isinstance(data.get("message"), str):
        data["message"] = ""
    return data

def llm_complete(client, model, messages):
    """LLM 1회 호출 → (응답 텍스트, 측정값).
    측정값: 사용한 출력 형식, 입력/출력 토큰 수(API usage), 성공한 호출의 응답 시간(초)."""
    skipped = _unsupported_formats.setdefault(model, set())
    resp = used = latency = None
    for name, fmt in RESPONSE_FORMATS:
        if name in skipped:
            continue
        try:
            extra = {"response_format": fmt} if fmt else {}
            t0 = time.perf_counter()
            resp = client.chat.completions.create(model=model, messages=messages,
                                                  temperature=LLM_TEMPERATURE, **extra)
            latency, used = time.perf_counter() - t0, name
            break
        except BadRequestError:
            # 400 = 이 모델이 해당 출력 형식을 지원하지 않음 → 더 느슨한 형식으로.
            # (429·5xx·네트워크 오류는 SDK가 이미 재시도했으므로 여기서 잡지 않고 그대로 올려 보냄)
            if fmt is None:
                raise
            skipped.add(name)
    usage = getattr(resp, "usage", None)
    meta = {"model": model, "format": used,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
            "latency_s": round(latency, 3)}
    return resp.choices[0].message.content, meta

def region_to_llm(r):
    """내부 지형 표현 → LLM에 보여줄 형식 (선형은 시작점/끝점으로, 쓰지 않는 필드는 null)"""
    shape = r.get("shape", "circle")
    out = {"id": r.get("id"), "biome": r["biome"], "shape": shape,
           "center_x": r["center_x"], "center_y": r["center_y"], "radius": r["radius"],
           "x1": None, "y1": None, "x2": None, "y2": None,
           "size": r.get("size") if shape in ("ring",) + POINT_SHAPES else None,
           "aspect": r.get("aspect") if shape == "ellipse" else None,
           "angle": r.get("angle") if shape in ("ellipse",) + POINT_SHAPES else None,
           "points": r.get("points") if shape in POINT_SHAPES else None,
           "priority": r.get("priority", 5), "continent": r.get("continent")}
    if out["shape"] == "line":
        a, b = line_endpoints(r)
        a, b = np.clip(np.round(a), 0, MAP_SIZE), np.clip(np.round(b), 0, MAP_SIZE)
        out.update(center_x=None, center_y=None,
                   x1=int(a[0]), y1=int(a[1]), x2=int(b[0]), y2=int(b[1]))
    return out

def build_user_message(user_input, mode="new", current_regions=None):
    """새로 기획: 요청 그대로. 수정: 현재 지형 목록(JSON) + 수정 요청."""
    if mode == "modify":
        state = json.dumps([region_to_llm(r) for r in current_regions or []], ensure_ascii=False)
        return f"[현재 맵 상태]\n{state}\n\n[수정 요청]\n{user_input}"
    return user_input

# 대륙 구성 역질문에 쓰는 빠른 답변
QUICK_REPLIES = {
    "🌍 모두 한 대륙으로": "모든 지형을 하나의 대륙 위에 둬줘.",
    "🏝️ 각각 떨어진 섬으로": "지형마다 따로 떨어진 섬으로 둬줘.",
}

def build_messages(content, history=()):
    return [{"role": "system", "content": SYSTEM_INSTRUCTION}, *history, {"role": "user", "content": content}]
