extends Node3D
## 맵 에디터 3D 뷰어 (Godot 4.3+)
## 맵 에디터(Streamlit 앱)가 쓰는 data/meta.json을 1초마다 확인하고, 버전이 바뀌면
## data/terrain.json(하이트맵 + 바이옴)을 받아 3D 지형 메시를 다시 만든다.
##  - 웹 내보내기: 이 페이지를 보낸 서버(같은 주소)의 data/ 에서 읽음
##  - 데스크톱(Godot 에디터에서 F5): DESKTOP_BASE(맵 에디터가 띄운 뷰어 서버)에서 읽음
## 바이옴별 표현: 지형 셰이더(terrain.gdshader)가 질감을, 물 셰이더(water.gdshader)가 깊이·거품을,
## 장식(나무·선인장·바위)은 MultiMesh로 그린다. 사구·능선 같은 미세 지형은 맵 에디터가 내보낼 때 계산.
## 조작: 왼쪽 드래그 = 회전, 오른쪽/가운데 드래그 = 이동, 휠 = 확대/축소, R = 시점 초기화, D = 장식 켜기/끄기

const DESKTOP_BASE := "http://127.0.0.1:8765/"
const POLL_SEC := 1.0
const WORLD_SIZE := 100.0      # 맵 좌표 0~100 → 3D 공간 100 단위
const HEIGHT_SCALE := 20.0     # 하이트맵 값 1.0 차이 = 높이 20 단위 (수면 = 0). storage.py의 VIEWER_HEIGHT_SCALE과 같게
const DEPTH_FULL := 6.0        # 이 깊이(단위) 이상이면 '깊은 바다' 색
const DECOR_CAP := 6000        # 장식 종류별 최대 개수 (웹에서 무겁지 않게)

# 바이옴 번호 (terrain.py의 BIOMES 순서)
enum { OCEAN, LAKE, RIVER, FROZEN_BEACH, BEACH, SNOW, MOUNTAIN, DESERT, FOREST, PLAINS }

const TERRAIN_SHADER := preload("res://terrain.gdshader")
const WATER_SHADER := preload("res://water.gdshader")

# terrain.py의 BIOMES 순서와 같아야 함
# Ocean, Lake, River, Frozen_Beach, Beach, Snow, Mountain, Desert, Forest, Plains
var biome_colors: Array[Color] = [
	Color("1E90FF"), Color("4169E1"), Color("00BFFF"), Color("E0FFFF"), Color("FFE4B5"),
	Color("FFFFFF"), Color("8B4513"), Color("EDC9AF"), Color("228B22"), Color("7CFC00"),
]

var _base_url := ""
var _version := ""
var _meta_req: HTTPRequest
var _data_req: HTTPRequest
var _terrain: MeshInstance3D
var _water_mat: ShaderMaterial
var _decor: Node3D
var _decor_info := ""
var _status: Label
var _status_text := ""

# 궤도 카메라
var _pivot: Node3D
var _cam: Camera3D
var _yaw := -30.0
var _pitch := -45.0
var _dist := 150.0


func _ready() -> void:
	_base_url = _detect_base_url()
	_setup_scene()
	_meta_req = HTTPRequest.new()
	add_child(_meta_req)
	_meta_req.request_completed.connect(_on_meta_completed)
	_data_req = HTTPRequest.new()
	add_child(_data_req)
	_data_req.request_completed.connect(_on_data_completed)
	var timer := Timer.new()
	timer.wait_time = POLL_SEC
	timer.autostart = true
	add_child(timer)
	timer.timeout.connect(_poll)
	_set_status("Connecting to map editor: " + _base_url)
	_poll()


func _detect_base_url() -> String:
	if OS.has_feature("web"):
		# 이 페이지 주소에서 파일 이름을 뗀 폴더 주소 (예: http://localhost:8765/)
		var href := str(JavaScriptBridge.eval("window.location.href", true)).split("?")[0]
		return href.substr(0, href.rfind("/") + 1)
	return DESKTOP_BASE


# ---------------------------------------------------------------- 장면 구성
func _setup_scene() -> void:
	var env := Environment.new()
	var sky_mat := ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color("4a7fc1")
	sky_mat.sky_horizon_color = Color("c9dcec")
	sky_mat.ground_horizon_color = Color("c9dcec")
	sky_mat.ground_bottom_color = Color("6d8aa3")
	var sky := Sky.new()
	sky.sky_material = sky_mat
	env.background_mode = Environment.BG_SKY
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.ambient_light_energy = 0.7
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.fog_enabled = true                      # 멀리 있는 곳은 옅게 (지원하지 않는 렌더러에서는 무시됨)
	env.fog_light_color = Color("c9dcec")
	env.fog_density = 0.0025
	var world_env := WorldEnvironment.new()
	world_env.environment = env
	add_child(world_env)

	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-50.0, -45.0, 0.0)   # 북서쪽 위에서 비추는 빛 (2D 음영과 같은 방향)
	sun.light_energy = 1.1
	sun.shadow_enabled = true
	add_child(sun)

	_terrain = MeshInstance3D.new()
	add_child(_terrain)

	_decor = Node3D.new()
	add_child(_decor)

	# 수면: 고도 0(= 하이트맵 sea_level). 잔물결이 보이도록 잘게 나눈 판
	var water := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(WORLD_SIZE, WORLD_SIZE)
	plane.subdivide_width = 80
	plane.subdivide_depth = 80
	water.mesh = plane
	_water_mat = ShaderMaterial.new()
	_water_mat.shader = WATER_SHADER
	_water_mat.set_shader_parameter("world_size", WORLD_SIZE)
	water.material_override = _water_mat
	water.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(water)

	_pivot = Node3D.new()
	add_child(_pivot)
	_cam = Camera3D.new()
	_cam.far = 2000.0
	_pivot.add_child(_cam)
	_update_camera()

	var ui := CanvasLayer.new()
	add_child(ui)
	_status = Label.new()
	_status.position = Vector2(12, 10)
	_status.add_theme_font_size_override("font_size", 14)
	_status.add_theme_color_override("font_color", Color.WHITE)
	_status.add_theme_color_override("font_outline_color", Color.BLACK)
	_status.add_theme_constant_override("outline_size", 4)
	ui.add_child(_status)


func _set_status(text: String) -> void:
	_status_text = text
	_refresh_status()


func _refresh_status() -> void:
	var decor := _decor_info if _decor.visible else "decorations off"
	_status.text = _status_text + ("  |  " + decor if decor != "" else "") \
		+ "\nLeft drag: rotate | Right drag: pan | Wheel: zoom | R: reset | D: decorations"


# ---------------------------------------------------------------- 데이터 받기
func _poll() -> void:
	# 처리 중인 요청이 있으면 이번 차례는 건너뜀
	if _meta_req.get_http_client_status() != HTTPClient.STATUS_DISCONNECTED:
		return
	if _data_req.get_http_client_status() != HTTPClient.STATUS_DISCONNECTED:
		return
	_meta_req.request(_base_url + "data/meta.json?t=%d" % Time.get_ticks_msec())


func _on_meta_completed(result: int, code: int, _headers: PackedStringArray, body: PackedByteArray) -> void:
	if result != HTTPRequest.RESULT_SUCCESS or code != 200:
		if _version == "":
			_set_status("Waiting for map editor at " + _base_url)
		return
	var meta = JSON.parse_string(body.get_string_from_utf8())
	if typeof(meta) != TYPE_DICTIONARY or not meta.has("version"):
		return
	if str(meta["version"]) != _version:
		_data_req.request(_base_url + "data/terrain.json?t=%d" % Time.get_ticks_msec())


func _on_data_completed(result: int, code: int, _headers: PackedStringArray, body: PackedByteArray) -> void:
	if result != HTTPRequest.RESULT_SUCCESS or code != 200:
		return
	var data = JSON.parse_string(body.get_string_from_utf8())
	if typeof(data) != TYPE_DICTIONARY or not data.has("heights"):
		return
	_build_terrain(data)
	_version = str(data["version"])
	_set_status("Terrain %s  (%dx%d)" % [_version.substr(0, 8), int(data["n"]), int(data["n"])])


# ---------------------------------------------------------------- 메시 생성
func _build_terrain(data: Dictionary) -> void:
	var n: int = int(data["n"])
	var hs: Array = data["heights"]
	var bs: Array = data["biomes"]
	var sea: float = float(data["sea_level"])
	var count := n * n
	if hs.size() != count or bs.size() != count:
		return
	var cell := WORLD_SIZE / float(n - 1)
	var half := WORLD_SIZE / 2.0

	var y := PackedFloat32Array()
	var bio := PackedInt32Array()
	y.resize(count)
	bio.resize(count)
	for i in count:
		y[i] = (float(hs[i]) - sea) * HEIGHT_SCALE
		bio[i] = clampi(int(bs[i]), 0, biome_colors.size() - 1)

	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var cols := PackedColorArray()
	var uv1 := PackedVector2Array()
	var uv2 := PackedVector2Array()
	verts.resize(count)
	norms.resize(count)
	cols.resize(count)
	uv1.resize(count)
	uv2.resize(count)
	var depth := PackedByteArray()
	depth.resize(count)
	for r in n:
		for c in n:
			var i := r * n + c
			# 데이터의 행 r은 남→북. 3D에서는 북쪽을 -Z 방향으로 둠 (X = 동쪽)
			verts[i] = Vector3(c * cell - half, y[i], half - r * cell)
			# 이웃 높이 차로 법선 계산 (중앙 차분)
			var hl := y[r * n + maxi(c - 1, 0)]
			var hr := y[r * n + mini(c + 1, n - 1)]
			var hd := y[maxi(r - 1, 0) * n + c]
			var hu := y[mini(r + 1, n - 1) * n + c]
			norms[i] = Vector3(hl - hr, 2.0 * cell, hu - hd).normalized()
			# 셰이더용 바이옴 비율: UV = (사막, 눈), UV2 = (숲, 산), COLOR.a = 해변
			var b := bio[i]
			var col := biome_colors[b]
			col.a = 1.0 if b == BEACH else (0.4 if b == FROZEN_BEACH else 0.0)
			cols[i] = col
			uv1[i] = Vector2(1.0 if b == DESERT else 0.0, 1.0 if b == SNOW else (0.6 if b == FROZEN_BEACH else 0.0))
			uv2[i] = Vector2(1.0 if b == FOREST else 0.0, 1.0 if b == MOUNTAIN else 0.0)
			# 물 깊이 그림 (0 = 해안·육지, 255 = 깊은 바다)
			var is_water := b == OCEAN or b == LAKE or b == RIVER
			depth[i] = int(clampf(-y[i] / DEPTH_FULL, 0.0, 1.0) * 255.0) if is_water else 0

	var idx := PackedInt32Array()
	idx.resize((n - 1) * (n - 1) * 6)
	var k := 0
	for r in n - 1:
		for c in n - 1:
			var a := r * n + c
			var b := a + 1
			var d := a + n
			var e := d + 1
			idx[k] = a; idx[k + 1] = d; idx[k + 2] = b
			idx[k + 3] = b; idx[k + 4] = d; idx[k + 5] = e
			k += 6

	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = verts
	arrays[Mesh.ARRAY_NORMAL] = norms
	arrays[Mesh.ARRAY_COLOR] = cols
	arrays[Mesh.ARRAY_TEX_UV] = uv1
	arrays[Mesh.ARRAY_TEX_UV2] = uv2
	arrays[Mesh.ARRAY_INDEX] = idx
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var mat := ShaderMaterial.new()
	mat.shader = TERRAIN_SHADER
	mesh.surface_set_material(0, mat)
	_terrain.mesh = mesh

	var img := Image.create_from_data(n, n, false, Image.FORMAT_R8, depth)
	_water_mat.set_shader_parameter("depth_map", ImageTexture.create_from_image(img))

	_build_decor(n, y, bio, norms, cell, half)


# ---------------------------------------------------------------- 장식 (나무·선인장·바위)
# 칸마다 고정된 난수를 써서, 맵의 다른 곳을 고쳐도 그대로인 곳의 장식은 움직이지 않게 한다.
func _rand(i: int, k: int) -> float:
	return float(hash(i * 16 + k) & 0xFFFF) / 65535.0


func _decor_mat() -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.vertex_color_use_as_albedo = true      # MultiMesh의 개체별 색을 씀
	m.roughness = 0.9
	return m


func _cone(bottom: float, height: float) -> CylinderMesh:
	var m := CylinderMesh.new()
	m.top_radius = 0.0
	m.bottom_radius = bottom
	m.height = height
	m.radial_segments = 7
	m.rings = 1
	m.material = _decor_mat()
	return m


func _column(top: float, bottom: float, height: float, segments: int) -> CylinderMesh:
	var m := CylinderMesh.new()
	m.top_radius = top
	m.bottom_radius = bottom
	m.height = height
	m.radial_segments = segments
	m.rings = 1
	m.material = _decor_mat()
	return m


func _blob(radius: float, height: float, segments: int, rings: int) -> SphereMesh:
	var m := SphereMesh.new()
	m.radius = radius
	m.height = height
	m.radial_segments = segments
	m.rings = rings
	m.material = _decor_mat()
	return m


func _build_decor(n: int, y: PackedFloat32Array, bio: PackedInt32Array, norms: PackedVector3Array,
		cell: float, half: float) -> void:
	for child in _decor.get_children():
		child.queue_free()
	# 종류 이름 → [메시, 위치·크기 목록, 색 목록]
	var parts := {
		"trunk": [_column(0.10, 0.14, 0.6, 5), [], []],
		"pine_low": [_cone(0.75, 1.5), [], []],
		"pine_top": [_cone(0.5, 1.1), [], []],
		"leafy": [_blob(0.7, 1.2, 8, 4), [], []],
		"cactus": [_column(0.12, 0.14, 1.2, 6), [], []],
		"cactus_arm": [_column(0.08, 0.08, 0.5, 5), [], []],
		"rock": [_blob(0.5, 0.8, 6, 3), [], []],
	}
	var counts := {"trees": 0, "cacti": 0, "rocks": 0}
	for r in n:
		for c in n:
			var i := r * n + c
			var h := y[i]
			if h <= 0.15:
				continue                          # 물·물가에는 놓지 않음
			var b := bio[i]
			var up := norms[i].y                  # 1 = 평평
			var roll := _rand(i, 0)
			var kind := ""
			match b:
				FOREST:
					if roll < 0.20 and up > 0.75:
						kind = "pine" if _rand(i, 5) < 0.6 else "leafy"
				PLAINS:
					if roll < 0.005 and up > 0.8:
						kind = "leafy"
					elif roll < 0.008:
						kind = "rock"
				DESERT:
					if roll < 0.008 and up > 0.8:
						kind = "cactus"
					elif roll < 0.013:
						kind = "rock_desert"
				MOUNTAIN:
					if roll < 0.035:
						kind = "rock"
					elif roll < 0.045 and up > 0.7 and h < 8.0:
						kind = "pine"
				SNOW:
					if roll < 0.012 and up > 0.7:
						kind = "pine_snow"
					elif roll < 0.022:
						kind = "rock_snow"
				BEACH:
					if roll < 0.002:
						kind = "rock"
			if kind == "":
				continue
			# 칸 안에서 위치를 흩뜨리고, 크기·방향도 조금씩 다르게
			var pos := Vector3(c * cell - half + (_rand(i, 1) - 0.5) * cell, h - 0.05,
					half - r * cell + (_rand(i, 2) - 0.5) * cell)
			var s := 0.75 + 0.6 * _rand(i, 3)
			var rot := Basis(Vector3.UP, _rand(i, 4) * TAU)
			var shade := _rand(i, 6)
			match kind:
				"pine", "pine_snow":
					var snowy := kind == "pine_snow"
					var leaf := Color(0.10, 0.32, 0.14).lerp(Color(0.17, 0.43, 0.19), shade)
					_add(parts, "trunk", Transform3D(rot.scaled(Vector3.ONE * s), pos + Vector3(0, 0.3 * s, 0)), Color(0.35, 0.24, 0.15))
					_add(parts, "pine_low", Transform3D(rot.scaled(Vector3.ONE * s), pos + Vector3(0, 1.15 * s, 0)),
							leaf.lerp(Color(0.85, 0.90, 0.93), 0.45) if snowy else leaf)
					_add(parts, "pine_top", Transform3D(rot.scaled(Vector3.ONE * s), pos + Vector3(0, 1.8 * s, 0)),
							Color(0.92, 0.95, 0.98) if snowy else leaf.lightened(0.08))
					counts["trees"] += 1
				"leafy":
					var leaf := Color(0.24, 0.50, 0.17).lerp(Color(0.40, 0.62, 0.21), shade)
					_add(parts, "trunk", Transform3D(rot.scaled(Vector3.ONE * s), pos + Vector3(0, 0.3 * s, 0)), Color(0.38, 0.26, 0.16))
					_add(parts, "leafy", Transform3D(rot.scaled(Vector3.ONE * s), pos + Vector3(0, 1.05 * s, 0)), leaf)
					counts["trees"] += 1
				"cactus":
					var green := Color(0.23, 0.48, 0.24).lerp(Color(0.33, 0.56, 0.28), shade)
					var bas := rot.scaled(Vector3.ONE * s)
					_add(parts, "cactus", Transform3D(bas, pos + Vector3(0, 0.6 * s, 0)), green)
					_add(parts, "cactus_arm", Transform3D(bas, pos + bas * Vector3(0.24, 0.75, 0)), green)
					if _rand(i, 7) < 0.5:
						_add(parts, "cactus_arm", Transform3D(bas, pos + bas * Vector3(-0.22, 0.55, 0)), green)
					counts["cacti"] += 1
				"rock", "rock_desert", "rock_snow":
					var base_col := Color(0.62, 0.47, 0.34) if kind == "rock_desert" else Color(0.47, 0.45, 0.43)
					if kind == "rock_snow":
						base_col = Color(0.55, 0.56, 0.60)
					var size := Vector3(0.6 + _rand(i, 7), 0.4 + 0.6 * _rand(i, 8), 0.6 + _rand(i, 9)) * s
					_add(parts, "rock", Transform3D(rot * Basis.from_scale(size), pos + Vector3(0, 0.1 * size.y, 0)),
							base_col.darkened(0.25 * shade))
					counts["rocks"] += 1

	for part_name in parts:
		var part: Array = parts[part_name]
		var transforms: Array = part[1]
		if transforms.is_empty():
			continue
		var colors: Array = part[2]
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = true                      # instance_count보다 먼저 정해야 함
		mm.mesh = part[0]
		mm.instance_count = transforms.size()
		for j in transforms.size():
			mm.set_instance_transform(j, transforms[j])
			mm.set_instance_color(j, colors[j])
		var inst := MultiMeshInstance3D.new()
		inst.multimesh = mm
		_decor.add_child(inst)
	_decor_info = "trees %d, cacti %d, rocks %d" % [counts["trees"], counts["cacti"], counts["rocks"]]
	_refresh_status()


func _add(parts: Dictionary, part_name: String, t: Transform3D, color: Color) -> void:
	var part: Array = parts[part_name]
	if part[1].size() >= DECOR_CAP:
		return
	part[1].append(t)
	part[2].append(color)


# ---------------------------------------------------------------- 카메라 조작
func _update_camera() -> void:
	_pivot.rotation_degrees = Vector3(_pitch, _yaw, 0.0)
	_cam.position = Vector3(0.0, 0.0, _dist)


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion:
		var motion := event as InputEventMouseMotion
		if motion.button_mask & MOUSE_BUTTON_MASK_LEFT:
			_yaw -= motion.relative.x * 0.3
			_pitch = clampf(_pitch - motion.relative.y * 0.3, -89.0, -5.0)
			_update_camera()
		elif motion.button_mask & (MOUSE_BUTTON_MASK_RIGHT | MOUSE_BUTTON_MASK_MIDDLE):
			var cam_basis := _cam.global_transform.basis
			var right := Vector3(cam_basis.x.x, 0.0, cam_basis.x.z).normalized()
			var forward := Vector3(-cam_basis.z.x, 0.0, -cam_basis.z.z).normalized()
			var p := _pivot.position + (-right * motion.relative.x + forward * motion.relative.y) * _dist * 0.002
			_pivot.position = Vector3(clampf(p.x, -half_size(), half_size()), 0.0, clampf(p.z, -half_size(), half_size()))
	elif event is InputEventMouseButton and event.is_pressed():
		var button := event as InputEventMouseButton
		if button.button_index == MOUSE_BUTTON_WHEEL_UP:
			_dist = clampf(_dist * 0.9, 25.0, 400.0)
			_update_camera()
		elif button.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_dist = clampf(_dist * 1.1, 25.0, 400.0)
			_update_camera()
	elif event is InputEventKey and event.is_pressed() and (event as InputEventKey).keycode == KEY_D:
		_decor.visible = not _decor.visible
		_refresh_status()
	elif event is InputEventKey and event.is_pressed() and (event as InputEventKey).keycode == KEY_R:
		_yaw = -30.0
		_pitch = -45.0
		_dist = 150.0
		_pivot.position = Vector3.ZERO
		_update_camera()


func half_size() -> float:
	return WORLD_SIZE / 2.0
