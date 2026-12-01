// 물 셰이더: 잔물결 + 깊이에 따른 색(얕은 곳 청록 → 깊은 곳 남색) + 해안 거품
// depth_map: 뷰어가 지형 데이터로 만드는 그림 (R = 물 깊이, 0 = 해안·육지, 1 = 깊은 바다)
shader_type spatial;
render_mode blend_mix, cull_back;

uniform sampler2D depth_map : filter_linear, repeat_disable;
uniform float world_size = 100.0;
uniform vec3 shallow_color : source_color = vec3(0.22, 0.72, 0.78);
uniform vec3 deep_color : source_color = vec3(0.02, 0.17, 0.42);

varying vec3 world_pos;

float hash21(vec2 p) {
	p = fract(p * vec2(123.34, 456.21));
	p += dot(p, p + 45.32);
	return fract(p.x * p.y);
}

float vnoise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	vec2 u = f * f * (3.0 - 2.0 * f);
	float a = hash21(i);
	float b = hash21(i + vec2(1.0, 0.0));
	float c = hash21(i + vec2(0.0, 1.0));
	float d = hash21(i + vec2(1.0, 1.0));
	return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float waves(vec2 p) {
	return vnoise(p * 0.9 + vec2(TIME * 0.20, TIME * 0.13)) + 0.5 * vnoise(p * 2.1 - vec2(TIME * 0.17, TIME * 0.25));
}

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	float w = sin(world_pos.x * 0.35 + TIME * 1.1) * 0.06 + sin(world_pos.z * 0.29 - TIME * 0.8) * 0.06;
	VERTEX.y += w;
	world_pos.y += w;
}

void fragment() {
	vec2 p = world_pos.xz;
	vec2 uv = vec2(p.x / world_size + 0.5, 0.5 - p.y / world_size);
	float d = texture(depth_map, uv).r;

	vec3 col = mix(shallow_color, deep_color, smoothstep(0.0, 0.7, d));
	float n = waves(p);
	// 해안을 따라 밀려왔다 빠지는 거품 띠
	float foam_band = 1.0 - smoothstep(0.02, 0.12, d);
	float foam = foam_band * step(0.45, 0.5 + 0.5 * sin(d * 60.0 - TIME * 2.0 + n * 4.0));
	col = mix(col, vec3(0.95, 0.98, 1.0), foam * 0.8);

	// 잔물결 법선 (잡음의 기울기)
	float e = 0.15;
	float nx = waves(p + vec2(e, 0.0)) - n;
	float nz = waves(p + vec2(0.0, e)) - n;
	vec3 wn = normalize(vec3(-nx * 1.5, 1.0, -nz * 1.5));
	NORMAL = normalize((VIEW_MATRIX * vec4(wn, 0.0)).xyz);

	ALBEDO = col;
	ALPHA = mix(0.5, 0.9, smoothstep(0.0, 0.5, d)) + foam * 0.1;
	ROUGHNESS = 0.08;
	SPECULAR = 0.6;
}
