// 지형 표면 셰이더: 바이옴마다 다른 질감 + 비탈 바위 + 봉우리 눈 + 물속 색
// 정점 데이터: UV = (사막, 눈) 비율, UV2 = (숲, 산) 비율, COLOR.a = 해변 비율, 나머지 = 풀밭
// (비율은 정점마다 0/1이고 삼각형 안에서 섞여 경계가 부드럽게 바뀜)
shader_type spatial;
render_mode cull_disabled;

varying vec3 world_pos;
varying vec3 world_normal;
varying vec4 masks;     // x 사막, y 눈, z 숲, w 산
varying float beach;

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

float fbm(vec2 p) {
	float v = 0.0;
	float amp = 0.5;
	for (int k = 0; k < 4; k++) {
		v += amp * vnoise(p);
		p = p * 2.03 + vec2(17.1, 9.2);
		amp *= 0.5;
	}
	return v / 0.9375;
}

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	world_normal = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
	masks = vec4(UV.x, UV.y, UV2.x, UV2.y);
	beach = COLOR.a;
}

void fragment() {
	vec2 p = world_pos.xz;
	float h = world_pos.y;
	float upness = clamp(normalize(world_normal).y, 0.0, 1.0);   // 1 = 평평, 0 = 절벽
	float slope = 1.0 - upness;
	float n_big = fbm(p * 0.12);
	float n_mid = fbm(p * 0.45);
	float n_fine = vnoise(p * 3.0);

	// 평원: 두 가지 녹색 + 마른 풀 얼룩
	vec3 grass = mix(vec3(0.30, 0.52, 0.17), vec3(0.50, 0.66, 0.24), n_mid);
	grass = mix(grass, vec3(0.66, 0.64, 0.32), smoothstep(0.62, 0.78, n_big) * 0.6);
	grass *= 0.92 + 0.16 * n_fine;
	// 숲 바닥: 어둡고 얼룩진 녹색
	vec3 forest = mix(vec3(0.07, 0.22, 0.08), vec3(0.15, 0.33, 0.11), n_mid) * (0.85 + 0.3 * n_fine);
	// 사막: 모래색 + 바람 물결 무늬
	float ripple = sin(dot(p, vec2(0.83, 0.56)) * 6.0 + n_mid * 5.0);
	vec3 desert = mix(vec3(0.83, 0.68, 0.45), vec3(0.94, 0.81, 0.57), n_mid) * (0.94 + 0.06 * ripple);
	// 산: 높이에 따라 층이 진 바위
	float strata = 0.5 + 0.5 * sin(h * 2.4 + n_mid * 4.0);
	vec3 rock = mix(vec3(0.33, 0.29, 0.26), vec3(0.52, 0.47, 0.41), strata * 0.6 + n_fine * 0.4);
	// 눈, 해변 모래
	vec3 snow = mix(vec3(0.86, 0.90, 0.97), vec3(1.0, 1.0, 1.0), n_fine);
	vec3 sand = mix(vec3(0.88, 0.80, 0.60), vec3(0.97, 0.90, 0.72), n_fine);

	float wd = masks.x;
	float ws = masks.y;
	float wf = masks.z;
	float wm = masks.w;
	float wb = beach;
	float wg = max(1.0 - (wd + ws + wf + wm + wb), 0.0);
	float total = wg + wd + ws + wf + wm + wb + 0.0001;
	vec3 col = (grass * wg + desert * wd + snow * ws + forest * wf + rock * wm + sand * wb) / total;

	// 가파른 비탈은 바위가 드러남 (눈·해변은 덜)
	float cliff = smoothstep(0.30, 0.55, slope) * (1.0 - 0.6 * ws) * (1.0 - wb);
	vec3 cliff_col = mix(rock * 0.9, desert * 0.72, wd);      // 사막 비탈은 회색 바위 대신 사암색
	col = mix(col, cliff_col, cliff);
	// 아주 높은 봉우리 끝에만 눈 (눈 지형이 아닌 산은 대부분 바위로 보이게)
	float peak_snow = smoothstep(14.0, 16.5, h + n_mid * 2.0) * smoothstep(0.25, 0.6, upness);
	col = mix(col, snow, peak_snow);
	// 물속: 깊을수록 어둡고 푸르게
	float under = clamp(-h / 4.0, 0.0, 1.0);
	col = mix(col, mix(sand * 0.8, vec3(0.05, 0.18, 0.30), under), step(h, 0.0));

	float snowy = clamp(ws + peak_snow, 0.0, 1.0);
	ALBEDO = col;
	ROUGHNESS = mix(0.95, 0.6, snowy);
	SPECULAR = mix(0.2, 0.45, snowy) + snowy * step(0.97, vnoise(p * 25.0)) * 0.5;   // 눈 반짝임
}
