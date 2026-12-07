/* A slow, clean backdrop: three soft fields of colour drifting across a deep
   ink base. No noise texture — at this size noise reads as a dirty screen, not
   as depth. Ordered dithering keeps the large gradients from banding.

   Decoration only: it stops on a hidden tab, on prefers-reduced-motion, and if
   WebGL is missing the page falls back to the flat CSS background. */

const VERT = `
attribute vec2 p;
void main() { gl_Position = vec4(p, 0.0, 1.0); }
`;

const FRAG = `
precision highp float;
uniform vec2 u_res;
uniform float u_time;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

// One soft elliptical field: 1 at the centre, 0 at the rim.
float field(vec2 p, vec2 c, vec2 r, float power) {
  vec2 d = (p - c) / r;
  float v = 1.0 - dot(d, d);
  return pow(clamp(v, 0.0, 1.0), power);
}

void main() {
  vec2 p = (gl_FragCoord.xy - 0.5 * u_res.xy) / min(u_res.x, u_res.y);
  float t = u_time * 0.05;

  vec3 deep = vec3(0.024, 0.028, 0.037);
  vec3 teal = vec3(0.070, 0.135, 0.150);
  vec3 plum = vec3(0.115, 0.080, 0.185);
  vec3 warm = vec3(0.180, 0.130, 0.080);

  vec3 colour = deep;

  vec2 a = vec2(-0.62 + 0.10 * sin(t * 0.9), -0.34 + 0.07 * cos(t * 0.7));
  colour = mix(colour, teal, field(p, a, vec2(0.85, 0.95), 1.8) * 0.34);

  vec2 b = vec2(0.66 + 0.08 * cos(t * 0.8), 0.46 + 0.09 * sin(t * 1.1));
  colour = mix(colour, plum, field(p, b, vec2(0.95, 0.80), 1.9) * 0.36);

  vec2 c = vec2(0.10 + 0.12 * sin(t * 0.6 + 1.7), -0.78);
  colour = mix(colour, warm, field(p, c, vec2(1.20, 0.60), 2.2) * 0.20);

  // A faint lift toward the upper-left keeps the heading area from going flat.
  colour += vec3(0.012, 0.014, 0.018) * field(p, vec2(-0.45, 0.55), vec2(1.4, 1.1), 2.4);

  // Vignette so the type is the brightest thing on screen.
  float vignette = 1.0 - 0.5 * smoothstep(0.45, 1.55, length(p * vec2(0.86, 1.0)));
  colour *= vignette;

  // Ordered dither: +/- half a 8-bit step, kills gradient banding.
  float dither = (hash(gl_FragCoord.xy) - 0.5) / 255.0;
  colour += dither;

  gl_FragColor = vec4(colour, 1.0);
}
`;

export function mountShader(canvas) {
  const gl = canvas.getContext("webgl", { antialias: false, alpha: false, powerPreference: "low-power" });
  if (!gl) return () => {};

  const compile = (type, source) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      console.warn(gl.getShaderInfoLog(shader));
      return null;
    }
    return shader;
  };

  const vs = compile(gl.VERTEX_SHADER, VERT);
  const fs = compile(gl.FRAGMENT_SHADER, FRAG);
  if (!vs || !fs) return () => {};

  const program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return () => {};

  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);

  const position = gl.getAttribLocation(program, "p");
  const resolution = gl.getUniformLocation(program, "u_res");
  const time = gl.getUniformLocation(program, "u_time");

  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let frame = 0;
  let running = true;
  let last = 0;
  const start = performance.now();

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const width = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
      gl.viewport(0, 0, width, height);
    }
  };

  const paint = (now) => {
    resize();
    gl.useProgram(program);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(position);
    gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
    gl.uniform2f(resolution, canvas.width, canvas.height);
    gl.uniform1f(time, reduced ? 18.0 : (now - start) / 1000);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };

  const draw = (now) => {
    if (!running) return;
    frame = requestAnimationFrame(draw);
    // 30fps is plenty for a drift this slow and halves the GPU cost.
    if (now - last < 33) return;
    last = now;
    paint(now);
  };

  if (reduced) paint(performance.now());
  else frame = requestAnimationFrame(draw);

  const onVisibility = () => {
    running = !document.hidden;
    if (running) frame = requestAnimationFrame(draw);
    else cancelAnimationFrame(frame);
  };
  document.addEventListener("visibilitychange", onVisibility);
  window.addEventListener("resize", resize);

  return () => {
    running = false;
    cancelAnimationFrame(frame);
    document.removeEventListener("visibilitychange", onVisibility);
    window.removeEventListener("resize", resize);
  };
}
