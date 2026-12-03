// Cubemap texture bases match Pannellum's WebGL textureCube lookup. Each tuple
// specifies the face's outward, image-right, and image-down directions.
const faces = {
  f: [[0, 0, 1], [1, 0, 0], [0, -1, 0]],
  r: [[1, 0, 0], [0, 0, -1], [0, -1, 0]],
  b: [[0, 0, -1], [-1, 0, 0], [0, -1, 0]],
  l: [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
  u: [[0, 1, 0], [1, 0, 0], [0, 0, 1]],
  d: [[0, -1, 0], [1, 0, 0], [0, 0, -1]],
};
const rad = Math.PI / 180;
const dot = (a, b) => a.reduce((total, value, i) => total + value * b[i], 0);

function faceRay(face, [u, v], [width, height]) {
  const [normal, right, down] = faces[face];
  return normal.map((value, i) => value + (2*u/width - 1)*right[i] + (2*v/height - 1)*down[i]);
}

export function observationAngles(observation) {
  const [x, y, z] = faceRay(observation.face, observation.anchor_px, observation.size_px);
  return [Math.atan2(y, Math.hypot(x, z)) / rad, Math.atan2(x, z) / rad];
}

export function createPanoramaAnnotations(container, viewer, select) {
  const layer = document.createElement("div");
  const canvas = document.createElement("canvas");
  layer.className = "panorama-annotations";
  layer.append(canvas);
  container.append(layer);
  const gl = canvas.getContext("webgl", {alpha: true, premultipliedAlpha: false});
  if (!gl) {
    layer.remove();
    throw new Error("Panorama overlays need WebGL.");
  }
  function shader(type, source) {
    const result = gl.createShader(type);
    gl.shaderSource(result, source);
    gl.compileShader(result);
    if (!gl.getShaderParameter(result, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(result));
    return result;
  }
  const program = gl.createProgram();
  const vertex = shader(gl.VERTEX_SHADER, `
    attribute vec2 corner;
    varying vec2 screen;
    void main() { screen = corner; gl_Position = vec4(corner, 0., 1.); }`);
  const fragment = shader(gl.FRAGMENT_SHADER, `
    precision highp float;
    varying vec2 screen;
    uniform samplerCube overlays;
    uniform vec3 forward, right, up;
    uniform vec2 halfFov;
    void main() {
      gl_FragColor = textureCube(overlays,
          forward + screen.x * halfFov.x * right + screen.y * halfFov.y * up);
    }`);
  gl.attachShader(program, vertex);
  gl.attachShader(program, fragment);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.deleteShader(vertex);
  gl.deleteShader(fragment);
  gl.useProgram(program);
  const quad = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const position = gl.getAttribLocation(program, "corner");
  gl.enableVertexAttribArray(position);
  gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
  const uniforms = Object.fromEntries(["forward", "right", "up", "halfFov"].map(
    name => [name, gl.getUniformLocation(program, name)]));
  const texture = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_CUBE_MAP, texture);
  for (const parameter of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) {
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, parameter, gl.CLAMP_TO_EDGE);
  }
  for (const parameter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) {
    gl.texParameteri(gl.TEXTURE_CUBE_MAP, parameter, gl.NEAREST);
  }
  const targets = {
    f: gl.TEXTURE_CUBE_MAP_POSITIVE_Z, r: gl.TEXTURE_CUBE_MAP_POSITIVE_X,
    b: gl.TEXTURE_CUBE_MAP_NEGATIVE_Z, l: gl.TEXTURE_CUBE_MAP_NEGATIVE_X,
    u: gl.TEXTURE_CUBE_MAP_POSITIVE_Y, d: gl.TEXTURE_CUBE_MAP_NEGATIVE_Y,
  };
  const tile = document.createElement("canvas");
  // Texture coordinates stay in raw JPEG space, including the polar faces.
  tile.width = tile.height = 512;
  const ctx = tile.getContext("2d");
  let markers = [];
  let observations = [];
  let cellPx;
  let opacity;
  let enabled = false;
  let labels = true;
  let frame;
  let lastView;
  let pressed;

  function basis() {
    const yaw = viewer.getYaw() * rad;
    const pitch = viewer.getPitch() * rad;
    const sy = Math.sin(yaw), cy = Math.cos(yaw);
    const sp = Math.sin(pitch), cp = Math.cos(pitch);
    const width = layer.clientWidth, height = layer.clientHeight;
    const horizontal = Math.tan(viewer.getHfov() * rad / 2);
    return {
      width, height, horizontal, vertical: horizontal * height / Math.max(width, 1),
      forward: [sy*cp, sp, cy*cp], right: [cy, 0, -sy], up: [-sy*sp, cp, -cy*sp],
    };
  }

  function draw() {
    frame = requestAnimationFrame(draw);
    if (!enabled || !layer.clientWidth || !layer.clientHeight) return;
    const view = basis();
    const viewKey = JSON.stringify(view);
    if (viewKey === lastView) return;
    lastView = viewKey;
    const scale = Math.min(devicePixelRatio, 2);
    const width = Math.round(view.width * scale), height = Math.round(view.height * scale);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    for (const name of ["forward", "right", "up"]) gl.uniform3fv(uniforms[name], view[name]);
    gl.uniform2f(uniforms.halfFov, view.horizontal, view.vertical);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    const visible = [];
    for (const {button, ray} of markers) {
      const depth = dot(ray, view.forward);
      if (!labels || depth <= 0) {
        button.hidden = true;
        continue;
      }
      const x = 0.5 + dot(ray, view.right) / (2 * depth * view.horizontal);
      const y = 0.5 - dot(ray, view.up) / (2 * depth * view.vertical);
      const edge = Math.max(0.06, 56 / view.width);
      if (x >= edge && x <= 1 - edge && y >= 0.07 && y <= 0.91) {
        visible.push({button, x, y, centerDistance: Math.hypot(x - 0.5, y - 0.5)});
      } else {
        button.hidden = true;
      }
    }
    visible.sort((a, b) => (
      Number(b.button.dataset.treeId === layer.dataset.selectedTree) -
      Number(a.button.dataset.treeId === layer.dataset.selectedTree) ||
      a.centerDistance - b.centerDistance
    ));
    const placed = [];
    for (const item of visible) {
      const {button, x, y} = item;
      button.hidden = placed.some(other => other.button.dataset.treeId === button.dataset.treeId ||
        (Math.abs(other.x - x) * view.width < 108 && Math.abs(other.y - y) * view.height < 34));
      if (button.hidden) continue;
      button.style.left = `${x * 100}%`;
      button.style.top = `${y * 100}%`;
      placed.push(item);
    }
  }

  function set(data, treeId, options) {
    const sameData = observations === data.observations &&
      layer.dataset.selectedTree === (treeId || "");
    if (enabled !== options.enabled || labels !== options.labels) lastView = null;
    ({enabled, opacity, labels} = options);
    layer.hidden = !enabled;
    canvas.style.opacity = opacity;
    if (sameData) return;
    observations = data.observations;
    cellPx = data.method?.depth_cell_px;
    layer.dataset.selectedTree = treeId || "";
    lastView = null;
    const ordered = [...observations].sort((a, b) =>
      Number(a.tree_id === treeId) - Number(b.tree_id === treeId));
    for (const [face, target] of Object.entries(targets)) {
      ctx.clearRect(0, 0, tile.width, tile.height);
      for (const observation of ordered.filter(item => item.face === face)) {
        const sx = cellPx * tile.width / observation.size_px[0];
        const sy = cellPx * tile.height / observation.size_px[1];
        ctx.fillStyle = observation.color;
        ctx.globalAlpha = !treeId || treeId === observation.tree_id ? 1 : 0.4;
        for (const [row, start, end] of observation.runs) {
          ctx.fillRect(start * sx, row * sy, (end - start) * sx, sy);
        }
      }
      gl.texImage2D(target, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, tile);
    }
    const focused = document.activeElement?.dataset.treeId;
    for (const marker of markers) marker.button.remove();
    markers = ordered.map(observation => {
      const button = document.createElement("button");
      button.className = "panorama-tree-label";
      button.type = "button";
      button.hidden = true;
      button.dataset.treeId = observation.tree_id;
      button.textContent = `Tree ${observation.tree_id.slice(-6)}`;
      button.setAttribute("aria-label", `Select ${observation.tree_id} in point cloud`);
      button.setAttribute("aria-pressed", String(observation.tree_id === treeId));
      button.style.setProperty("--tree-color", observation.color);
      button.onpointerdown = event => event.stopPropagation();
      button.onmousedown = event => event.stopPropagation();
      button.onclick = () => select(observation.tree_id);
      layer.append(button);
      return {button, ray: faceRay(observation.face, observation.anchor_px, observation.size_px)};
    });
    if (focused) {
      const marker = markers.find(item => item.button.dataset.treeId === focused);
      if (marker) {
        marker.button.hidden = !labels;
        marker.button.focus({preventScroll: true});
      }
    }
  }

  function start(event) {
    pressed = [event.clientX, event.clientY];
  }

  function pick(event) {
    if (!enabled || !Number(opacity) || !pressed || event.target.closest("button, .pnlm-hotspot") ||
        Math.hypot(event.clientX - pressed[0], event.clientY - pressed[1]) > 5) return;
    const [pitch, yaw] = viewer.mouseEventToCoords(event).map(value => value * rad);
    const direction = [Math.sin(yaw)*Math.cos(pitch), Math.sin(pitch), Math.cos(yaw)*Math.cos(pitch)];
    const face = Object.keys(faces).reduce((a, b) =>
      dot(direction, faces[a][0]) >= dot(direction, faces[b][0]) ? a : b);
    const [normal, right, down] = faces[face];
    const depth = dot(direction, normal);
    for (const observation of observations.filter(item => item.face === face)) {
      const u = (0.5 + 0.5 * dot(direction, right) / depth) * observation.size_px[0];
      const v = (0.5 + 0.5 * dot(direction, down) / depth) * observation.size_px[1];
      const col = Math.floor(u / cellPx), row = Math.floor(v / cellPx);
      if (observation.runs.some(([y, start, end]) => row === y && start <= col && col < end)) {
        select(observation.tree_id);
        return;
      }
    }
  }
  container.addEventListener("pointerdown", start);
  container.addEventListener("click", pick);
  frame = requestAnimationFrame(draw);
  return {set, destroy() {
    cancelAnimationFrame(frame);
    container.removeEventListener("pointerdown", start);
    container.removeEventListener("click", pick);
    gl.deleteTexture(texture);
    gl.deleteBuffer(quad);
    gl.deleteProgram(program);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    layer.remove();
  }};
}
