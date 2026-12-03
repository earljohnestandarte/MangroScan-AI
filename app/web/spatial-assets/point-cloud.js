import * as THREE from "three";
import {OrbitControls} from "./vendor/OrbitControls.js";
import {PLYLoader} from "./vendor/PLYLoader.js";

const BACKGROUND = 0x101510;

export async function createCloud(container, url, manifest, onPick, onTreeSelect) {
  let response;
  try {
    response = await fetch(url, {signal: AbortSignal.timeout(45000)});
  } catch (error) {
    throw new Error("The point-cloud download failed. Check the connection and retry.", {cause: error});
  }
  if (!response.ok) throw new Error(`Point-cloud preview is unavailable (HTTP ${response.status}).`);
  const bytes = await response.arrayBuffer();
  const loader = new PLYLoader();
  loader.setCustomPropertyNameMapping({scanId: ["scan_id"]});
  let geometry;
  try {
    geometry = loader.parse(bytes);
    const position = geometry?.getAttribute("position");
    if (!position?.count || position.count !== manifest.point_count || !geometry.hasAttribute("color")) {
      throw new Error("The point count or RGB attributes do not match the manifest.");
    }
    geometry.computeBoundingBox();
    if (![...geometry.boundingBox.min, ...geometry.boundingBox.max].every(Number.isFinite)) {
      throw new Error("Invalid point-cloud bounds.");
    }
  } catch (error) {
    geometry?.dispose();
    throw new Error("The point-cloud preview is invalid. Check the dataset’s PLY asset.", {cause: error});
  }

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({antialias: true});
  } catch (error) {
    geometry.dispose();
    throw new Error("WebGL could not start. Enable graphics acceleration and retry.", {cause: error});
  }

  const verticalAxis = manifest.vertical_axis_index ?? 2;
  const upSign = manifest.vertical_direction_sign ?? 1;
  const world = new THREE.Scene();
  world.background = new THREE.Color(BACKGROUND);
  const camera = new THREE.PerspectiveCamera(48, 1, 0.05, 1000);
  camera.up.set(0, 0, 0).setComponent(verticalAxis, upSign);
  const material = new THREE.PointsMaterial({size: 2, sizeAttenuation: false, vertexColors: true});
  const points = new THREE.Points(geometry, material);
  world.add(points);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.append(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  const position = geometry.getAttribute("position");
  const scanId = geometry.getAttribute("scanId");
  const direction = new THREE.Vector3(1, -1, 0).addScaledVector(camera.up, 0.7);
  let selectionBox;
  let highlight;
  let instanceObjects = [];
  let instanceByTree = new Map();
  let needsInitialFrame = true;
  const measurements = [];

  function render() {
    if (!container.clientWidth || !container.clientHeight) return;
    renderer.render(world, camera);
    for (const {anchor, label} of measurements) {
      const p = anchor.clone().project(camera);
      label.hidden = Math.abs(p.x) > 0.7 || Math.abs(p.y) > 0.95 || Math.abs(p.z) > 1;
      label.style.left = `${(p.x + 1) * 50}%`;
      label.style.top = `${(1 - p.y) * 50}%`;
    }
  }

  function showMeasurements(tree) {
    for (const {line, label} of measurements.splice(0)) {
      world.remove(line);
      line.geometry.dispose();
      line.material.dispose();
      label.remove();
    }
    function annotate(vertices, anchor, text, color) {
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(vertices),
        new THREE.LineBasicMaterial({color, depthTest: false}));
      line.renderOrder = 3;
      world.add(line);
      const label = document.createElement("div");
      label.className = "metric-label";
      label.textContent = text;
      container.append(label);
      measurements.push({line, label, anchor});
    }
    const height = tree?.measurements?.height;
    if (height?.value_m != null && height.vertical_direction_sign === upSign &&
        height.base_endpoint_m && height.top_endpoint_m) {
      const base = new THREE.Vector3(...height.base_endpoint_m);
      const top = new THREE.Vector3(...height.top_endpoint_m);
      const end = base.clone().setComponent(verticalAxis, top.getComponent(verticalAxis));
      const qualifier = height.status === "lower_bound" ? " (lower bound)" : "";
      annotate([base, end, top], base.clone().lerp(end, 0.5),
        `Height ${height.value_m} m${qualifier}`, 0xffffff);
    }
    const diameter = tree?.measurements?.trunk_diameter;
    if (diameter?.value_m != null && diameter.center_m && diameter.radius_m) {
      const [x, y] = [0, 1, 2].filter(axis => axis !== verticalAxis);
      const center = new THREE.Vector3(...diameter.center_m);
      const circle = Array.from({length: 65}, (_, step) => {
        const angle = step * Math.PI / 32;
        return center.clone()
          .setComponent(x, center.getComponent(x) + diameter.radius_m * Math.cos(angle))
          .setComponent(y, center.getComponent(y) + diameter.radius_m * Math.sin(angle));
      });
      annotate(circle, center, `Diameter ${diameter.value_m} m at ` +
        `${diameter.measurement_height_above_local_base_m} m`, 0x60d9ff);
    }
  }

  function frame(bounds, isSelection = false) {
    const sphere = bounds.getBoundingSphere(new THREE.Sphere());
    const vertical = THREE.MathUtils.degToRad(camera.fov / 2);
    const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
    const distance = Math.max(0.5, sphere.radius / Math.sin(Math.min(vertical, horizontal)));
    const view = isSelection ? camera.position.clone().sub(controls.target) : direction.clone();
    view.normalize();
    camera.position.copy(sphere.center).addScaledVector(view, distance * 1.1);
    camera.near = Math.max(0.01, distance / 1000);
    camera.far = Math.max(distance * 10, geometry.boundingSphere.radius * 10);
    camera.updateProjectionMatrix();
    controls.target.copy(sphere.center);
    controls.update();
    render();
  }

  function resize() {
    const {clientWidth: width, clientHeight: height} = container;
    if (!width || !height) return;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
    if (needsInitialFrame) {
      needsInitialFrame = false;
      frame(geometry.boundingBox);
    } else {
      render();
    }
  }
  geometry.computeBoundingSphere();
  controls.addEventListener("change", render);
  new ResizeObserver(resize).observe(container);
  resize();

  function boundsFrom(min, max) {
    return new THREE.Box3(new THREE.Vector3(...min), new THREE.Vector3(...max));
  }

  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  let pressed;
  renderer.domElement.addEventListener("pointerdown", ({clientX, clientY}) => {
    pressed = [clientX, clientY];
  });
  renderer.domElement.addEventListener("click", ({clientX, clientY}) => {
    if (!pressed || Math.hypot(clientX - pressed[0], clientY - pressed[1]) > 5) return;
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.set(2 * (clientX - rect.left) / rect.width - 1, 1 - 2 * (clientY - rect.top) / rect.height);
    raycaster.params.Points.threshold = Math.max(
      0.02, 4 * camera.position.distanceTo(controls.target) / rect.height,
    );
    raycaster.setFromCamera(mouse, camera);
    // Instance overlays are drawn above the RGB cloud. Pick the colored points
    // by their distance to the cursor before falling back to an unowned RGB point.
    const instanceHit = raycaster.intersectObjects(instanceObjects).sort(
      (a, b) => a.distanceToRay - b.distanceToRay || a.distance - b.distance,
    )[0];
    if (instanceHit) {
      const coords = instanceHit.object.geometry.getAttribute("position");
      onTreeSelect(instanceHit.object.userData.treeId);
      onPick(new THREE.Vector3().fromBufferAttribute(coords, instanceHit.index).toArray());
      return;
    }
    if (highlight) {
      const selectedHit = raycaster.intersectObject(highlight)[0];
      if (selectedHit) {
        const selectedPosition = highlight.geometry.getAttribute("position");
        onPick(new THREE.Vector3().fromBufferAttribute(selectedPosition, selectedHit.index).toArray());
        return;
      }
    }
    const hit = raycaster.intersectObject(points)[0];
    if (hit) onPick(new THREE.Vector3().fromBufferAttribute(position, hit.index).toArray());
  });

  return {
    verticalAxis,
    upSign,
    legacyVerticalDirectionCorrected: manifest.legacy_vertical_direction_corrected,
    resize,
    showBox(selection) {
      if (selectionBox) {
        world.remove(selectionBox);
        selectionBox.geometry.dispose();
        selectionBox.material.dispose();
        selectionBox = null;
      }
      if (selection) {
        selectionBox = new THREE.Box3Helper(
          boundsFrom(selection.bounds_min_m, selection.bounds_max_m), 0xa9d36e,
        );
        world.add(selectionBox);
      }
      render();
    },
    setInstances(instances) {
      for (const object of instanceObjects) {
        world.remove(object);
        object.geometry.dispose();
        object.material.dispose();
      }
      instanceObjects = [];
      instanceByTree = new Map();
      for (const instance of instances) {
        const coordinates = [];
        for (const index of instance.preview_point_indices) {
          if (index < 0 || index >= position.count) continue;
          coordinates.push(position.getX(index), position.getY(index), position.getZ(index));
        }
        const instanceGeometry = new THREE.BufferGeometry();
        instanceGeometry.setAttribute("position", new THREE.Float32BufferAttribute(coordinates, 3));
        const object = new THREE.Points(instanceGeometry, new THREE.PointsMaterial({
          color: instance.color, size: 3, sizeAttenuation: false, depthFunc: THREE.AlwaysDepth,
        }));
        object.renderOrder = 1;
        object.userData.treeId = instance.tree_id;
        world.add(object);
        instanceObjects.push(object);
        instanceByTree.set(instance.tree_id, object);
      }
      render();
    },
    highlight(tree) {
      showMeasurements(tree);
      if (highlight) {
        world.remove(highlight);
        highlight.geometry.dispose();
        highlight.material.dispose();
        highlight = null;
      }
      if (!tree) { render(); return 0; }
      const instance = instanceByTree.get(tree.tree_id);
      let count = 0;
      if (instance) {
        highlight = new THREE.Points(instance.geometry.clone(), new THREE.PointsMaterial({
          color: tree.display_color || instance.material.color, size: 5, sizeAttenuation: false,
          depthFunc: THREE.AlwaysDepth,
        }));
        count = instance.geometry.getAttribute("position").count;
      } else {
        const selection = tree.selection;
        if (!selection.bounds_min_m) return 0;
        const bounds = boundsFrom(selection.bounds_min_m, selection.bounds_max_m);
        const scanIndices = selection.scan_indices && new Set(selection.scan_indices);
        const selected = [];
        const point = new THREE.Vector3();
        for (let i = 0; i < position.count; i++) {
          if (scanIndices && (!scanId || !scanIndices.has(scanId.getX(i)))) continue;
          point.fromBufferAttribute(position, i);
          if (bounds.containsPoint(point)) selected.push(point.x, point.y, point.z);
        }
        const selectedGeometry = new THREE.BufferGeometry();
        selectedGeometry.setAttribute("position", new THREE.Float32BufferAttribute(selected, 3));
        highlight = new THREE.Points(selectedGeometry, new THREE.PointsMaterial({
          color: tree.display_color || 0xffbf51, size: 5, sizeAttenuation: false,
          depthFunc: THREE.AlwaysDepth,
        }));
        count = selected.length / 3;
      }
      highlight.renderOrder = 2;
      world.add(highlight);
      const observedBounds = tree.measured_bounds_m
        ? boundsFrom(...tree.measured_bounds_m)
        : geometry.boundingBox;
      frame(observedBounds, true);
      return count;
    },
  };
}
