"use strict";

const elements = Object.fromEntries(
  [...document.querySelectorAll("[id]")].map(element => [element.id, element]),
);
const dataset = new URLSearchParams(location.search).get("dataset") || "site-001";
const datasetPath = encodeURIComponent(dataset);
const api = `/api/v1/spatial/datasets/${datasetPath}`;
const assetRoot = `/outputs/spatial/${datasetPath}/`;
const sceneControls = [elements.scene, elements.previous, elements.next];
let scenes = [];
let sceneIndex = 0;
let panorama;
let panoramaAttempt = 0;
let panoramaTimeout;
let cloud;
let loadingCloud = false;
let picked;
let measurementPick;
let measurementDraft = {};
let selectedTree;
let treeRecords = [];
let treeInstances = [];
let currentPrompt;
let promptImage;
let promptPreview;
let promptPoints = [];
let promptBox;
let promptDrag;
let panoramaLayer;
let annotationModule;
let observationRequest = 0;
const emptyObservations = {observations: []};
let sceneObservations = emptyObservations;
const terrestrialTaxonomy = [
  ["", "Unknown"],
  ["Avicennia spp.", "Avicennia spp. (genus)"],
  ["Bruguiera spp.", "Bruguiera spp. (genus)"],
  ["Ceriops spp.", "Ceriops spp. (genus)"],
  ["Nypa fruticans", "Nypa fruticans"],
  ["Rhizophora spp.", "Rhizophora spp. (genus)"],
  ["Sonneratia spp.", "Sonneratia spp. (genus)"],
];

function assetUrl(path) {
  if (!/^(cubemaps\/scan-\d+-[frblud]\.jpg|point-cloud-preview\.ply)$/.test(path)) {
    throw new Error("The dataset manifest contains an unsupported preview path.");
  }
  return assetRoot + path;
}

async function readJson(path, options) {
  const response = await fetch(api + path, {signal: AbortSignal.timeout(20000), ...options});
  if (!response.ok) {
    if (response.status === 401 || response.status === 403) {
      throw new Error("Enter a valid API key and try again.");
    }
    if (response.status === 404) {
      throw new Error(`Dataset "${dataset}" or its manifest is missing. Check the dataset ID.`);
    }
    const body = await response.json().catch(() => ({}));
    const detail = body.error?.message || body.detail;
    throw new Error(typeof detail === "string" ? detail : `Request failed (HTTP ${response.status}).`);
  }
  return response.json();
}

function status(element, message, error = false) {
  element.textContent = message;
  element.classList.toggle("error", error);
}

function viewportStatus(element, state, message = "", retry = null, retryLabel = null) {
  element.dataset.state = state;
  element.hidden = state === "ready";
  status(element.querySelector("p"), message, state === "error");
  const button = element.querySelector("button");
  if (retryLabel) button.textContent = retryLabel;
  button.hidden = !retry;
  button.onclick = retry;
}

function loadPannellum() {
  if (window.pannellum) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "/spatial-assets/vendor/pannellum.js";
    const fail = () => {
      clearTimeout(timeout);
      script.remove();
      reject(new Error("Pannellum could not load. Check the viewer installation and retry."));
    };
    const timeout = setTimeout(fail, 15000);
    script.onerror = fail;
    script.onload = () => {
      clearTimeout(timeout);
      if (window.pannellum) resolve();
      else fail();
    };
    document.head.append(script);
  });
}

async function showScene(index, focusTree = Boolean(selectedTree)) {
  if (index < 0 || !scenes.length) return;
  sceneIndex = index % scenes.length;
  const item = scenes[sceneIndex];
  const attempt = ++panoramaAttempt;
  clearTimeout(panoramaTimeout);
  panoramaLayer?.destroy();
  panoramaLayer = null;
  panorama?.destroy();
  panorama = null;
  elements.scene.value = item.scene_id;
  clearImagePrompt();
  loadPromptImage();
  [...elements.thumbs.children].forEach((button, i) => {
    button.setAttribute("aria-pressed", String(i === sceneIndex));
  });
  status(elements.sceneStatus, `Scene ${sceneIndex + 1} of ${scenes.length} · ${item.scan_name}`);
  viewportStatus(elements.panoramaMessage, "loading", "Loading panorama…");
  refreshObservations(focusTree);

  const fail = error => {
    if (attempt !== panoramaAttempt) return;
    clearTimeout(panoramaTimeout);
    console.error(`Panorama ${item.scene_id} failed`, error);
    viewportStatus(elements.panoramaMessage, "error", error.message, () => showScene(sceneIndex));
  };

  try {
    await loadPannellum();
    if (attempt !== panoramaAttempt) return;
    const nearby = (item.nearby_scenes ?? []).filter(near =>
      scenes.some(candidate => candidate.scene_id === near.scene_id)
    );
    // Pannellum expects front, right, back, left, up, down.
    const faces = ["f", "r", "b", "l", "u", "d"].map(face => assetUrl(item.cubemap[face]));
    panorama = window.pannellum.viewer(elements.panorama, {
      type: "cubemap",
      cubeMap: faces,
      autoLoad: true,
      showFullscreenCtrl: true,
      showOrientationCtrl: false,
      hotSpots: nearby.map((near, i) => ({
        pitch: -18,
        yaw: -130 + i * 70,
        type: "info",
        text: `Nearby scene · ${near.distance_m.toFixed(1)} m`,
        clickHandlerFunc: () => showScene(scenes.findIndex(s => s.scene_id === near.scene_id)),
      })),
    });
    panorama.on("load", async () => {
      if (attempt !== panoramaAttempt) return;
      clearTimeout(panoramaTimeout);
      viewportStatus(elements.panoramaMessage, "ready");
      try {
        annotationModule ||= await import("./panorama-annotations.js");
        if (attempt !== panoramaAttempt) return;
        panoramaLayer = annotationModule.createPanoramaAnnotations(elements.panorama, panorama, id => {
          selectTree(id, true);
          elements.trees.querySelector(".selected button")?.focus({preventScroll: true});
        });
        renderObservations();
        if (focusTree) focusObservation();
      } catch (error) {
        if (attempt === panoramaAttempt) status(elements.overlayStatus, error.message, true);
      }
    });
    panorama.on("error", details => {
      const message = new DOMParser().parseFromString(String(details), "text/html").body.textContent;
      fail(new Error(message || "Panorama rendering failed. Check WebGL and the cubemap assets."));
    });
    panoramaTimeout = setTimeout(() => fail(new Error("Cubemap loading timed out.")), 45000);
  } catch (error) {
    fail(error);
  }
}

function renderObservations() {
  const enabled = elements.overlayToggle.checked;
  elements.overlayLabels.disabled = elements.overlayOpacity.disabled = !enabled;
  elements.overlayOpacityValue.value = `${elements.overlayOpacity.value}%`;
  panoramaLayer?.set(sceneObservations, selectedTree?.tree_id, {
    enabled, labels: elements.overlayLabels.checked, opacity: elements.overlayOpacity.valueAsNumber / 100,
  });
}

async function refreshObservations(focusTree = false) {
  const scene = scenes[sceneIndex];
  if (!scene) return;
  const request = ++observationRequest;
  sceneObservations = emptyObservations;
  renderObservations();
  elements.overlayRetry.hidden = true;
  status(elements.overlayStatus, "Loading tree observations…");
  try {
    const data = await readJson(`/scenes/${encodeURIComponent(scene.scene_id)}/tree-observations`);
    if (request !== observationRequest) return;
    sceneObservations = data;
    updateObservationStatus();
    renderObservations();
    if (focusTree) focusObservation();
  } catch (error) {
    if (request !== observationRequest) return;
    status(elements.overlayStatus, "Tree overlays could not load.", true);
    elements.overlayRetry.hidden = false;
  }
}

function focusObservation() {
  if (!panoramaLayer || !selectedTree) return false;
  const choices = sceneObservations.observations.filter(item => item.tree_id === selectedTree.tree_id);
  choices.sort((a, b) => b.confidence.visible_support - a.confidence.visible_support);
  if (!choices.length) return false;
  const [pitch, yaw] = annotationModule.observationAngles(choices[0]);
  panorama.lookAt(pitch, yaw, panorama.getHfov(), false);
  return true;
}

function updateObservationStatus() {
  if (sceneObservations === emptyObservations) return;
  const visible = new Set(sceneObservations.observations.map(item => item.tree_id));
  const selectedIsVisible = selectedTree && visible.has(selectedTree.tree_id);
  const selectedLabel = selectedTree && `Tree ${selectedTree.tree_id.slice(-6)}`;
  const selectedObservation = sceneObservations.observations.find(item => item.tree_id === selectedTree?.tree_id);
  const evidence = selectedObservation?.confidence.mode === "mask_and_surface"
    ? "mask + E57 support" : "E57 surface support";
  status(elements.overlayStatus, selectedIsVisible ? `${selectedLabel} · ${evidence}`
    : selectedTree ? `${selectedLabel} has no supported overlay here.`
    : visible.size ? `${visible.size} ${visible.size === 1 ? "tree" : "trees"} with geometric support.`
    : "No supported tree overlays in this scene.");
}

function selectTree(id, openCloud = false) {
  const tree = treeRecords.find(item => item.tree_id === id &&
    (item.lifecycle_status || "active") === "active");
  if (!tree) return;
  const changed = selectedTree?.tree_id !== id;
  if (!changed && !openCloud) return;
  if (changed) {
    measurementPick = null;
    measurementDraft = {};
  }
  selectedTree = tree;
  if (openCloud) switchView(true);
  if (changed || openCloud) cloud?.highlight(tree);
  renderTrees();
  updateEditControls();
  renderObservations();
  updateObservationStatus();
}

function openTreePanorama() {
  switchView(false);
  if (focusObservation()) return;
  const source = selectedTree.selection?.image_prompt?.scan_index
    ?? selectedTree.associated_scan_stations?.[0];
  const index = scenes.findIndex(scene => scene.scan_index === source);
  if (index >= 0 && index !== sceneIndex) showScene(index, true);
}

async function loadScenes() {
  elements.retryScenes.hidden = true;
  status(elements.sceneStatus, "Loading scenes…");
  sceneControls.forEach(control => control.disabled = true);
  try {
    const data = await readJson("/scenes");
    if (!Array.isArray(data.scenes)) throw new Error("The scene manifest is invalid.");
    scenes = data.scenes;
    elements.scene.replaceChildren();
    elements.thumbs.replaceChildren();
    if (!scenes.length) {
      status(elements.sceneStatus, "No panorama scenes in this dataset.");
      viewportStatus(elements.panoramaMessage, "empty", "Open the point cloud to explore this dataset.");
      elements.retryScenes.hidden = false;
      return;
    }
    scenes.forEach((item, index) => {
      elements.scene.add(new Option(item.scan_name, item.scene_id));
      const button = document.createElement("button");
      button.type = "button";
      button.setAttribute("aria-label", `Open scene ${index + 1}`);
      const thumbnail = document.createElement("img");
      thumbnail.alt = "";
      thumbnail.loading = "lazy";
      thumbnail.src = assetUrl(item.cubemap.f);
      button.append(thumbnail);
      button.onclick = () => showScene(index);
      elements.thumbs.append(button);
    });
    sceneControls.forEach(control => control.disabled = false);
    await showScene(0);
  } catch (error) {
    console.error("Scene retrieval failed", error);
    status(elements.sceneStatus, error.message, true);
    viewportStatus(elements.panoramaMessage, "error", error.message, loadScenes);
    elements.retryScenes.hidden = false;
  }
}

function pickPoint(point) {
  if (measurementPick) {
    measurementDraft[measurementPick] = measurementPick === "elevation_m"
      ? point[cloud.verticalAxis] * cloud.upSign : point;
    measurementPick = null;
    renderTrees();
    elements.trees.querySelector(".measurement-panel button")?.focus({preventScroll: true});
    return;
  }
  picked = point;
  status(elements.pick, point.map((value, i) => `${"XYZ"[i]} ${value.toFixed(2)}`).join(" · ") + " m");
  elements.createTree.disabled = false;
  updateEditControls();
  updatePickBox();
}

async function loadTreeInstances() {
  try {
    const data = await readJson("/tree-instances-preview");
    treeInstances = data.instances;
    cloud?.setInstances(treeInstances);
  } catch (error) {
    console.error("Instance colors failed", error);
  }
}

async function loadCloud() {
  if (loadingCloud || cloud) return;
  loadingCloud = true;
  viewportStatus(elements.cloudMessage, "loading", "Loading point cloud…");
  let dependencyFailed = false;
  try {
    const manifest = await readJson("/point-cloud");
    const {createCloud} = await import("./point-cloud.js").catch(error => {
      dependencyFailed = true;
      throw new Error("Point-cloud dependencies could not load. Check the viewer installation.", {cause: error});
    });
    cloud = await createCloud(elements.cloud, assetUrl(manifest.asset), manifest, pickPoint, id => {
      if (!measurementPick) selectTree(id);
    });
    cloud.setInstances(treeInstances);
    viewportStatus(elements.cloudMessage, "ready");
    if (selectedTree) {
      cloud.highlight(selectedTree);
      renderTrees();
    }
  } catch (error) {
    console.error("Point cloud failed", error);
    viewportStatus(
      elements.cloudMessage, "error", error.message,
      dependencyFailed ? () => location.reload() : loadCloud,
      dependencyFailed ? "Reload viewer" : "Retry point cloud",
    );
  } finally {
    loadingCloud = false;
  }
}

function switchView(pointCloud) {
  elements.panoView.hidden = pointCloud;
  elements.cloudView.hidden = !pointCloud;
  elements.panoTab.setAttribute("aria-pressed", String(!pointCloud));
  elements.cloudTab.setAttribute("aria-pressed", String(pointCloud));
  if (pointCloud) {
    if (cloud) cloud.resize();
    else loadCloud();
  } else {
    panorama?.resize();
    focusObservation();
  }
}

function selectionBounds() {
  const radius = elements.radius.valueAsNumber;
  const height = elements.height.valueAsNumber;
  if (!cloud || !picked || !elements.treeForm.checkValidity()) return null;
  const min = picked.map(value => value - radius);
  const max = picked.map(value => value + radius);
  const {verticalAxis: axis, upSign: sign} = cloud;
  const base = picked[axis] - sign * 0.25;
  const top = base + sign * height;
  min[axis] = Math.min(base, top);
  max[axis] = Math.max(base, top);
  return {bounds_min_m: min, bounds_max_m: max};
}

function updatePickBox() {
  cloud?.showBox(selectionBounds());
}

function treeDetail(label, value, list) {
  const term = document.createElement("dt");
  term.textContent = label;
  const description = document.createElement("dd");
  description.append(value);
  list.append(term, description);
}

function presentationAgeDetails(estimate, details) {
  const height = estimate.measurement_inputs.height_lower_bound;
  const diameter = estimate.measurement_inputs.horizontal_trunk_diameter;
  const inputs = [];
  if (height) inputs.push(`${height.value_m} m height lower bound → ≈ ${Math.round(height.growth_years)} years`);
  if (diameter) {
    inputs.push(`${diameter.value_cm} cm trunk section at ${diameter.section_height_m} m → ≈ ${Math.round(diameter.growth_years)} years`);
  }
  treeDetail("Demo inputs", inputs.join(" · "), details);
  const link = document.createElement("a");
  link.href = estimate.source_url;
  link.target = "_blank";
  link.rel = "noreferrer";
  link.textContent = estimate.source_label;
  treeDetail("Growth benchmark", link, details);
  const extrapolation = estimate.outside_reference_age_range
    ? " Extrapolated beyond the study’s 11–16-year age range." : "";
  treeDetail("Demo method", `Uses the longer growth time at ${estimate.benchmark_height_m_per_year} m/year and ${estimate.benchmark_diameter_cm_per_year} cm/year when both inputs are available.${extrapolation}`, details);
}

function measurementPanel(tree, height, diameter) {
  const panel = document.createElement("details");
  panel.className = "measurement-panel";
  panel.open = Boolean(measurementPick || Object.keys(measurementDraft).length);
  const title = document.createElement("summary");
  title.textContent = "Measurement tools";
  panel.append(title);
  const controls = document.createElement("div");
  controls.className = "edit-grid";
  function action(label, handler, disabled = false) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.disabled = disabled;
    button.onclick = () => handler(button);
    controls.append(button);
  }
  function setPick(key) {
    measurementPick = key;
    switchView(true);
    renderTrees();
  }
  action("Pick base", () => setPick("base_endpoint_m"));
  action("Pick canopy", () => setPick("top_endpoint_m"));
  const revised = Boolean(measurementDraft.base_endpoint_m || measurementDraft.top_endpoint_m);
  const correctedAxis = height?.vertical_direction_sign === cloud?.upSign;
  const manualBase = measurementDraft.base_endpoint_m ||
    (correctedAxis && height?.endpoint_methods?.base?.startsWith("operator") ?
      height.base_endpoint_m : null);
  const manualTop = measurementDraft.top_endpoint_m ||
    (correctedAxis && height?.endpoint_methods?.top?.startsWith("operator") ?
      height.top_endpoint_m : null);
  const manual = document.createElement("label");
  manual.className = "measurement-check";
  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.disabled = !manualBase || !manualTop || !tree.membership;
  manual.append(checkbox, "I reviewed the complete canopy");
  action("Save endpoints", button => mutateTree(`/trees/${tree.tree_id}/measure-height`, {
    base_endpoint_m: manualBase, top_endpoint_m: manualTop, coverage_reviewed: checkbox.checked,
  }, button), !revised && checkbox.disabled);
  action("Pick section", () => setPick("elevation_m"), !height?.base_endpoint_m || !correctedAxis);
  const elevation = document.createElement("input");
  elevation.type = "number";
  elevation.step = "0.01";
  elevation.value = measurementDraft.elevation_m === undefined ? "" : measurementDraft.elevation_m.toFixed(3);
  const elevationLabel = document.createElement("label");
  elevationLabel.append("Section elevation (m, signed up)", elevation);
  action("Fit diameter", button => {
    const payload = elevation.value === "" ? {} : {elevation_m: elevation.valueAsNumber};
    mutateTree(`/trees/${tree.tree_id}/measure-diameter`, payload, button);
  }, !height?.base_endpoint_m || !correctedAxis);
  if (tree.membership) action("Find supported section", button =>
    mutateTree(`/trees/${tree.tree_id}/measure-diameter`, {search_sections: true}, button),
    !height?.base_endpoint_m || !correctedAxis);
  if (measurementPick || Object.keys(measurementDraft).length) action("Clear picks", () => {
    measurementPick = null;
    measurementDraft = {};
    renderTrees();
  });
  panel.append(controls, elevationLabel, manual);
  const help = document.createElement("p");
  help.className = "status";
  help.setAttribute("role", "status");
  const pickLabels = {base_endpoint_m: "local ground at the stem", top_endpoint_m: "visible canopy tip",
    elevation_m: "trunk at the section elevation"};
  help.textContent = measurementPick ? `Pick the ${pickLabels[measurementPick]} in the point cloud.`
    : `${manualBase ? "Base selected. " : ""}${manualTop ? "Canopy selected. " : ""}`
      + "An empty section elevation uses 1.3 m above the local base.";
  panel.append(help);
  for (const [label, result] of [["Height", height], ["Diameter", diameter]]) {
    if (!result?.unit) continue;
    const note = document.createElement("p");
    note.className = "status";
    const section = result.measurement_height_above_local_base_m;
    note.textContent = [label, section == null ? "" : `at ${section} m above local base`,
      result.reason || (label === "Height" && result.status === "lower_bound"
        ? "Canopy coverage unconfirmed" : result.method)].filter(Boolean).join(" · ");
    if (result.section_source_rows?.length) {
      const { angular_coverage_deg, rms_residual_m } = result.diagnostics;
      note.textContent += ` · ${result.section_source_rows.length} scans, ${Math.round(angular_coverage_deg)}° coverage, ${(1000 * rms_residual_m).toFixed(1)} mm residual`;
    }
    panel.append(note);
  }
  return panel;
}

function renderTrees() {
  elements.trees.replaceChildren();
  for (const tree of treeRecords.filter(item => (item.lifecycle_status || "active") === "active")) {
    const card = document.createElement("article");
    card.className = "card";
    const selected = tree.tree_id === selectedTree?.tree_id;
    card.classList.toggle("selected", selected);
    const select = document.createElement("button");
    select.type = "button";
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = tree.display_color || "#ffbf51";
    select.append(swatch, tree.tree_id);
    select.setAttribute("aria-pressed", String(selected));
    select.onclick = () => {
      selectTree(tree.tree_id, true);
      elements.trees.querySelector(".selected button")?.focus();
    };
    card.append(select);
    const list = document.createElement("dl");
    list.className = "tree-measurements";
    const height = tree.measurements?.height;
    const diameter = tree.measurements?.trunk_diameter;
    const mixedSurfaceHeight = height?.quality_flags?.includes("historical_mixed_surfaces");
    const axisNeedsReview = height?.value_m != null && (height.vertical_direction_sign == null ||
      (cloud && height.vertical_direction_sign !== cloud.upSign));
    const observedSpan = height?.observed_segment_vertical_span_m;
    const section = diameter?.measurement_height_above_local_base_m;
    const sectionText = section == null ? "" : ` at ${section} m above base`;
    const speciesName = tree.species?.scientific_name || tree.species?.name;
    const speciesStatus = tree.species?.identification_status || tree.species?.status;
    treeDetail("Species", speciesName
      ? `${speciesName} (${(speciesStatus || "unverified").replaceAll("_", " ")})`
      : "Unknown", list);
    treeDetail("Height", height?.value_m == null || axisNeedsReview
      ? (observedSpan > 0 ? `Unavailable · ${observedSpan} m observed segment span` : "Unavailable")
      : `${height.value_m} m (${height.status.replaceAll("_", " ")})`, list);
    treeDetail("Trunk diameter", diameter?.value_m == null
      ? "Unavailable" : `${diameter.value_m} m${sectionText} (${diameter.status})`, list);
    const estimate = tree.presentation_age;
    const scientificAge = tree.age?.value_years == null
      ? `Unavailable · ${(tree.age?.reason || "No applicable model").replace(/^Unavailable\s*/i, "")}`
      : `${tree.age.value_years} years (${tree.age.status.replaceAll("_", " ")})`;
    if (estimate?.value_years != null) {
      treeDetail("Demo age", `≈ ${estimate.value_years} years · unverified`, list);
    } else {
      treeDetail("Age estimate", scientificAge, list);
    }
    card.append(list);
    if (mixedSurfaceHeight || axisNeedsReview) {
      const note = document.createElement("p");
      note.className = "status";
      note.textContent = mixedSurfaceHeight
        ? "The earlier height used ground and foliage from a broad selection."
        : "The earlier height needs review under the current vertical convention.";
      card.append(note);
    }
    if (selected) {
      const details = document.createElement("dl");
      if (estimate?.value_years != null) {
        presentationAgeDetails(estimate, details);
        treeDetail("Scientific age", scientificAge, details);
      } else if (estimate?.reason) {
        treeDetail("Demo age", estimate.reason, details);
      }
      treeDetail("Scan stations", tree.associated_scan_stations?.join(", ") || "Unknown", details);
      treeDetail("Full-resolution points", String(tree.point_count), details);
      treeDetail("Validation", (tree.validation_status || "unverified").replaceAll("_", " "), details);
      if (tree.species?.common_name) treeDetail("Common name", tree.species.common_name, details);
      treeDetail("Species evidence", tree.species?.visual_evidence?.join("; ") || "No diagnostic evidence recorded", details);
      treeDetail("Measurement quality", [height?.status, diameter?.status].filter(Boolean).join("; ") || "No usable measurements", details);
      if (tree.age?.growth_model_source) {
        const source = tree.age.growth_model_source;
        const term = document.createElement("dt");
        term.textContent = "Growth model";
        const description = document.createElement("dd");
        const link = document.createElement("a");
        link.href = source.source_url;
        link.target = "_blank";
        link.rel = "noreferrer";
        link.textContent = `${source.publication_title} (${source.publication_year})`;
        description.append(link);
        details.append(term, description);
      }
      const measure = document.createElement("button");
      measure.type = "button";
      measure.textContent = "Measure height";
      measure.onclick = () => mutateTree(`/trees/${tree.tree_id}/measure-height`, {}, measure);
      card.append(details, measure);
      const speciesRow = document.createElement("div");
      speciesRow.className = "row species-editor";
      const speciesSelect = document.createElement("select");
      speciesSelect.className = "grow";
      for (const [value, label] of terrestrialTaxonomy) {
        speciesSelect.append(new Option(label, value, false, value === (speciesName || "")));
      }
      const save = document.createElement("button");
      save.type = "button";
      save.textContent = "Save species";
      save.onclick = () => saveSpecies(tree, speciesSelect, save);
      speciesRow.append(speciesSelect, save);
      card.append(speciesRow);
      card.append(measurementPanel(tree, height, diameter));
      if (tree.membership) {
        const locate = document.createElement("button");
        locate.type = "button";
        locate.textContent = "Show in panorama";
        locate.onclick = openTreePanorama;
        card.append(locate);
      }
    }
    elements.trees.append(card);
  }
}

async function loadTrees() {
  status(elements.treeListStatus, "Loading trees…");
  try {
    const data = await readJson("/trees");
    if (!Array.isArray(data.trees)) throw new Error("The tree list is invalid.");
    treeRecords = data.trees;
    const activeTrees = treeRecords.filter(item => (item.lifecycle_status || "active") === "active");
    status(elements.treeListStatus, treeRecords.length
      ? `${activeTrees.length} active ${activeTrees.length === 1 ? "tree" : "trees"}`
      : "No saved trees. Pick a point in the point cloud to create one.");
    if (!treeRecords.length) {
      const open = document.createElement("button");
      open.type = "button";
      open.textContent = "Open point cloud";
      open.onclick = () => switchView(true);
      elements.treeListStatus.append(document.createElement("br"), open);
    }
    elements.mergeSource.replaceChildren(new Option("Merge another tree…", ""));
    for (const tree of activeTrees) {
      if (tree.tree_id !== selectedTree?.tree_id) {
        elements.mergeSource.append(new Option(tree.tree_id, tree.tree_id));
      }
    }
    renderTrees();
    updateEditControls();
  } catch (error) {
    console.error("Tree retrieval failed", error);
    status(elements.treeListStatus, error.message, true);
    const retry = document.createElement("button");
    retry.type = "button";
    retry.textContent = "Reload trees";
    retry.onclick = loadTrees;
    elements.treeListStatus.append(document.createElement("br"), retry);
  }
}

async function mutateTree(path, payload, button) {
  button.disabled = true;
  const searching = payload?.search_sections;
  status(elements.treeStatus, searching ? "Checking sections across supported scans…" : "Saving tree…");
  try {
    const tree = await readJson(path, {
      method: payload === undefined ? "DELETE" : "POST",
      ...(searching ? {signal: AbortSignal.timeout(90000)} : {}),
      headers: {"Content-Type": "application/json", "X-API-Key": elements.apiKey.value},
      body: payload === undefined ? undefined : JSON.stringify(payload),
    });
    const saved = tree.created || tree;
    if (path.endsWith("/measure-height") || path.endsWith("/measure-diameter")) {
      measurementDraft = {};
      measurementPick = null;
    }
    selectedTree = saved.lifecycle_status === "removed" ? null : saved;
    await loadTrees();
    await loadTreeInstances();
    loadDatasetAnalysis();
    cloud?.highlight(selectedTree);
    refreshObservations();
    status(elements.treeStatus, `${selectedTree ? "Saved" : "Removed"} ${saved.tree_id}.`);
  } catch (error) {
    console.error("Tree request failed", error);
    status(elements.treeStatus, error.message, true);
  } finally {
    button.disabled = false;
  }
}

async function saveSpecies(tree, select, button) {
  button.disabled = true;
  status(elements.treeStatus, "Saving species assignment and recalculating age…");
  const scientificName = select.value || null;
  try {
    const saved = await readJson(`/trees/${tree.tree_id}/species`, {
      method: "PUT",
      headers: {"Content-Type": "application/json", "X-API-Key": elements.apiKey.value},
      body: JSON.stringify({
        scientific_name: scientificName,
        common_name: null,
        taxonomic_level: scientificName?.endsWith("spp.") ? "genus" : (scientificName ? "species" : "unknown"),
        identification_method: scientificName ? "manual_visual_assessment" : "unknown",
        identification_status: scientificName ? "provisional" : "unknown",
        qualitative_confidence: scientificName ? "low" : "not_applicable",
        visual_evidence: scientificName ? ["Operator-reviewed terrestrial E57 cubemap imagery"] : [],
        image_references: scientificName && scenes[sceneIndex]
          ? [`${scenes[sceneIndex].scene_id}:${elements.promptFace.value}`] : [],
        notes: scientificName ? "Editable manual assignment; field verification is still required." : null,
        verification_status: scientificName ? "unverified" : "unidentified",
        source: scientificName ? "manual" : "unknown",
      }),
    });
    selectedTree = saved;
    await loadTrees();
    loadDatasetAnalysis();
    status(elements.treeStatus, `Saved provisional species for ${tree.tree_id}.`);
  } catch (error) {
    console.error("Species assignment failed", error);
    status(elements.treeStatus, error.message, true);
  } finally {
    button.disabled = false;
  }
}

function updateEditControls() {
  const editable = Boolean(selectedTree && picked && (selectedTree.lifecycle_status || "active") === "active");
  elements.addPoints.disabled = !editable;
  elements.removePoints.disabled = !editable;
  elements.splitTree.disabled = !editable;
  elements.removeTree.disabled = !selectedTree;
  elements.mergeTree.disabled = !selectedTree || !elements.mergeSource.value;
  elements.linkPrompt.hidden = !currentPrompt || !selectedTree?.membership;
}

function brushPayload(operation) {
  return {
    operation, center_m: picked, radius_m: elements.brushRadius.valueAsNumber,
    allow_ambiguous: elements.ambiguous.checked,
  };
}

function loadPromptImage() {
  if (!scenes.length) return;
  promptImage = new Image();
  promptImage.onload = drawPrompt;
  promptImage.src = assetUrl(scenes[sceneIndex].cubemap[elements.promptFace.value]);
}

function clearImagePrompt() {
  promptPoints = [];
  promptBox = promptDrag = currentPrompt = promptPreview = null;
  elements.linkPrompt.hidden = true;
  status(elements.promptStatus, "");
  drawPrompt();
}

function drawPrompt() {
  const canvas = elements.promptCanvas;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!promptImage?.complete || !promptImage.naturalWidth) return;
  context.drawImage(promptPreview?.naturalWidth ? promptPreview : promptImage,
    0, 0, canvas.width, canvas.height);
  if (promptPreview?.naturalWidth) return;
  const sx = canvas.width / promptImage.naturalWidth;
  const sy = canvas.height / promptImage.naturalHeight;
  context.lineWidth = 3;
  for (const prompt of promptPoints) {
    context.beginPath();
    context.fillStyle = prompt.label ? "#4dff7c" : "#ff3e3e";
    context.arc(prompt.x * sx, prompt.y * sy, 6, 0, 2 * Math.PI);
    context.fill();
  }
  if (promptBox) {
    context.strokeStyle = "#ffe24a";
    context.strokeRect(promptBox[0] * sx, promptBox[1] * sy,
      (promptBox[2] - promptBox[0]) * sx, (promptBox[3] - promptBox[1]) * sy);
  }
}

function promptCoordinate(event) {
  const rect = elements.promptCanvas.getBoundingClientRect();
  return [
    (event.clientX - rect.left) / rect.width * promptImage.naturalWidth,
    (event.clientY - rect.top) / rect.height * promptImage.naturalHeight,
  ];
}

elements.promptCanvas.onpointerdown = event => {
  if (!promptImage?.naturalWidth) return;
  currentPrompt = promptPreview = null;
  updateEditControls();
  const [x, y] = promptCoordinate(event);
  if (elements.promptMode.value === "box") promptDrag = [x, y];
  else {
    promptPoints.push({x, y, label: elements.promptMode.value === "positive" ? 1 : 0});
    drawPrompt();
  }
};
elements.promptCanvas.onpointerup = event => {
  if (!promptDrag) return;
  const [x, y] = promptCoordinate(event);
  promptBox = [Math.min(x, promptDrag[0]), Math.min(y, promptDrag[1]),
    Math.max(x, promptDrag[0]), Math.max(y, promptDrag[1])];
  promptDrag = null;
  drawPrompt();
};

async function runPrompt() {
  const scene = scenes[sceneIndex];
  if (!scene) return;
  const image = promptImage;
  currentPrompt = promptPreview = null;
  updateEditControls();
  elements.runPrompt.disabled = true;
  status(elements.promptStatus, "Running SAM 2 on the original cubemap…");
  try {
    const result = await readJson("/image-prompts", {
      method: "POST",
      signal: AbortSignal.timeout(90000),
      headers: {"Content-Type": "application/json", "X-API-Key": elements.apiKey.value},
      body: JSON.stringify({
        scan_index: scene.scan_index, face: elements.promptFace.value,
        positive_points_px: promptPoints.filter(p => p.label).map(p => [p.x, p.y]),
        negative_points_px: promptPoints.filter(p => !p.label).map(p => [p.x, p.y]),
        box_px: promptBox,
      }),
    });
    if (image !== promptImage) return;
    currentPrompt = {...result, scene_id: scene.scene_id};
    promptPreview = new Image();
    promptPreview.onload = drawPrompt;
    promptPreview.src = `${api}/image-prompts/${encodeURIComponent(result.prompt_id)}/preview`;
    if (result.suggested_seed_m) {
      picked = result.suggested_seed_m;
      status(elements.pick, picked.map((value, i) => `${"XYZ"[i]} ${value.toFixed(2)}`).join(" · ") + " m");
      elements.createTree.disabled = false;
    }
    status(elements.promptStatus,
      `${result.model}: ${result.mask_pixel_count.toLocaleString()} mask pixels, ` +
      `${result.projected_full_resolution_point_count.toLocaleString()} projected E57 points. Review before saving.`);
    updateEditControls();
  } catch (error) {
    if (image === promptImage) status(elements.promptStatus, error.message, true);
  } finally {
    elements.runPrompt.disabled = false;
  }
}

async function linkPrompt() {
  const tree = selectedTree, prompt = currentPrompt;
  if (!tree || !prompt) return;
  elements.linkPrompt.disabled = true;
  status(elements.promptStatus, "Checking mask against visible E57 points…");
  try {
    const response = await readJson(`/trees/${tree.tree_id}/image-observations`, {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-API-Key": elements.apiKey.value},
      body: JSON.stringify({scene_id: prompt.scene_id, prompt_id: prompt.prompt_id}),
    });
    if (currentPrompt === prompt) status(elements.promptStatus,
      `Linked ${response.confidence.visible_support.toLocaleString()} visible returns to ${tree.tree_id}.`);
    refreshObservations();
  } catch (error) {
    if (currentPrompt === prompt) status(elements.promptStatus, error.message, true);
  } finally {
    elements.linkPrompt.disabled = false;
  }
}

elements.datasetLabel.textContent = dataset;
elements.panoTab.onclick = () => switchView(false);
elements.overlayToggle.onchange = elements.overlayLabels.onchange = renderObservations;
elements.overlayOpacity.oninput = renderObservations;
elements.overlayRetry.onclick = () => refreshObservations();
elements.cloudTab.onclick = () => switchView(true);
elements.previous.onclick = () => showScene((sceneIndex + scenes.length - 1) % scenes.length);
elements.next.onclick = () => showScene(sceneIndex + 1);
elements.scene.onchange = () => showScene(elements.scene.selectedIndex);
elements.retryScenes.onclick = loadScenes;
elements.radius.oninput = updatePickBox;
elements.height.oninput = updatePickBox;
elements.mergeSource.onchange = updateEditControls;
elements.promptFace.onchange = () => { clearImagePrompt(); loadPromptImage(); };
elements.clearPrompt.onclick = clearImagePrompt;
elements.runPrompt.onclick = runPrompt;
elements.linkPrompt.onclick = linkPrompt;
elements.addPoints.onclick = () => mutateTree(`/trees/${selectedTree.tree_id}/refine`, brushPayload("add"), elements.addPoints);
elements.removePoints.onclick = () => mutateTree(`/trees/${selectedTree.tree_id}/refine`, brushPayload("remove"), elements.removePoints);
elements.splitTree.onclick = () => mutateTree(`/trees/${selectedTree.tree_id}/split`, {
  center_m: picked, radius_m: elements.brushRadius.valueAsNumber,
}, elements.splitTree);
elements.removeTree.onclick = () => mutateTree(`/trees/${selectedTree.tree_id}`, undefined, elements.removeTree);
elements.mergeTree.onclick = () => mutateTree(`/trees/${selectedTree.tree_id}/merge`, {
  source_tree_ids: [elements.mergeSource.value],
}, elements.mergeTree);
elements.treeForm.onsubmit = event => {
  event.preventDefault();
  if (picked) mutateTree("/trees/assisted-segmentation", {
    seed_m: picked, scan_indices: currentPrompt ? [currentPrompt.scan_index] : null,
    max_height_m: elements.height.valueAsNumber, crown_radius_m: elements.radius.valueAsNumber,
    image_prompt_id: currentPrompt?.prompt_id, allow_ambiguous: elements.ambiguous.checked,
  }, elements.createTree);
};
async function loadDatasetAnalysis() {
  if (!elements.datasetSummary || !elements.datasetSummaryStatus) return;
  status(elements.datasetSummaryStatus, "Loading dataset analysis…");
  try {
    const data = await readJson("/analysis");
    const summary = data.dataset_analysis || {};
    const profile = data.profile || {};
    const stats = summary.aggregate_statistics || {};
    const speciesList = Array.isArray(summary.species_distribution) ? summary.species_distribution : [];
    const container = elements.datasetSummary;
    container.replaceChildren();

    const dl = document.createElement("dl");
    treeDetail("Profile", profile.matched ? `${profile.profile_name || profile.profile_id} (Predefined simulation)` : "Unsupported dataset (no predefined segmentation)", dl);
    treeDetail("Scans", `${summary.scan_count ?? 0} stations · ${summary.scene_count ?? 0} panorama scenes`, dl);
    treeDetail("Points", `${Number(summary.recorded_point_count ?? 0).toLocaleString()} total (${Number(summary.renderable_point_count ?? 0).toLocaleString()} preview)`, dl);
    if (summary.dimensions_m) {
      treeDetail("Dimensions", `${summary.dimensions_m.width_x_m} × ${summary.dimensions_m.depth_y_m} × ${summary.dimensions_m.height_z_m} m`, dl);
    }
    treeDetail("Trees", `${summary.active_tree_count ?? 0} segmented · ${summary.measured_height_count ?? 0} height · ${summary.measured_diameter_count ?? 0} diameter`, dl);
    if (stats.height_m?.mean != null) {
      treeDetail("Mean height", `${stats.height_m.mean} m (range ${stats.height_m.min}–${stats.height_m.max} m)`, dl);
    }
    if (stats.trunk_diameter_m?.mean != null) {
      treeDetail("Mean DBH", `${stats.trunk_diameter_m.mean} m (range ${stats.trunk_diameter_m.min}–${stats.trunk_diameter_m.max} m)`, dl);
    }
    if (stats.demo_age_years?.mean != null) {
      treeDetail("Mean demo age", `≈ ${stats.demo_age_years.mean} yrs (unverified benchmark)`, dl);
    }
    if (speciesList.length) {
      treeDetail("Species mix", speciesList.map(item => `${item.species}: ${item.count}`).join(" · "), dl);
    }
    container.append(dl);
    if (!profile.matched && profile.reason) {
      const warn = document.createElement("p");
      warn.className = "status";
      warn.textContent = profile.reason;
      container.append(warn);
    }
    container.hidden = false;
    status(elements.datasetSummaryStatus, profile.matched
      ? "Predefined simulation profile matched by SHA-256 fingerprint."
      : "Generic E57 point-cloud inspection only (no fabricated segments).");
  } catch (error) {
    status(elements.datasetSummaryStatus, error.message, true);
  }
}

loadScenes();
loadTrees();
loadTreeInstances();
loadDatasetAnalysis();
