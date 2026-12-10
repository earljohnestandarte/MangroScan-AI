"""Opt-in Chrome regression tests against the existing Site 001 E57 artifacts."""

from __future__ import annotations

import io
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.skipif(
    os.environ.get("SPATIAL_BROWSER_ACCEPTANCE") != "1",
    reason="set SPATIAL_BROWSER_ACCEPTANCE=1 to use the real Site 001 assets and Chrome",
)

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "outputs/spatial/site-001"
ARTIFACTS = ROOT / "outputs/spatial-validation"
API = "/api/v1/spatial/datasets/site-001"
PREVIEW = "/outputs/spatial/site-001/"
TREE = "tree-d87053195982"
ACTUAL_TREES = ["tree-a14e2c5a0fd7", "tree-ed8f95b5e1c3", "tree-a3f4daa7d84d"]
KEY = "spatial-browser-test-key"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    if not (SITE / "trees.json").is_file():
        pytest.fail(f"Existing Site 001 assets are required at {SITE}")
    temporary = tmp_path_factory.mktemp("spatial-browser")
    site = temporary / "spatial/site-001"
    site.mkdir(parents=True)
    # Tree writes happen only in the test copy. Share the large read-only assets.
    for file in SITE.glob("*-manifest.json"):
        shutil.copy2(file, site / file.name)
    shutil.copy2(SITE / "trees.json", site / "trees.json")
    assets = [SITE / "point-cloud-preview.ply", *SITE.glob("cubemaps/*.jpg")]
    assets.extend(SITE.glob("scan-cache/*.npz"))
    assets.extend(SITE.glob("tree-memberships/*.npz"))
    assets.extend(SITE.glob("segmentation-prompts/*"))
    for asset in assets:
        target = site / asset.relative_to(SITE)
        target.parent.mkdir(exist_ok=True)
        try:
            os.link(asset, target)
        except OSError:
            shutil.copy2(asset, target)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS / "server.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=ROOT,
            env={
                **os.environ,
                "API_KEYS": KEY,
                "MODEL_WARMUP": "false",
                "OUTPUT_DIR": str(temporary / "output"),
                "SPATIAL_OUTPUT_DIR": str(site.parent),
            },
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    if httpx.get(origin + "/spatial", timeout=1).status_code == 200:
                        break
                except httpx.RequestError:
                    pass
                time.sleep(0.25)
            else:
                pytest.fail(f"Uvicorn failed to start. See {ARTIFACTS / 'server.log'}")
            yield origin
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@pytest.fixture(scope="module")
def chromium():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel=os.environ.get("SPATIAL_BROWSER_CHANNEL", "chrome"),
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        yield browser
        browser.close()


def pixels(locator):
    return np.asarray(Image.open(io.BytesIO(locator.screenshot())).convert("RGB"))


def changed(before, after):
    return np.mean(np.max(np.abs(before.astype(float) - after), axis=2) > 25)


def drag(page, canvas, dx, dy):
    box = canvas.bounding_box()
    assert box and box["width"] > 200 and box["height"] > 200
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=6)
    page.mouse.up()


def test_calibrated_tree_selection_across_views(chromium, server):
    from playwright.sync_api import expect

    page = chromium.new_page(viewport={"width": 1400, "height": 960})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    tree_id = ACTUAL_TREES[1]
    target = page.locator(f'.panorama-tree-label[data-tree-id="{tree_id}"]')
    overlay = page.locator(".panorama-annotations")
    source = server + API + "/scenes/scan-00/tree-observations"
    try:
        with page.expect_response(source) as request:
            page.goto(server + "/spatial")
        initial = request.value.json()
        observation = next(item for item in initial["observations"] if item["tree_id"] == tree_id)
        assert observation["confidence"]["mode"] == "mask_and_surface"
        assert observation["confidence"]["occluded_returns"] > 0
        assert observation["provenance"]["reference_scan_indices"] == [0]
        expect(target).to_be_visible()
        page.screenshot(path=ARTIFACTS / "association-panorama.png")

        # Look at a known occupied JPEG cell with the matching Pannellum ray.
        # Compare the composited pixel against its raw JPEG and instance color.
        anchor_u, anchor_v = observation["anchor_px"]
        cell = initial["method"]["depth_cell_px"]
        u, v = ((np.floor(np.array([anchor_u, anchor_v]) / cell) + 0.5) * cell).tolist()
        direction = np.array([(u - 1024) / 1024, (1024 - v) / 1024, 1])
        pitch = np.degrees(np.arctan2(direction[1], np.hypot(direction[0], 1)))
        yaw = np.degrees(np.arctan2(direction[0], 1))
        page.get_by_label("Labels", exact=True).uncheck()
        page.evaluate("([p, y]) => panorama.lookAt(p, y, 80, false)", [pitch, yaw])
        viewport = page.locator("#panorama")
        box = viewport.bounding_box()
        assert box
        center = (round(box["height"] / 2), round(box["width"] / 2))
        page.locator("#overlayOpacity").fill("100")
        expect(page.locator("#overlayOpacityValue")).to_have_text("100%")
        assert np.max(np.abs(pixels(viewport)[center].astype(int) - [215, 244, 91])) <= 4
        page.get_by_label("Tree overlays").uncheck()
        expect(overlay).to_be_hidden()
        assert not target.is_visible()
        with Image.open(SITE / observation["provenance"]["image"]) as image:
            raw = np.array(image.crop((int(u) - 2, int(v) - 2, int(u) + 3, int(v) + 3))).mean(
                axis=(0, 1)
            )
        assert np.abs(pixels(viewport)[center].astype(int) - raw).mean() < 25
        page.get_by_label("Tree overlays").check()
        page.locator("#overlayOpacity").fill("58")
        # Select the colored mask itself while labels are off.
        viewport.click(position={"x": center[1], "y": center[0]})
        expect(page.locator("#cloudMessage")).to_have_attribute("data-state", "ready")
        expect(page.locator(".card.selected")).to_contain_text(tree_id)
        page.screenshot(path=ARTIFACTS / "association-point-cloud.png")

        page.get_by_role("button", name="Show in panorama").click()
        page.get_by_label("Labels", exact=True).check()
        expect(target).to_have_attribute("aria-pressed", "true")
        expect(target).to_be_visible()
        page.locator("#cloudTab").click()
        cloud = page.locator("#cloud canvas")
        blue = np.argwhere(np.all(pixels(cloud) == [87, 199, 255], axis=2))
        assert len(blue)
        y, x = blue[len(blue) // 2]
        cloud.click(position={"x": int(x), "y": int(y)})
        tree_id = ACTUAL_TREES[0]
        target = page.locator(f'.panorama-tree-label[data-tree-id="{tree_id}"]')
        expect(page.locator(".card.selected")).to_contain_text(tree_id)
        page.get_by_role("button", name="Show in panorama").click()
        expect(target).to_have_attribute("aria-pressed", "true")
        original = next(item for item in initial["observations"] if item["tree_id"] == tree_id)

        link_path = f"{server}{API}/trees/{tree_id}/image-observations"
        body = {"scene_id": "scan-07", "prompt_id": "prompt-b882b8ded37e"}
        assert page.request.post(link_path, data=body).status == 401
        mismatch = page.request.post(
            link_path.replace(tree_id, ACTUAL_TREES[1]), data=body, headers={"X-API-Key": KEY}
        )
        assert mismatch.status == 409
        linked = page.request.post(link_path, data=body, headers={"X-API-Key": KEY})
        assert linked.ok, linked.text()
        with page.expect_response("**/scan-07/tree-observations") as request:
            page.locator("#scene").select_option("scan-07")
        alternate = request.value.json()
        side = next(
            item
            for item in alternate["observations"]
            if item["tree_id"] == tree_id and item["face"] == "l"
        )
        assert side["confidence"]["cross_station_returns"] > 25
        assert side["confidence"]["direct_returns"] == 0
        assert side["confidence"]["mode"] == "mask_and_surface"
        assert side["provenance"]["prompt_id"] == body["prompt_id"]
        assert (
            side["provenance"]["membership"]["sha256"]
            == original["provenance"]["membership"]["sha256"]
        )
        assert side["provenance"]["reference_scan_indices"] == [0]
        expect(page.locator("#panoramaMessage")).to_have_attribute("data-state", "ready")
        page.get_by_role("button", name="Show in panorama").click()
        expect(target.and_(page.locator(":visible")).first).to_have_attribute(
            "aria-pressed", "true"
        )
        visible_ids = page.locator(".panorama-tree-label:visible").evaluate_all(
            "labels => labels.map(label => label.dataset.treeId)"
        )
        assert len(visible_ids) == len(set(visible_ids))
        page.screenshot(path=ARTIFACTS / "association-second-station.png")
        # Left faces exchange the forward and horizontal axes. Verify a known
        # supported pixel against the real viewer after this cube-face change.
        u, v = ((np.floor(np.array(side["anchor_px"]) / cell) + 0.5) * cell).tolist()
        z, y = (u - 1024) / 1024, (1024 - v) / 1024
        pitch = np.degrees(np.arctan2(y, np.hypot(-1, z)))
        yaw = np.degrees(np.arctan2(-1, z))
        page.get_by_label("Labels", exact=True).uncheck()
        page.locator("#overlayOpacity").fill("100")
        page.evaluate("([p, y]) => panorama.lookAt(p, y, 75, false)", [pitch, yaw])
        assert np.max(np.abs(pixels(viewport)[center].astype(int) - [87, 199, 255])) <= 4
        page.get_by_label("Labels", exact=True).check()
        page.locator("#overlayOpacity").fill("58")

        with page.expect_response("**/scan-02/tree-observations"):
            page.locator("#scene").select_option("scan-02")
        expect(page.locator("#overlayStatus")).to_contain_text("has no supported overlay here")
        expect(target).to_have_count(0)
        assert not page.request.get(f"{server}{API}/scenes/invalid/tree-observations").ok
        page.reload()
        expect(page.get_by_role("button", name=tree_id, exact=True)).to_be_visible()
        # The initial camera can hide this label when another supported label overlaps it.
        expect(target).to_be_attached()
        page.set_viewport_size({"width": 375, "height": 812})
        expect(page.get_by_label("Tree overlays")).to_be_in_viewport()
        page.screenshot(path=ARTIFACTS / "association-mobile.png")
        assert not errors
    finally:
        page.close()


def test_metric_measurement_viewer(chromium, server):
    from playwright.sync_api import expect

    page = chromium.new_page(viewport={"width": 1400, "height": 960})
    tree_id = ACTUAL_TREES[0]
    try:
        with page.expect_response(server + API + "/trees") as trees_request:
            page.goto(server + "/spatial")
        active = [
            tree for tree in trees_request.value.json()["trees"]
            if tree.get("lifecycle_status", "active") == "active"
        ]
        cards = page.locator("#trees .card")
        expect(cards).to_have_count(len(active))
        expect(page.locator("#trees .card.selected")).to_have_count(0)
        presentations = [
            tree["presentation_age"] for tree in active
            if tree["presentation_age"]["value_years"] is not None
        ]
        assert len(presentations) == 18
        assert sum(len(item["measurement_inputs"]) == 2 for item in presentations) == 5
        expect(cards.get_by_text("Demo age", exact=True)).to_have_count(18)
        assigned_id = "tree-5b24950107ce"
        assigned_card = cards.filter(has_text=assigned_id)
        expect(assigned_card).to_contain_text("Avicennia spp. (provisional)")
        expect(assigned_card).to_contain_text("≈ 6 years · unverified")
        page.get_by_role("button", name=assigned_id, exact=True).click()
        expect(page.locator("#cloudMessage")).to_have_attribute("data-state", "ready")
        assigned_card = page.locator(".card.selected")
        expect(assigned_card).to_contain_text("missing applicable growth model")
        benchmark = assigned_card.get_by_role("link", name="Alam and Siddiqi (2012), Table 2")
        expect(benchmark).to_have_attribute(
            "href", "https://bjfsbd.org/wp-content/uploads/2023/08/vol.32-1-article-8-sp.pdf#page=5"
        )
        page.locator("#apiKey").fill(KEY)
        assigned_card.locator(".species-editor select").select_option("Sonneratia spp.")
        with page.expect_response("**/species") as corrected:
            assigned_card.get_by_role("button", name="Save species").click()
        assert corrected.value.ok, corrected.value.text()
        correction = corrected.value.json()
        assert correction["species"]["scientific_name"] == "Sonneratia spp."
        assert correction["age"]["status"] == "unavailable_due_to_missing_applicable_growth_model"
        page.reload()
        page.get_by_role("button", name=assigned_id, exact=True).click()
        expect(page.locator("#cloudMessage")).to_have_attribute("data-state", "ready")
        assigned_card = page.locator(".card.selected")
        expect(assigned_card).to_contain_text("Sonneratia spp. (provisional)")
        page.locator("#apiKey").fill(KEY)
        assigned_card.locator(".species-editor select").select_option("Avicennia spp.")
        with page.expect_response("**/species") as restored:
            assigned_card.get_by_role("button", name="Save species").click()
        assert restored.value.ok, restored.value.text()
        assert restored.value.json()["species"]["scientific_name"] == "Avicennia spp."
        expect(page.locator("#treeStatus")).to_contain_text("Saved provisional species")
        expect(page.locator("#cloudMessage")).to_have_attribute("data-state", "ready")
        expect(page.locator(".card.selected")).to_contain_text("Avicennia spp. (provisional)")
        page.screenshot(path=ARTIFACTS / "species-age-viewer.png")
        blue_card = cards.filter(has_text=tree_id)
        expect(blue_card).to_contain_text("3.428 m (lower bound)")
        expect(blue_card).to_contain_text("0.119 m at 2.03 m above base (experimental)")
        expect(blue_card).to_contain_text("≈ 13 years · unverified")
        blue_card.scroll_into_view_if_needed()
        expect(blue_card).to_be_in_viewport(ratio=1)
        expect(page.locator("#panoramaMessage")).to_have_attribute("data-state", "ready")
        page.screenshot(path=ARTIFACTS / "tree-measurement-overview.png")
        page.set_viewport_size({"width": 375, "height": 812})
        blue_card.scroll_into_view_if_needed()
        expect(blue_card).to_be_in_viewport()
        assert blue_card.bounding_box()["width"] <= 375
        page.set_viewport_size({"width": 1400, "height": 960})
        page.get_by_role("button", name=tree_id, exact=True).click()
        expect(page.locator("#cloudMessage")).to_have_attribute("data-state", "ready")
        card = page.locator(".card.selected")
        expect(card).to_contain_text("3.428 m height lower bound")
        expect(card).to_contain_text("11.9 cm trunk section at 2.03 m")
        card.evaluate("(card) => card.scrollIntoView({block: 'start'})")
        page.screenshot(path=ARTIFACTS / "presentation-age-viewer.png")
        demo = page.request.get(server + API + "/export").json()["trees"]
        exported_tree = next(item for item in demo if item["tree_id"] == tree_id)
        assert exported_tree["presentation_age"]["value_years"] == 13
        assert exported_tree["age"]["value_years"] is None
        expect(page.locator(".metric-label").filter(has_text="Height")).to_contain_text(
            "Height 3.428 m (lower bound)"
        )
        page.screenshot(path=ARTIFACTS / "metric-height-viewer.png")
        card = page.locator(".card.selected")
        card.get_by_text("Measurement tools", exact=True).click()
        cloud = page.locator("#cloud canvas")
        page.locator("#apiKey").fill(KEY)
        with page.expect_response("**/measure-diameter", timeout=60_000) as saved:
            card.get_by_role("button", name="Find supported section").click()
        assert saved.value.ok, saved.value.text()
        supported = saved.value.json()["measurements"]["trunk_diameter"]
        assert supported["value_m"] == pytest.approx(0.119, abs=0.002)
        assert supported["measurement_height_above_local_base_m"] == pytest.approx(2.03)
        assert supported["diagnostics"]["angular_coverage_deg"] > 310
        assert len(supported["section_source_rows"]) >= 5
        expect(page.locator(".metric-label").filter(has_text="Diameter")).to_contain_text(
            f"Diameter {supported['value_m']} m at 2.03 m"
        )
        page.screenshot(path=ARTIFACTS / "metric-diameter-viewer.png")
        expect(page.locator("#treeStatus")).to_contain_text("Saved")
        card.get_by_text("Measurement tools", exact=True).click()
        section = card.get_by_label("Section elevation (m, signed up)")
        card.get_by_role("button", name="Pick section").click()
        expect(card).to_contain_text("Pick the trunk")
        blue = np.argwhere(np.all(pixels(cloud) == [87, 199, 255], axis=2))
        y, x = blue[len(blue) // 2]
        cloud.click(position={"x": int(x), "y": int(y)})
        expect(section).not_to_have_value("")
        section.fill("-0.257")
        page.locator("#apiKey").fill(KEY)
        with page.expect_response("**/measure-diameter") as saved:
            card.get_by_role("button", name="Fit diameter").click()
        assert saved.value.ok, saved.value.text()
        diameter = saved.value.json()["measurements"]["trunk_diameter"]
        assert diameter["measurement_elevation_m"] == pytest.approx(-0.257)
        assert diameter["protocol"] == "horizontal_trunk_diameter_at_recorded_elevation"
        assert diameter["status"] == "unavailable"
        expect(page.locator("#treeStatus")).to_contain_text("Saved")
        card.get_by_text("Measurement tools", exact=True).click()
        card.get_by_role("button", name="Pick canopy").click()
        expect(card).to_contain_text("Pick the visible canopy tip")
        # Use a colored point in the upper stem, away from the near-ground patches.
        y, x = blue[len(blue) // 5]
        cloud.click(position={"x": int(x), "y": int(y)})
        expect(card).to_contain_text("Canopy selected")
        with page.expect_response("**/measure-height") as saved:
            card.get_by_role("button", name="Save endpoints").click()
        assert saved.value.ok, saved.value.text()
        height = saved.value.json()["measurements"]["height"]
        assert height["status"] == "lower_bound"
        assert height["endpoint_cache_rows"]["top"]["scan_index"] == 0
        assert height["endpoint_cache_rows"]["base"]["point_index"] == 96077
        expect(page.locator("#treeStatus")).to_contain_text("Saved")
        page.reload()
        page.get_by_role("button", name=tree_id, exact=True).click()
        expect(page.locator(".metric-label").filter(has_text="Height")).to_contain_text(
            f"Height {height['value_m']} m"
        )
    finally:
        page.close()


def test_site_001_renders_and_saves(chromium, server):
    from playwright.sync_api import expect

    page = chromium.new_page(viewport={"width": 1400, "height": 960})
    exceptions, failures, console, responses = [], [], [], {}
    page.on("pageerror", lambda error: exceptions.append(str(error)))
    page.on("requestfailed", lambda request: failures.append((request.url, request.failure)))
    page.on("console", lambda message: console.append((message.type, message.text)))
    page.on("response", lambda response: responses.update({response.url: response.status}))
    try:
        with (
            page.expect_response(server + API + "/scenes") as scenes_request,
            page.expect_response(server + API + "/trees") as trees_request,
        ):
            assert page.goto(server + "/spatial?dataset=site-001").ok
        scenes_response = scenes_request.value
        assert scenes_response.ok and trees_request.value.ok
        scenes = scenes_response.json()["scenes"]
        assert len(scenes) == 14
        assert any(tree["tree_id"] == TREE for tree in trees_request.value.json()["trees"])
        assert all(
            any(tree["tree_id"] == tree_id for tree in trees_request.value.json()["trees"])
            for tree_id in ACTUAL_TREES
        )
        expect(page.locator("#scene option")).to_have_count(14)
        expect(page.locator("#panoramaMessage")).to_have_attribute("data-state", "ready")
        page.get_by_label("Tree overlays").uncheck()
        canvas = page.locator("#panorama .pnlm-render-container canvas")
        first = pixels(canvas)
        assert first.std() > 35
        page.screenshot(path=ARTIFACTS / "panorama.png")
        for face in scenes[0]["pannellum_order"]:
            assert responses[server + PREVIEW + face] == 200
        # Check the rendered face centers against the source JPEG pixels.
        for face, (pitch, yaw) in zip(
            "frblud", [(0, 0), (0, 90), (0, 180), (0, -90), (90, 0), (-90, 0)], strict=True
        ):
            page.evaluate("([pitch, yaw]) => panorama.lookAt(pitch, yaw, 90, false)", [pitch, yaw])
            rendered = pixels(canvas)
            cy, cx = np.array(rendered.shape[:2]) // 2
            sample = rendered[cy - 12 : cy + 12, cx - 12 : cx + 12].mean(axis=(0, 1))
            with Image.open(SITE / scenes[0]["cubemap"][face]) as image:
                reference = np.asarray(image.crop((1000, 1000, 1048, 1048))).mean(axis=(0, 1))
            assert np.abs(sample - reference).mean() < 24, (face, sample, reference)
        page.evaluate("panorama.lookAt(0, 0, 100, false)")

        drag(page, canvas, 180, 0)
        horizontal = pixels(canvas)
        assert changed(first, horizontal) > 0.25
        drag(page, canvas, 0, 125)
        vertical = pixels(canvas)
        assert changed(horizontal, vertical) > 0.25
        page.locator(".pnlm-zoom-in").click()
        page.wait_for_timeout(350)  # Pannellum animates the zoom over 300 ms.
        assert changed(vertical, pixels(canvas)) > 0.15
        page.locator("#next").click()
        expect(page.locator("#scene")).to_have_value(scenes[1]["scene_id"])
        expect(page.locator("#panoramaMessage")).to_have_attribute("data-state", "ready")
        assert changed(first, pixels(canvas)) > 0.35
        page.locator("#previous").click()
        expect(page.locator("#scene")).to_have_value(scenes[0]["scene_id"])
        expect(page.locator("#panoramaMessage")).to_have_attribute("data-state", "ready")

        with (
            page.expect_response(server + API + "/point-cloud") as manifest_request,
            page.expect_response(server + PREVIEW + "point-cloud-preview.ply") as ply_request,
        ):
            page.locator("#cloudTab").click()
        manifest = manifest_request.value.json()
        assert manifest["point_count"] == 472_803 and manifest["vertical_direction_sign"] == 1
        assert ply_request.value.ok
        assert ply_request.value.headers["content-type"] == "application/octet-stream"
        assert ply_request.value.body().startswith(b"ply\nformat binary_little_endian")
        expect(page.locator("#cloudMessage")).to_have_attribute("data-state", "ready")
        cloud = page.locator("#cloud canvas")
        initial = pixels(cloud)
        populated = np.any(initial != initial[0, 0], axis=2)
        assert populated.sum() > 20_000
        assert len(np.unique(initial[populated], axis=0)) > 1000
        for color in ([87, 199, 255], [215, 244, 91], [199, 125, 255]):
            assert np.all(initial == color, axis=2).sum() > 10
        page.screenshot(path=ARTIFACTS / "segmented-instances.png")
        page.screenshot(path=ARTIFACTS / "point-cloud.png")
        drag(page, cloud, 75, 25)
        assert changed(initial, pixels(cloud)) > 0.03

        page.get_by_role("button", name=TREE, exact=True).click()
        card = page.locator(".card.selected")
        expect(card).not_to_contain_text("4.119 m")
        expect(card).to_contain_text("Unknown")
        expect(card).to_contain_text("Unavailable · due to uncertain species identification")
        expect(card).to_contain_text("16915")
        expect(card).to_contain_text("manually segmented unverified")
        expect(card).to_contain_text("Available cubemap views do not show diagnostic roots")
        expect(card).to_contain_text("The earlier height")
        highlighted = pixels(cloud)
        amber = np.all(highlighted == [255, 191, 81], axis=2)
        assert amber.sum() > 400
        page.screenshot(path=ARTIFACTS / "highlighted-tree.png")
        card.screenshot(path=ARTIFACTS / "tree-measurement.png")

        page.locator("#panoTab").click()
        page.set_viewport_size({"width": 375, "height": 780})
        expect(canvas).to_be_visible()
        assert canvas.bounding_box()["width"] <= 375
        page.screenshot(path=ARTIFACTS / "panorama-mobile.png")
        page.set_viewport_size({"width": 1400, "height": 960})
        page.locator("#cloudTab").click()
        expect(cloud).to_be_visible()
        assert cloud.bounding_box()["width"] == 1070
        # Each actual proposal is independently selectable and editable.
        for tree_id in ACTUAL_TREES:
            page.get_by_role("button", name=tree_id, exact=True).click()
            expect(page.locator(".card.selected")).to_contain_text(
                "assisted segmentation unverified"
            )
        page.get_by_role("button", name=ACTUAL_TREES[0], exact=True).click()
        selected_pixels = pixels(cloud)
        blue = np.all(selected_pixels == [87, 199, 255], axis=2)
        assert blue.sum() > 20
        y, x = np.argwhere(blue)[int(blue.sum()) // 2]
        cloud.click(position={"x": int(x), "y": int(y)})
        expect(page.locator("#pick")).to_contain_text(" m")
        page.locator("#brushRadius").fill("0.25")
        page.locator("#apiKey").fill("invalid-key")
        with page.expect_response(lambda r: r.url.endswith("/refine") and r.status == 401):
            page.locator("#removePoints").click()
        expect(page.locator("#treeStatus")).to_contain_text("Enter a valid API key")
        page.locator("#apiKey").fill(KEY)
        with page.expect_response(
            lambda r: r.url.endswith("/refine") and r.request.method == "POST"
        ) as saved:
            page.locator("#removePoints").click()
        assert saved.value.ok, saved.value.text()
        edited_tree = saved.value.json()
        assert edited_tree["point_count"] < 1160
        expect(page.locator("#treeStatus")).to_contain_text("Saved")
        page.screenshot(path=ARTIFACTS / "segmentation-edit.png")
        page.reload()
        expect(page.get_by_role("button", name=edited_tree["tree_id"], exact=True)).to_be_visible()
        expect(page.get_by_role("button", name=TREE, exact=True)).to_be_visible()
        expect(page.locator("#panoramaMessage")).to_have_attribute("data-state", "ready")
        unexpected_failures = [
            (url, error) for url, error in failures
            if not (url.endswith("/tree-observations") and error == "net::ERR_ABORTED")
        ]
        assert not exceptions and not unexpected_failures
        assert all(url.startswith(server) for url in responses)
        assert not [
            message
            for level, message in console
            if level == "error" and "401" not in message and "Tree request failed" not in message
        ]
    finally:
        (ARTIFACTS / "browser-log.json").write_text(
            json.dumps(
                dict(
                    exceptions=exceptions, failures=failures, console=console, responses=responses
                ),
                indent=2,
            ),
            encoding="utf-8",
        )
        page.close()


def test_spatial_assets_and_visible_errors(chromium, server):
    from playwright.sync_api import expect

    page = chromium.new_page()
    try:
        scenes = page.request.get(server + API + "/scenes").json()["scenes"]
        for face in {face for scene in scenes for face in scene["pannellum_order"]}:
            result = page.request.get(server + PREVIEW + face, headers={"Range": "bytes=0-2"})
            assert result.status == 206 and result.headers["content-type"] == "image/jpeg"
            assert result.body() == b"\xff\xd8\xff"
        for forbidden in ("source.e57", "scan-cache/scan-00.npz"):
            assert page.request.get(server + PREVIEW + forbidden).status == 404
        # The browser normalizes the traversal before sending the request. The
        # resulting target may be rejected by dataset authentication or the asset allowlist.
        assert page.request.get(server + PREVIEW + "%2e%2e/.env").status in {401, 404}

        exceptions = []
        page.on("pageerror", lambda error: exceptions.append(str(error)))
        missing_face = "**/cubemaps/scan-00-u.jpg"
        page.route(missing_face, lambda route: route.fulfill(status=404))
        page.goto(server + "/spatial")
        expect(page.locator("#panoramaMessage")).to_have_attribute("data-state", "error")
        expect(page.locator("#panoramaMessage")).to_contain_text("scan-00-u.jpg")
        page.screenshot(path=ARTIFACTS / "missing-cubemap.png")
        page.unroute(missing_face)
        page.get_by_role("button", name="Retry panorama").click()
        expect(page.locator("#panoramaMessage")).to_have_attribute("data-state", "ready")

        missing_cloud = "**/point-cloud-preview.ply"
        page.route(missing_cloud, lambda route: route.fulfill(status=404))
        page.locator("#cloudTab").click()
        expect(page.locator("#cloudMessage")).to_contain_text("HTTP 404")
        page.unroute(missing_cloud)
        page.get_by_role("button", name="Retry point cloud").click()
        expect(page.locator("#cloudMessage")).to_have_attribute("data-state", "ready")

        page.goto(server + "/spatial?dataset=nonexistent")
        expect(page.locator("#sceneStatus")).to_contain_text("Enter a valid API key")
        page.set_extra_http_headers({"X-API-Key": KEY})
        page.reload()
        expect(page.locator("#sceneStatus")).to_contain_text("Check the dataset ID")
        expect(page.locator("#retryScenes")).to_be_visible()
        page.set_extra_http_headers({})

        asset = "**/vendor/pannellum.js"
        page.route(asset, lambda route: route.abort())
        page.goto(server + "/spatial")
        expect(page.locator("#panoramaMessage")).to_contain_text("Pannellum could not load")
        expect(page.get_by_role("button", name=TREE, exact=True)).to_be_visible()
        page.unroute(asset)
        page.get_by_role("button", name="Retry panorama").click()
        expect(page.locator("#panoramaMessage")).to_have_attribute("data-state", "ready")

        # Simulate unavailable WebGL after the panorama has already initialized.
        page.evaluate("""() => {
            const getContext = HTMLCanvasElement.prototype.getContext;
            HTMLCanvasElement.prototype.getContext = function(type, ...args) {
                return type.startsWith('webgl') ? null : getContext.call(this, type, ...args);
            };
        }""")
        page.locator("#cloudTab").click()
        expect(page.locator("#cloudMessage")).to_contain_text("WebGL could not start")
        expect(page.get_by_role("button", name="Retry point cloud")).to_be_visible()
        assert not exceptions
    finally:
        page.close()
