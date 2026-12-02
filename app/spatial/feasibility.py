"""Run an unscaled, cross-capture sparse experiment under an explicit projection hypothesis."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from app.spatial.dng import digest


def rotation(yaw, pitch):
    """Camera-to-panorama rotation for right/down/forward camera axes."""
    y, p = np.deg2rad([yaw, -pitch])
    cy, sy, cp, sp = math.cos(y), math.sin(y), math.cos(p), math.sin(p)
    return np.array([[cy, -sy * sp, sy * cp], [0, cp, sp], [-sy, -cy * sp, cy * cp]])


def render(image, yaw, pitch, size, fov, period, vertical_fov, band):
    height, width = image.shape[:2]
    focal = size / (2 * math.tan(math.radians(fov / 2)))
    axis = (np.arange(size, dtype=np.float32) + 0.5 - size / 2) / focal
    x, y = np.meshgrid(axis, axis)
    basis = rotation(yaw, pitch)
    rx, ry, rz = basis @ np.stack((x.ravel(), y.ravel(), np.ones(size**2)))
    u = ((np.arctan2(rx, rz) / (2 * np.pi) + 0.5) * period - 0.5) % period
    v = (0.5 + np.arctan2(ry, np.hypot(rx, rz)) / np.deg2rad(vertical_fov)) * height - 0.5
    valid = (v >= band[0] * height + 1) & (v < band[1] * height - 1)
    coords = [a.reshape(size, size).astype(np.float32) for a in (u, v)]
    pixels = cv2.remap(image[:, :period], *coords, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    mask = valid.reshape(size, size).astype(np.uint8) * 255
    pixels[mask == 0] = 0
    return pixels, mask, focal, basis


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare(args):
    inputs = json.loads(args.manifest.read_text(encoding="utf-8"))
    angles = [(yaw, 0) for yaw in range(0, 360, 90 if args.layout == "cube" else 60)]
    if args.layout == "cube":
        angles.extend([(0, 90), (0, -90)])
    elif args.poles:
        angles.extend((yaw, pitch) for pitch in (-35, 35) for yaw in (0, 120, 240))
    views, diagnostics, seen = [], [], set()
    for source in inputs["sources"]:
        if args.sources and source["file"] not in args.sources:
            continue
        if not source["views"] or source["station_id"] in seen:
            continue
        seen.add(source["station_id"])
        view = source["views"][0]
        path = args.manifest.parent / view["file"]
        if digest(path) != view["sha256"]:
            raise ValueError(f"RGB checksum mismatch for {source['file']}")
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Invalid source raster {source['file']}")
        height, width = image.shape[:2]
        if args.overlap_raw >= source["raw_dimensions"][0]:
            raise ValueError("Overlap must leave a positive wrap period")
        overlap = round(width * args.overlap_raw / source["raw_dimensions"][0])
        period = width - overlap
        # Quantify seam and vertical bands without changing the source raster.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lo, hi = (round(height * fraction) for fraction in args.band)
        edge = gray[lo:hi]
        profile = []
        for raw_cols in range(560, 881, 20):
            k = max(2, round(width * raw_cols / source["raw_dimensions"][0]))
            r = float(np.corrcoef(edge[:, :k].ravel(), edge[:, -k:].ravel())[0, 1])
            profile.append([raw_cols, r if np.isfinite(r) else None])
        diagnostics.append({
            "source": source["file"], "overlap_correlation": profile,
            "horizontal_texture_row_bins": [
                float(np.abs(np.diff(part, axis=1)).mean())
                for part in np.array_split(gray, 40)
            ],
        })
        for index, (yaw, pitch) in enumerate(angles):
            pixels, mask, focal, basis = render(
                image, yaw, pitch, args.size, args.fov, period, args.vertical_fov, args.band,
            )
            name = f"slot{index:02d}/{Path(source['file']).stem}.png"
            if any(char.isspace() for char in name):
                raise ValueError("COLMAP pair names must not contain whitespace")
            color_path = args.output / "images" / name
            mask_path = args.output / "masks" / (name + ".png")
            for target in (color_path, mask_path):
                target.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(color_path), pixels) or not cv2.imwrite(str(mask_path), mask):
                raise OSError(f"Failed to write {name}")
            views.append({
                "name": name, "mask": f"masks/{name}.png",
                "image_sha256": digest(color_path), "mask_sha256": digest(mask_path),
                "source": source["file"], "source_sha256": source["sha256"],
                "source_rgb_sha256": view["sha256"], "station_id": source["station_id"],
                "camera_center_in_rig": [0, 0, 0], "source_size": [width, height],
                "period_pixels": period, "size": args.size, "focal_pixels": focal,
                "yaw_deg": yaw, "pitch_deg": pitch, "rig_from_camera_rotation": basis.tolist(),
                "valid_fraction": float(np.count_nonzero(mask) / mask.size),
            })
    if len(seen) < 2:
        raise ValueError("Experiment requires at least two candidate stations")
    configuration = {key: value.name if isinstance(value, Path) else value
                     for key, value in vars(args).items()}
    write_json(args.output / "perspective-manifest.json", {
        "schema_version": "1.0.0", "projection_verified": False,
        "input_manifest_sha256": digest(args.manifest),
        "configuration": configuration,
        "views": views, "projection_diagnostics": diagnostics,
    })
    return views


def components(nodes, edges):
    groups = [{node} for node in nodes]
    for a, b in edges:
        left = next(group for group in groups if a in group)
        right = next(group for group in groups if b in group)
        if left is not right:
            left.update(right)
            groups.remove(right)
    return sorted((sorted(group) for group in groups), key=lambda group: (-len(group), group))


def cross_station_pairs(views):
    return [(a["name"], b["name"]) for a, b in combinations(views, 2)
            if a["station_id"] != b["station_id"]]


def matching_report(p, db, args, views, by_name, pairs, *, visualize=True):
    ids, geometries = db.read_two_view_geometries()
    image_by_id = {image.image_id: image for image in db.read_all_images()}
    rows, translated, best = [], [], []
    for pair_id, geometry in zip(ids, geometries, strict=True):
        a, b = p.pair_id_to_image_pair(pair_id)
        x, y = image_by_id[a].name, image_by_id[b].name
        stations = [by_name[x]["station_id"], by_name[y]["station_id"]]
        if stations[0] == stations[1]:
            raise RuntimeError("Same-station pair entered geometric verification")
        count = len(geometry.inlier_matches)
        config = p.TwoViewGeometryConfiguration(geometry.config).name
        angle = None
        if count and config in {"CALIBRATED", "UNCALIBRATED", "PLANAR_OR_PANORAMIC"}:
            keypoints = [db.read_keypoints(i)[:, :2].astype(np.float64) for i in (a, b)]
            cameras = [db.read_camera(image_by_id[i].camera_id) for i in (a, b)]
            # The database retains relative pose but does not serialize tri_angle.
            if p.estimate_two_view_geometry_pose(
                cameras[0], keypoints[0], cameras[1], keypoints[1], geometry,
            ) and geometry.tri_angle >= 0:
                angle = float(np.degrees(geometry.tri_angle))
        tentative = db.read_matches(a, b)
        rows.append({
            "views": [x, y], "stations": stations, "inliers": count,
            "tentative_matches": len(tentative),
            "inlier_fraction": count / len(tentative) if len(tentative) else None,
            "configuration": config, "median_triangulation_angle_deg": angle,
        })
        if count and visualize:
            best.append((count, a, b, geometry.inlier_matches))
        if config == "CALIBRATED" and count >= 20 and angle is not None and angle >= 1.5:
            translated.append(stations)
    saved_station_pairs = set()
    for _, a, b, matches in sorted(best, key=lambda item: -item[0]):
        x, y = image_by_id[a].name, image_by_id[b].name
        station_pair = tuple(sorted((by_name[x]["station_id"], by_name[y]["station_id"])))
        if station_pair in saved_station_pairs:
            continue
        saved_station_pairs.add(station_pair)
        images = [cv2.imread(str(args.output / "images" / name)) for name in (x, y)]
        points = [[cv2.KeyPoint(float(u), float(v), 2) for u, v in db.read_keypoints(i)[:, :2]]
                  for i in (a, b)]
        sample = [cv2.DMatch(int(i), int(j), 0) for i, j in matches[::max(1, len(matches)//60)]]
        result = cv2.drawMatches(
            images[0], points[0], images[1], points[1], sample, None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        cv2.imwrite(str(args.output / f"matches-{len(saved_station_pairs):02d}.jpg"), result)
        if len(saved_station_pairs) >= 8:
            break
    nodes = sorted({v["station_id"] for v in views})
    supporting = set(tuple(sorted(row["stations"])) for row in rows if row["inliers"])
    return {
        "candidate_stations": len(nodes), "tested_station_pairs": math.comb(len(nodes), 2),
        "tested_view_pairs": len(pairs), "station_pairs_with_verified_matches": len(supporting),
        "verified_view_pairs": sum(bool(row["inliers"]) for row in rows),
        "geometry_configurations": dict(Counter(r["configuration"] for r in rows if r["inliers"])),
        "verified_components": components(nodes, supporting),
        "parallax_components": components(nodes, translated),
        "parallax_station_pairs": len({tuple(sorted(pair)) for pair in translated}),
        "keypoints_per_view": {
            image.name: db.num_keypoints_for_image(i) for i, image in image_by_id.items()
        },
        "pairs": rows,
    }


def percentiles(values):
    return [float(v) for v in np.percentile(values, [10, 50, 90])] if values else None


def unregistered_support(p, model, db_path, by_name):
    """Count directly matched reconstructed points available to seed each missing rig pose."""
    with p.Database.open(db_path) as db:
        names = {image.image_id: image.name for image in db.read_all_images()}
        ids, geometries = db.read_two_view_geometries()
    registered = set(model.reg_image_ids())
    station = {i: by_name[name]["station_id"] for i, name in names.items()}
    active = {station[i] for i in registered}
    candidates = {item: set() for item in set(station.values()) - active}
    for pair_id, geometry in zip(ids, geometries, strict=True):
        a, b = p.pair_id_to_image_pair(pair_id)
        if (a in registered) == (b in registered):
            continue
        matches = geometry.inlier_matches
        if b in registered:
            a, b, matches = b, a, matches[:, ::-1]
        for known, _ in matches:
            point = model.image(a).point2D(int(known))
            if point.has_point3D():
                candidates[station[b]].add(point.point3D_id)
    return {key: len(points) for key, points in sorted(candidates.items())}


def export_model(model, folder, by_name):
    folder.mkdir()
    model.update_point_3d_errors()
    model.write(folder)
    model.export_PLY(folder / "sparse.ply")
    poses, centers = [], {}
    for image_id in model.reg_image_ids():
        image = model.image(image_id)
        station = by_name[image.name]["station_id"]
        center = image.projection_center()
        centers.setdefault(station, []).append(center)
        pose = image.cam_from_world().inverse().matrix().tolist() + [[0, 0, 0, 1]]
        poses.append({
            "view": image.name, "station_id": station, "world_from_camera": pose,
            "point_observations": image.num_points3D,
        })
    write_json(folder / "poses.json", {
        "frame_id": "reconstruction_raw", "unit": "unscaled",
        "station_centers": {key: items[0].tolist() for key, items in centers.items()},
        "views": poses,
    })
    angles, track_sizes, unique_sizes, errors = [], [], [], []
    for point in model.points3D.values():
        stations = {
            by_name[model.image(e.image_id).name]["station_id"] for e in point.track.elements
        }
        vectors = [point.xyz - centers[station][0] for station in sorted(stations)]
        track_sizes.append(point.track.length())
        unique_sizes.append(len(stations))
        if np.isfinite(point.error):
            errors.append(point.error)
        if len(vectors) > 1:
            unit = [vector / np.linalg.norm(vector) for vector in vectors
                    if np.linalg.norm(vector) > 1e-12]
            if len(unit) > 1:
                dot = min(u @ v for u, v in combinations(unit, 2))
                angles.append(float(np.degrees(np.arccos(np.clip(dot, -1, 1)))))
    separations = [np.linalg.norm(a[0] - b[0]) for a, b in combinations(centers.values(), 2)]
    maximum = max(separations, default=0)
    center_ratio = None
    if len(centers) >= 3 and maximum:
        positions = np.array([items[0] for items in centers.values()])
        singular_values = np.linalg.svd(positions - positions.mean(axis=0), compute_uv=False)
        center_ratio = float(singular_values[1] / singular_values[0])
    return {
        "model": folder.name, "registered_panoramas": len(centers),
        "registered_perspective_images": len(poses), "triangulated_points": len(track_sizes),
        "registered_views_with_point_support": sum(p["point_observations"] > 0 for p in poses),
        "cross_station_points": sum(n >= 2 for n in unique_sizes),
        "three_or_more_station_points": sum(n >= 3 for n in unique_sizes),
        "track_length_p10_p50_p90": percentiles(track_sizes),
        "unique_stations_per_track_p10_p50_p90": percentiles(unique_sizes),
        "max_triangulation_angle_degrees_p10_p50_p90": percentiles(angles),
        "mean_track_reprojection_error_px_p10_p50_p90": percentiles(errors),
        "relative_pairwise_baselines_p10_p50_p90": (
            percentiles([distance / maximum for distance in separations]) if maximum else None
        ),
        "station_center_second_to_first_singular_value_ratio": center_ratio,
        "max_within_rig_center_difference_unscaled": max(
            (float(np.linalg.norm(item - items[0]))
             for items in centers.values() for item in items), default=0,
        ),
    }


def xfeat_matches(p, db_path, args, pairs, verification):
    import torch

    torch.set_num_threads(args.threads)
    checkout = args.xfeat_source.resolve()
    weights = checkout / "weights" / "xfeat.pt"
    model = torch.hub.load(str(checkout), "XFeat", source="local", pretrained=False)
    model.net.load_state_dict(torch.load(weights, weights_only=True, map_location=model.dev))
    descriptors, coordinates = {}, {}
    with p.Database.open(db_path) as db, torch.inference_mode():
        db.clear_descriptors()
        images = {image.name: image for image in db.read_all_images()}
        cameras = {camera.camera_id: camera for camera in db.read_all_cameras()}
        for name, db_image in images.items():
            image = cv2.imread(str(args.output / "images" / name))
            mask = cv2.imread(str(args.output / "masks" / (name + ".png")), cv2.IMREAD_GRAYSCALE)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = model.detectAndCompute(model.parse_input(rgb), top_k=args.features)[0]
            xy = result["keypoints"].cpu().numpy().astype(np.float32)
            x, y = np.round(xy).astype(int).T
            x = x.clip(0, mask.shape[1] - 1)
            y = y.clip(0, mask.shape[0] - 1)
            support = cv2.erode(mask, np.ones((25, 25), dtype=np.uint8),
                                borderType=cv2.BORDER_CONSTANT, borderValue=0)
            inside = support[y, x] != 0
            points = xy[inside] + 0.5
            coordinates[name] = points.astype(np.float64)
            db.update_keypoints(db_image.image_id, points)
            descriptors[name] = result["descriptors"][torch.as_tensor(inside, device=model.dev)]
        for index, (a, b) in enumerate(pairs, start=1):
            if min(len(descriptors[a]), len(descriptors[b])) < verification.min_num_inliers:
                continue
            i, j = model.match(descriptors[a], descriptors[b], min_cossim=0.82)
            if len(i) >= verification.min_num_inliers:
                matches = torch.stack((i, j), dim=1).cpu().numpy().astype(np.uint32)
                first, second = images[a], images[b]
                db.write_matches(first.image_id, second.image_id, matches)
                geometry = p.estimate_two_view_geometry(
                    cameras[first.camera_id], coordinates[a],
                    cameras[second.camera_id], coordinates[b], matches, verification,
                )
                if len(geometry.inlier_matches) >= verification.min_num_inliers:
                    db.write_two_view_geometry(first.image_id, second.image_id, geometry)
            if index % 500 == 0:
                print(f"XFeat matched {index}/{len(pairs)} pairs", flush=True)
    return {
        "method": "XFeat mutual nearest neighbors", "minimum_cosine": 0.82,
        "feature_mask_erosion_px": 12,
        "weights_sha256": digest(weights), "torch_version": str(torch.__version__),
        "device": str(model.dev),
    }


def run(args):
    import pycolmap as p

    cv2.setNumThreads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    views = prepare(args)
    by_name = {view["name"]: view for view in views}
    pairs = cross_station_pairs(views)
    pair_path = args.output / "pairs.txt"
    pair_path.write_text("".join(f"{a} {b}\n" for a, b in pairs), encoding="ascii")
    db_path = args.output / "features.db"
    p.set_random_seed(0)
    feature = p.FeatureExtractionOptions(
        num_threads=args.threads, sift={"max_num_features": args.features, "first_octave": 0},
    )
    reader = p.ImageReaderOptions(
        camera_model="SIMPLE_PINHOLE", mask_path=args.output / "masks",
        camera_params=f"{views[0]['focal_pixels']},{args.size / 2},{args.size / 2}",
    )
    p.extract_features(db_path, args.output / "images", camera_mode=p.CameraMode.PER_FOLDER,
                       extraction_options=feature, reader_options=reader, device=p.Device.cpu)
    with p.Database.open(db_path) as db:
        rig = []
        for view in views[:sum(v["station_id"] == views[0]["station_id"] for v in views)]:
            prefix = view["name"].split("/")[0] + "/"
            ref = not rig
            orientation = p.Rotation3d(np.array(view["rig_from_camera_rotation"]).T)
            pose = p.Rigid3d(orientation, np.zeros(3))
            rig.append(p.RigConfigCamera(
                image_prefix=prefix, ref_sensor=ref, cam_from_rig=None if ref else pose,
            ))
        p.apply_rig_config([p.RigConfig(cameras=rig)], db)
        if db.num_frames() != len({view["station_id"] for view in views}):
            raise RuntimeError("COLMAP did not group views into one frame per station candidate")
    match_options = p.FeatureMatchingOptions(
        num_threads=args.threads, rig_verification=args.rig_verify,
    )
    verification = p.TwoViewGeometryOptions(compute_relative_pose=True)
    verification.ransac.random_seed = 0
    if args.xfeat_source:
        method = xfeat_matches(p, db_path, args, pairs, verification)
    else:
        p.match_image_pairs(
            db_path, matching_options=match_options,
            pairing_options=p.ImportedPairingOptions(match_list_path=pair_path),
            verification_options=verification, device=p.Device.cpu,
        )
        method = {"method": "SIFT brute force"}
    with p.Database.open(db_path) as db:
        report = matching_report(p, db, args, views, by_name, pairs)
    write_json(args.output / "matching-report.json", report | method | {"pycolmap": p.__version__})
    options = p.IncrementalPipelineOptions(
        num_threads=args.threads, random_seed=0, min_model_size=3,
        ba_refine_sensor_from_rig=False, ba_refine_focal_length=False,
        ba_refine_extra_params=False, structure_less_registration_fallback=False,
        max_runtime_seconds=args.mapping_seconds, max_num_models=10,
    )
    options.mapper.init_min_tri_angle = args.initial_angle
    options.mapper.init_min_num_inliers = args.initial_inliers
    sparse_dir = args.output / "colmap"
    sparse_dir.mkdir()
    models = p.incremental_mapping(db_path, args.output / "images", sparse_dir, options=options)
    results = [
        export_model(model, args.output / f"model-{index}", by_name) | {
            "direct_pnp_candidate_points_by_missing_station": unregistered_support(
                p, model, db_path, by_name,
            ),
        }
        for index, model in models.items()
    ]
    write_json(args.output / "sparse-report.json", {
        "pycolmap": p.__version__, "models": results,
        "initial_angle_deg": args.initial_angle, "initial_inliers": args.initial_inliers,
        "mapping_seconds_limit": args.mapping_seconds,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", choices=("cube", "overlap"), default="overlap")
    parser.add_argument("--poles", action="store_true")
    parser.add_argument("--sources", nargs="+", help="Restrict the experiment to named DNGs")
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--fov", type=float, default=90)
    parser.add_argument("--overlap-raw", type=int, default=720)
    parser.add_argument("--vertical-fov", type=float, default=180)
    parser.add_argument("--band", type=float, nargs=2, default=(0.14, 0.87))
    parser.add_argument("--features", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--initial-angle", type=float, default=10)
    parser.add_argument("--initial-inliers", type=int, default=60)
    parser.add_argument("--mapping-seconds", type=int, default=180)
    parser.add_argument("--rig-verify", action="store_true")
    parser.add_argument("--xfeat-source", type=Path, help="Path to a reviewed local XFeat checkout")
    args = parser.parse_args()
    if not (0 < args.fov < 170 and 0 < args.vertical_fov <= 180 and 128 <= args.size <= 2048
            and 0 <= args.band[0] < args.band[1] <= 1 and args.overlap_raw >= 0
            and min(args.features, args.threads, args.initial_inliers, args.mapping_seconds) > 0
            and args.initial_angle > 0):
        parser.error("Invalid projection or resource configuration")
    run(args)


if __name__ == "__main__":
    main()
