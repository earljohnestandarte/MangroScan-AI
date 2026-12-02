"""Probe an unregistered central panorama against a saved sparse COLMAP model."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from app.spatial.feasibility import export_model, write_json


def correspondences(p, db, model, station_by_image, target):
    registered = set(model.reg_image_ids())
    ids, geometries = db.read_two_view_geometries()
    found = defaultdict(lambda: defaultdict(set))
    for pair, geometry in zip(ids, geometries, strict=True):
        a, b = p.pair_id_to_image_pair(pair)
        matches = geometry.inlier_matches
        if b in registered:
            a, b, matches = b, a, matches[:, ::-1]
        if a not in registered or station_by_image[b] != target or b in registered:
            continue
        for known, pending in matches:
            point = model.image(a).point2D(int(known))
            if point.has_point3D():
                found[b][point.point3D_id].add(int(pending))
    return {i: {point: next(iter(keys)) for point, keys in candidates.items() if len(keys) == 1}
            for i, candidates in found.items()}


def camera_matrix(view):
    focal, center = view["focal_pixels"], view["size"] / 2
    return np.array([[focal, 0, center], [0, focal, center], [0, 0, 1]])


def fit_seed(xyz, pixels, view):
    cv2.setRNGSeed(0)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        xyz, pixels, camera_matrix(view), None, iterationsCount=3000,
        reprojectionError=4, confidence=0.999, flags=cv2.SOLVEPNP_AP3P,
    )
    if not ok or inliers is None or len(inliers) < 6:
        return None
    rig_from_camera = np.array(view["rig_from_camera_rotation"])
    return rig_from_camera @ cv2.Rodrigues(rvec)[0], rig_from_camera @ tvec.ravel()


def score_pose(xyz, pixels, view, pose):
    r, t = pose
    camera_points = (xyz @ r.T + t) @ np.array(view["rig_from_camera_rotation"])
    projection = camera_points @ camera_matrix(view).T
    in_front = camera_points[:, 2] > 1e-9
    errors = np.full(len(xyz), np.inf)
    predicted = projection[in_front, :2] / projection[in_front, 2, None]
    errors[in_front] = np.linalg.norm(predicted - pixels[in_front], axis=1)
    return errors


def run(experiment, model_path, target, output):
    import pycolmap as p

    model = p.Reconstruction(model_path)
    manifest = json.loads((experiment / "perspective-manifest.json").read_text(encoding="utf-8"))
    by_name = {view["name"]: view for view in manifest["views"]}
    with p.Database.open(experiment / "features.db") as db:
        images = {image.image_id: image for image in db.read_all_images()}
        stations = {i: by_name[x.name]["station_id"] for i, x in images.items()}
        if target not in stations.values() or target in {
            stations[i] for i in model.reg_image_ids()
        }:
            raise ValueError("Target must identify an unregistered station candidate")
        found = correspondences(p, db, model, stations, target)
        keys = {i: db.read_keypoints(i)[:, :2].astype(np.float64)
                for i, source in stations.items() if source == target}
        frames = {frame.frame_id: frame for frame in db.read_all_frames()}
    observations = {}
    for image_id, matches in found.items():
        if not matches:
            continue
        ids = list(matches)
        xyz = np.array([model.point3D(i).xyz for i in ids])
        observations[image_id] = (ids, list(matches.values()), xyz)

    trials, viable = [], []
    for seed, (seed_ids, indices, xyz) in observations.items():
        if len(seed_ids) < 8:
            continue
        pose = fit_seed(xyz, keys[seed][indices], by_name[images[seed].name])
        if pose is None:
            continue
        support, held_out = set(), set()
        accepted = []
        for image_id, (ids, indices, xyz) in observations.items():
            errors = score_pose(xyz, keys[image_id][indices], by_name[images[image_id].name], pose)
            for point, index, error in zip(ids, indices, errors, strict=True):
                if error <= 4:
                    support.add(point)
                    if point not in seed_ids:
                        held_out.add(point)
                    accepted.append((float(error), image_id, point, index))
        independently_supported = len(support) >= 20 and len(held_out) >= 8
        trials.append({
            "seed": images[seed].name, "candidate_points_in_seed": len(seed_ids),
            "unique_supported_points": len(support),
            "held_out_points_absent_from_seed": len(held_out),
            "reprojection_threshold_px": 4,
            "meets_probe_gate": independently_supported,
        })
        if independently_supported:
            viable.append((len(held_out), len(support), pose, accepted, trials[-1]))
    output.mkdir(parents=True, exist_ok=False)
    report = {"target": target, "trials": trials, "model_exported": False}
    if viable:
        _, _, pose, accepted, selected = max(viable, key=lambda item: item[:2])
        frame_ids = {images[i].frame_id for i in keys}
        if len(frame_ids) != 1:
            raise ValueError("Target images must share one frame")
        frame = frames[frame_ids.pop()]
        model.add_frame(frame)
        for i, xy in keys.items():
            image = images[i]
            item = p.Image(name=image.name, keypoints=xy, camera_id=image.camera_id, image_id=i)
            item.frame_id = frame.frame_id
            model.add_image(item)
        model.frame(frame.frame_id).rig_from_world = p.Rigid3d(p.Rotation3d(pose[0]), pose[1])
        model.register_frame(frame.frame_id)
        used_keypoints = set()
        for _, image_id, point, index in sorted(accepted):
            if (image_id, index) not in used_keypoints:
                model.add_observation(point, p.TrackElement(image_id, index))
                used_keypoints.add((image_id, index))
        if not model.is_valid():
            raise RuntimeError("Extended rig model is invalid")
        report |= {
            "model_exported": True, "selected_trial": selected,
            "summary": export_model(model, output / "extended-model", by_name),
            "optimization": "fixed original points and rig intrinsics plus pose from one slot",
        }
    write_json(output / "rig-pose-report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("target")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.experiment, args.model, args.target, args.output)


if __name__ == "__main__":
    main()
