# Realsee DNG ingestion

Install the optional dependencies with `python -m pip install -r requirements-spatial.txt`.
From the AI repository, run:

```powershell
python -m app.spatial.dng datasets/realsee/site-001 outputs/.tmp/dng-validated --convert 14
```

Choose a fresh private output directory for each run. The CLI accepts a directory of
individual DNGs. ZIP extraction is outside the directory-based ingestion path.
File count, per-file size, raster pixels, conversion count, and output width are configurable.
The manifest records source and raster checksums, TIFF metadata, and derived files.
Normalized thumbnail correlation flags possible repeated exposures among converted images.
Opaque maker or private metadata remains available for review when present.

## Site 001 validation

All 14 source files passed container and range checks and converted to 1,766 × 858 PNG
and 16-bit camera-RGB TIFF images. Their full-file and CFA hashes are distinct. The run
found 14 candidate stations by raw raster identity and zero pairs above the 0.99 similarity
threshold. Physical station count remains unconfirmed.

Each file contains a 512 × 256 RGB preview and a 24,720 × 12,000 uncompressed 16-bit RGGB
subimage. Tags identify Realsee, IMX_294, galois, DNG 1.1, orientation 1, color matrices
and per-image white balance. The inspected IFDs contain no identified EXIF or GPS directory,
XMP, capture timestamp, focal length, camera pose, depth IFD or LiDAR data.

Visual inspection of conversions from 1.dng, 7.dng and 14.dng showed a continuous panoramic
scene between broad top and bottom bands. This favors a panoramic interpretation. Exact projection,
angular coverage, stitch geometry and shared optical center remain unresolved. The PNGs show a
green cast from uncalibrated camera colors. Motion, occlusion, repeated vegetation, stitching,
and missing scale control limit reconstruction and measurement feasibility.

The perspective converter requires a declared equirectangular projection and operator confirmation
of full 360 × 180 coverage. Derived views inherit the original candidate station, with virtual yaw,
focal length and source region recorded. This gate kept the site 001 run at diagnostic RGB export.
The current decoder supports memory-mappable 16-bit RGGB DNGs.
