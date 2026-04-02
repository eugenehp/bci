# bci workspace

A small Rust workspace for brain-computer interface tooling.

## Crates

- `bci`: Core helpers for loading NIfTI fMRI volumes and extracting 2D slices.
- `nifti-viewer`: A minimal `wgpu + egui` desktop app for visualizing NIfTI/fMRI data.

## Quick start

```bash
cargo run -p nifti-viewer -- /path/to/volume.nii.gz
```

Or launch with no args and use **Open NIfTI…** in the UI.

## Screenshot

![NIfTI Viewer](assets/nifti-viewer.png)

Capture/update it locally with:

```bash
chmod +x scripts/capture-viewer-screenshot.sh
./scripts/capture-viewer-screenshot.sh assets/nifti-viewer.png data/example4d.nii.gz
```
