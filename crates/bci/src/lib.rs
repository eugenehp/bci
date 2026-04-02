use anyhow::{Context, Result, bail};
use ndarray::{Array4, Axis, IxDyn};
use nifti::{IntoNdArray, NiftiObject, ReaderOptions};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceAxis {
    Sagittal,
    Coronal,
    Axial,
}

impl Default for SliceAxis {
    fn default() -> Self {
        Self::Axial
    }
}

#[derive(Debug, Clone)]
pub struct Slice2D {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
}

impl Slice2D {
    pub fn min_max(&self) -> (f32, f32) {
        min_max(&self.values)
    }

    pub fn percentile_window(&self, low_pct: f32, high_pct: f32) -> (f32, f32) {
        percentile_window(&self.values, low_pct, high_pct)
    }
}

#[derive(Debug, Clone)]
pub struct NiftiVolume {
    pub dims: [usize; 4],
    data: Array4<f32>,
}

impl NiftiVolume {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let obj = ReaderOptions::new()
            .read_file(path.as_ref())
            .with_context(|| format!("failed to read {}", path.as_ref().display()))?;

        let volume = obj.into_volume();
        let ndarray = volume
            .into_ndarray::<f32>()
            .context("failed to convert NIfTI volume to f32 ndarray")?
            .into_dimensionality::<IxDyn>()
            .context("failed to convert NIfTI volume to dynamic ndarray")?;

        let shape = ndarray.shape().to_vec();
        if shape.len() < 3 {
            bail!("expected at least 3 dimensions, got {}", shape.len());
        }

        let dx = shape[0];
        let dy = shape[1];
        let dz = shape[2];
        let dt = *shape.get(3).unwrap_or(&1);

        let mut data = Array4::<f32>::zeros((dx, dy, dz, dt));

        for t in 0..dt {
            for z in 0..dz {
                for y in 0..dy {
                    for x in 0..dx {
                        let v = if shape.len() >= 4 {
                            ndarray[[x, y, z, t]]
                        } else {
                            ndarray[[x, y, z]]
                        };
                        data[[x, y, z, t]] = v;
                    }
                }
            }
        }

        Ok(Self {
            dims: [dx, dy, dz, dt],
            data,
        })
    }

    #[inline]
    pub fn voxel(&self, x: usize, y: usize, z: usize, t: usize) -> f32 {
        self.data[[x, y, z, t]]
    }

    pub fn slice_count_for_axis(&self, axis: SliceAxis) -> usize {
        match axis {
            SliceAxis::Sagittal => self.dims[0],
            SliceAxis::Coronal => self.dims[1],
            SliceAxis::Axial => self.dims[2],
        }
    }

    pub fn extract_slice(&self, axis: SliceAxis, slice: usize, time: usize) -> Result<Slice2D> {
        let [dx, dy, dz, dt] = self.dims;
        if time >= dt {
            bail!(
                "time index {} out of bounds (0..{})",
                time,
                dt.saturating_sub(1)
            );
        }

        if slice >= self.slice_count_for_axis(axis) {
            bail!(
                "slice index {} out of bounds (0..{})",
                slice,
                self.slice_count_for_axis(axis).saturating_sub(1)
            );
        }

        // Flip the vertical direction to match common neuroimaging viewers.
        let (width, height, values) = match axis {
            SliceAxis::Sagittal => {
                let view = self
                    .data
                    .index_axis(Axis(0), slice)
                    .index_axis_move(Axis(2), time);
                let mut values = Vec::with_capacity(dy * dz);
                for z in (0..dz).rev() {
                    for y in 0..dy {
                        values.push(view[[y, z]]);
                    }
                }
                (dy, dz, values)
            }
            SliceAxis::Coronal => {
                let view = self
                    .data
                    .index_axis(Axis(1), slice)
                    .index_axis_move(Axis(2), time);
                let mut values = Vec::with_capacity(dx * dz);
                for z in (0..dz).rev() {
                    for x in 0..dx {
                        values.push(view[[x, z]]);
                    }
                }
                (dx, dz, values)
            }
            SliceAxis::Axial => {
                let view = self
                    .data
                    .index_axis(Axis(2), slice)
                    .index_axis_move(Axis(2), time);
                let mut values = Vec::with_capacity(dx * dy);
                for y in (0..dy).rev() {
                    for x in 0..dx {
                        values.push(view[[x, y]]);
                    }
                }
                (dx, dy, values)
            }
        };

        Ok(Slice2D {
            width,
            height,
            values,
        })
    }
}

pub fn min_max(values: &[f32]) -> (f32, f32) {
    if values.is_empty() {
        return (0.0, 1.0);
    }

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in values {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }

    if !min_v.is_finite() || !max_v.is_finite() || min_v == max_v {
        (0.0, 1.0)
    } else {
        (min_v, max_v)
    }
}

pub fn percentile_window(values: &[f32], low_pct: f32, high_pct: f32) -> (f32, f32) {
    if values.is_empty() {
        return (0.0, 1.0);
    }

    let mut clean: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return (0.0, 1.0);
    }

    clean.sort_by(|a, b| a.total_cmp(b));

    let n = clean.len().saturating_sub(1);
    let low = (low_pct.clamp(0.0, 100.0) / 100.0 * n as f32).round() as usize;
    let high = (high_pct.clamp(0.0, 100.0) / 100.0 * n as f32).round() as usize;
    let lo = clean[low.min(n)];
    let hi = clean[high.min(n)];

    if lo >= hi { min_max(&clean) } else { (lo, hi) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array4;

    fn make_test_volume() -> NiftiVolume {
        let (dx, dy, dz, dt) = (2usize, 3usize, 2usize, 1usize);
        let mut data = Array4::<f32>::zeros((dx, dy, dz, dt));
        for x in 0..dx {
            for y in 0..dy {
                for z in 0..dz {
                    data[[x, y, z, 0]] = x as f32 + 10.0 * y as f32 + 100.0 * z as f32;
                }
            }
        }
        NiftiVolume {
            dims: [dx, dy, dz, dt],
            data,
        }
    }

    #[test]
    fn percentile_window_is_robust() {
        let values: Vec<f32> = (0..100).map(|v| v as f32).collect();
        let (lo, hi) = percentile_window(&values, 2.0, 98.0);
        assert_eq!(lo, 2.0);
        assert_eq!(hi, 97.0);
    }

    #[test]
    fn axial_slice_layout_is_consistent() {
        let v = make_test_volume();
        let s = v.extract_slice(SliceAxis::Axial, 1, 0).unwrap();
        assert_eq!((s.width, s.height), (2, 3));
        assert_eq!(s.values, vec![120.0, 121.0, 110.0, 111.0, 100.0, 101.0]);
    }

    #[test]
    fn coronal_slice_layout_is_consistent() {
        let v = make_test_volume();
        let s = v.extract_slice(SliceAxis::Coronal, 1, 0).unwrap();
        assert_eq!((s.width, s.height), (2, 2));
        assert_eq!(s.values, vec![110.0, 111.0, 10.0, 11.0]);
    }

    #[test]
    fn sagittal_slice_layout_is_consistent() {
        let v = make_test_volume();
        let s = v.extract_slice(SliceAxis::Sagittal, 1, 0).unwrap();
        assert_eq!((s.width, s.height), (3, 2));
        assert_eq!(s.values, vec![101.0, 111.0, 121.0, 1.0, 11.0, 21.0]);
    }
}
