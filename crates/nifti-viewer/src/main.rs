use bci::{NiftiVolume, Slice2D, SliceAxis};
use eframe::egui;
use egui::{ColorImage, Pos2, Stroke, TextureHandle, TextureOptions, Vec2};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;
use std::time::Duration;

fn main() -> eframe::Result<()> {
    let initial_path = std::env::args().nth(1).map(PathBuf::from);

    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1380.0, 900.0])
            .with_min_inner_size([1100.0, 760.0]),
        ..Default::default()
    };

    eframe::run_native(
        "NIfTI Viewer",
        options,
        Box::new(move |cc| Ok(Box::new(ViewerApp::new(cc, initial_path.clone())))),
    )
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum WindowPreset {
    #[default]
    Robust,
    FullRange,
    Manual,
}

#[derive(Clone, Copy, Default)]
struct Cursor3D {
    x: usize,
    y: usize,
    z: usize,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum ViewMode {
    #[default]
    Fit,
    FillCrop,
    Stretch,
}

struct PendingLoad {
    path: PathBuf,
    rx: Receiver<anyhow::Result<NiftiVolume>>,
}

struct PendingRender {
    job_id: u64,
    rx: Receiver<RenderResult>,
}

struct RenderResult {
    job_id: u64,
    sagittal: Option<ColorImage>,
    coronal: Option<ColorImage>,
    axial: Option<ColorImage>,
}

#[derive(Default)]
struct ViewerApp {
    file_path: Option<PathBuf>,
    pending_load: Option<PendingLoad>,
    volume: Option<Arc<NiftiVolume>>,

    cursor: Cursor3D,
    time_index: usize,

    window_min: f32,
    window_max: f32,
    full_window: (f32, f32),
    robust_window: (f32, f32),
    window_preset: WindowPreset,
    invert: bool,
    view_mode: ViewMode,

    tex_sagittal: Option<TextureHandle>,
    tex_coronal: Option<TextureHandle>,
    tex_axial: Option<TextureHandle>,
    focus_axis: Option<SliceAxis>,
    dirty_textures: bool,
    pending_render: Option<PendingRender>,
    render_job_seq: u64,

    last_error: Option<String>,
}

impl ViewerApp {
    fn new(_cc: &eframe::CreationContext<'_>, initial_path: Option<PathBuf>) -> Self {
        let mut app = Self {
            full_window: (0.0, 1.0),
            robust_window: (0.0, 1.0),
            window_preset: WindowPreset::Robust,
            view_mode: ViewMode::Fit,
            focus_axis: Some(SliceAxis::Axial),
            dirty_textures: true,
            ..Default::default()
        };

        if let Some(path) = initial_path {
            app.start_load(path);
        }

        app
    }

    fn is_loading(&self) -> bool {
        self.pending_load.is_some()
    }

    fn start_load(&mut self, path: PathBuf) {
        let (tx, rx) = mpsc::channel();
        let thread_path = path.clone();

        thread::spawn(move || {
            let _ = tx.send(NiftiVolume::load(&thread_path));
        });

        self.pending_load = Some(PendingLoad { path, rx });
        self.pending_render = None;
        self.last_error = None;
    }

    fn poll_loading(&mut self, ctx: &egui::Context) {
        let Some(pending) = self.pending_load.take() else {
            return;
        };

        match pending.rx.try_recv() {
            Ok(result) => match result {
                Ok(volume) => self.apply_loaded_volume(pending.path, Arc::new(volume)),
                Err(err) => self.last_error = Some(format!("{err:#}")),
            },
            Err(TryRecvError::Empty) => {
                self.pending_load = Some(pending);
                ctx.request_repaint_after(Duration::from_millis(16));
            }
            Err(TryRecvError::Disconnected) => {
                self.last_error = Some("Background loader disconnected unexpectedly".to_owned())
            }
        }
    }

    fn apply_loaded_volume(&mut self, path: PathBuf, volume: Arc<NiftiVolume>) {
        let dims = volume.dims;
        self.file_path = Some(path);
        self.volume = Some(volume);
        self.cursor = Cursor3D {
            x: dims[0] / 2,
            y: dims[1] / 2,
            z: dims[2] / 2,
        };
        self.time_index = 0;
        self.window_preset = WindowPreset::Robust;
        self.last_error = None;
        self.recompute_window();
        self.mark_dirty();
    }

    fn mark_dirty(&mut self) {
        self.dirty_textures = true;
    }

    fn dims(&self) -> Option<[usize; 4]> {
        self.volume.as_ref().map(|v| v.dims)
    }

    fn max_time(&self) -> usize {
        self.volume
            .as_ref()
            .map(|v| v.dims[3].saturating_sub(1))
            .unwrap_or(0)
    }

    fn recompute_window(&mut self) {
        let Some(volume) = &self.volume else {
            return;
        };

        let mut sample = Vec::new();
        for axis in [SliceAxis::Sagittal, SliceAxis::Coronal, SliceAxis::Axial] {
            let slice_idx = self.slice_for_axis(axis);
            if let Ok(slice) = volume.extract_slice(axis, slice_idx, self.time_index) {
                sample.extend(slice.values);
            }
        }

        if sample.is_empty() {
            return;
        }

        self.full_window = bci::min_max(&sample);
        self.robust_window = bci::percentile_window(&sample, 2.0, 98.0);

        match self.window_preset {
            WindowPreset::Robust => {
                self.window_min = self.robust_window.0;
                self.window_max = self.robust_window.1;
            }
            WindowPreset::FullRange => {
                self.window_min = self.full_window.0;
                self.window_max = self.full_window.1;
            }
            WindowPreset::Manual => {}
        }
    }

    fn slice_for_axis(&self, axis: SliceAxis) -> usize {
        match axis {
            SliceAxis::Sagittal => self.cursor.x,
            SliceAxis::Coronal => self.cursor.y,
            SliceAxis::Axial => self.cursor.z,
        }
    }

    fn start_render_job(&mut self) {
        let Some(volume) = self.volume.clone() else {
            return;
        };

        self.render_job_seq = self.render_job_seq.saturating_add(1);
        let job_id = self.render_job_seq;

        let cursor = self.cursor;
        let time_index = self.time_index;
        let window_min = self.window_min;
        let window_max = self.window_max;
        let invert = self.invert;

        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let make = |axis: SliceAxis, slice_idx: usize| {
                volume
                    .extract_slice(axis, slice_idx, time_index)
                    .ok()
                    .map(|s| slice_to_image(&s, window_min, window_max, invert))
            };

            let result = RenderResult {
                job_id,
                sagittal: make(SliceAxis::Sagittal, cursor.x),
                coronal: make(SliceAxis::Coronal, cursor.y),
                axial: make(SliceAxis::Axial, cursor.z),
            };

            let _ = tx.send(result);
        });

        self.pending_render = Some(PendingRender { job_id, rx });
    }

    fn poll_render_job(&mut self, ctx: &egui::Context) {
        let Some(pending) = self.pending_render.take() else {
            return;
        };

        match pending.rx.try_recv() {
            Ok(result) => {
                if result.job_id == pending.job_id {
                    if let Some(img) = result.sagittal {
                        set_texture(ctx, &mut self.tex_sagittal, "slice-sagittal", img);
                    }
                    if let Some(img) = result.coronal {
                        set_texture(ctx, &mut self.tex_coronal, "slice-coronal", img);
                    }
                    if let Some(img) = result.axial {
                        set_texture(ctx, &mut self.tex_axial, "slice-axial", img);
                    }
                    self.dirty_textures = false;
                }
            }
            Err(TryRecvError::Empty) => {
                self.pending_render = Some(pending);
                ctx.request_repaint_after(Duration::from_millis(16));
            }
            Err(TryRecvError::Disconnected) => {
                self.pending_render = None;
            }
        }
    }

    fn ensure_rendering(&mut self, ctx: &egui::Context) {
        self.poll_render_job(ctx);
        if self.dirty_textures && self.pending_render.is_none() {
            self.start_render_job();
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }

    fn clamp_cursor(&mut self) {
        if let Some([dx, dy, dz, _]) = self.dims() {
            self.cursor.x = self.cursor.x.min(dx.saturating_sub(1));
            self.cursor.y = self.cursor.y.min(dy.saturating_sub(1));
            self.cursor.z = self.cursor.z.min(dz.saturating_sub(1));
        }
    }

    fn toggle_focus(&mut self, axis: SliceAxis) {
        self.focus_axis = Some(axis);
    }

    fn handle_keyboard(&mut self, ctx: &egui::Context) {
        if self.volume.is_none() {
            return;
        }

        ctx.input(|i| {
            if i.key_pressed(egui::Key::ArrowLeft) {
                self.cursor.x = self.cursor.x.saturating_sub(1);
                self.mark_dirty();
            }
            if i.key_pressed(egui::Key::ArrowRight) {
                self.cursor.x = self.cursor.x.saturating_add(1);
                self.mark_dirty();
            }
            if i.key_pressed(egui::Key::ArrowDown) {
                self.cursor.y = self.cursor.y.saturating_sub(1);
                self.mark_dirty();
            }
            if i.key_pressed(egui::Key::ArrowUp) {
                self.cursor.y = self.cursor.y.saturating_add(1);
                self.mark_dirty();
            }
            if i.key_pressed(egui::Key::Q) {
                self.cursor.z = self.cursor.z.saturating_sub(1);
                self.mark_dirty();
            }
            if i.key_pressed(egui::Key::E) {
                self.cursor.z = self.cursor.z.saturating_add(1);
                self.mark_dirty();
            }
            if i.key_pressed(egui::Key::PageDown) {
                self.time_index = self.time_index.saturating_sub(1);
                self.recompute_window();
                self.mark_dirty();
            }
            if i.key_pressed(egui::Key::PageUp) {
                self.time_index = self.time_index.saturating_add(1).min(self.max_time());
                self.recompute_window();
                self.mark_dirty();
            }
            if i.key_pressed(egui::Key::R) {
                self.window_preset = WindowPreset::Robust;
                self.recompute_window();
                self.mark_dirty();
            }
            if i.key_pressed(egui::Key::Num1) {
                self.focus_axis = Some(SliceAxis::Sagittal);
            }
            if i.key_pressed(egui::Key::Num2) {
                self.focus_axis = Some(SliceAxis::Coronal);
            }
            if i.key_pressed(egui::Key::Num3) {
                self.focus_axis = Some(SliceAxis::Axial);
            }
            if i.key_pressed(egui::Key::Num0) || i.key_pressed(egui::Key::Escape) {
                self.focus_axis = Some(SliceAxis::Axial);
            }
        });

        self.clamp_cursor();
    }
}

impl eframe::App for ViewerApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_loading(ctx);
        self.handle_keyboard(ctx);

        if let Some(path) = ctx.input(|i| i.raw.dropped_files.iter().find_map(|f| f.path.clone())) {
            self.start_load(path);
        }

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("Open NIfTI…").clicked()
                    && let Some(path) = rfd::FileDialog::new()
                        .add_filter("NIfTI", &["nii", "gz"])
                        .pick_file()
                {
                    self.start_load(path);
                }
                ui.separator();

                if let Some(pending) = &self.pending_load {
                    ui.spinner();
                    ui.label(format!("Loading {} …", pending.path.display()));
                } else if let Some(path) = &self.file_path {
                    ui.label(path.display().to_string());
                } else {
                    ui.label("Drop a .nii/.nii.gz file or click Open NIfTI…");
                }
            });
        });

        egui::SidePanel::left("controls")
            .default_width(300.0)
            .resizable(true)
            .show(ctx, |ui| {
                ui.heading("Controls");
                ui.separator();

                let Some([dx, dy, dz, dt]) = self.dims() else {
                    if self.is_loading() {
                        ui.label("Loading volume in background…");
                    } else {
                        ui.label("No volume loaded.");
                    }
                    if let Some(err) = &self.last_error {
                        ui.separator();
                        ui.colored_label(egui::Color32::RED, err);
                    }
                    return;
                };

                ui.label(format!("Dims: {dx} × {dy} × {dz} × {dt}"));

                ui.horizontal_wrapped(|ui| {
                    ui.label("View:");
                    if ui
                        .selectable_label(
                            self.focus_axis == Some(SliceAxis::Sagittal),
                            "Sagittal [1]",
                        )
                        .clicked()
                    {
                        self.focus_axis = Some(SliceAxis::Sagittal);
                    }
                    if ui
                        .selectable_label(
                            self.focus_axis == Some(SliceAxis::Coronal),
                            "Coronal [2]",
                        )
                        .clicked()
                    {
                        self.focus_axis = Some(SliceAxis::Coronal);
                    }
                    if ui
                        .selectable_label(self.focus_axis == Some(SliceAxis::Axial), "Axial [3/0]")
                        .clicked()
                    {
                        self.focus_axis = Some(SliceAxis::Axial);
                    }
                });

                if ui.button("Center crosshair").clicked() {
                    self.cursor = Cursor3D {
                        x: dx / 2,
                        y: dy / 2,
                        z: dz / 2,
                    };
                    self.mark_dirty();
                }

                ui.separator();
                ui.label("Voxel position");
                if ui
                    .add(
                        egui::Slider::new(&mut self.cursor.x, 0..=dx.saturating_sub(1))
                            .text("X (Sagittal)"),
                    )
                    .changed()
                {
                    self.mark_dirty();
                }
                if ui
                    .add(
                        egui::Slider::new(&mut self.cursor.y, 0..=dy.saturating_sub(1))
                            .text("Y (Coronal)"),
                    )
                    .changed()
                {
                    self.mark_dirty();
                }
                if ui
                    .add(
                        egui::Slider::new(&mut self.cursor.z, 0..=dz.saturating_sub(1))
                            .text("Z (Axial)"),
                    )
                    .changed()
                {
                    self.mark_dirty();
                }

                if dt > 1
                    && ui
                        .add(
                            egui::Slider::new(&mut self.time_index, 0..=dt.saturating_sub(1))
                                .text("Time [PgUp/PgDn]"),
                        )
                        .changed()
                {
                    self.recompute_window();
                    self.mark_dirty();
                }

                ui.separator();
                ui.label("Contrast");
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .selectable_label(
                            self.window_preset == WindowPreset::Robust,
                            "Robust (2–98%) [R]",
                        )
                        .clicked()
                    {
                        self.window_preset = WindowPreset::Robust;
                        self.recompute_window();
                        self.mark_dirty();
                    }
                    if ui
                        .selectable_label(
                            self.window_preset == WindowPreset::FullRange,
                            "Full range",
                        )
                        .clicked()
                    {
                        self.window_preset = WindowPreset::FullRange;
                        self.recompute_window();
                        self.mark_dirty();
                    }
                });

                if ui
                    .add(
                        egui::Slider::new(
                            &mut self.window_min,
                            self.full_window.0..=self.full_window.1,
                        )
                        .text("Min"),
                    )
                    .changed()
                {
                    self.window_preset = WindowPreset::Manual;
                    self.mark_dirty();
                }
                if ui
                    .add(
                        egui::Slider::new(
                            &mut self.window_max,
                            self.full_window.0..=self.full_window.1,
                        )
                        .text("Max"),
                    )
                    .changed()
                {
                    self.window_preset = WindowPreset::Manual;
                    self.mark_dirty();
                }
                if ui.checkbox(&mut self.invert, "Invert grayscale").changed() {
                    self.mark_dirty();
                }

                ui.horizontal_wrapped(|ui| {
                    ui.label("View mode:");
                    if ui
                        .selectable_label(self.view_mode == ViewMode::Fit, "Fit")
                        .clicked()
                    {
                        self.view_mode = ViewMode::Fit;
                        self.mark_dirty();
                    }
                    if ui
                        .selectable_label(self.view_mode == ViewMode::FillCrop, "Fill (crop)")
                        .clicked()
                    {
                        self.view_mode = ViewMode::FillCrop;
                        self.mark_dirty();
                    }
                    if ui
                        .selectable_label(self.view_mode == ViewMode::Stretch, "Stretch")
                        .clicked()
                    {
                        self.view_mode = ViewMode::Stretch;
                        self.mark_dirty();
                    }
                });

                if let Some(v) = &self.volume {
                    let value =
                        v.voxel(self.cursor.x, self.cursor.y, self.cursor.z, self.time_index);
                    ui.separator();
                    ui.label(format!(
                        "Voxel [x={}, y={}, z={}, t={}]: {:.5}",
                        self.cursor.x, self.cursor.y, self.cursor.z, self.time_index, value
                    ));
                }
            });

        self.ensure_rendering(ctx);

        egui::CentralPanel::default().show(ctx, |ui| {
            let available = ui.available_size();
            let mut interaction = PanelInteraction::default();

            let axis = self.focus_axis.unwrap_or(SliceAxis::Axial);
            let (title, texture) = match axis {
                SliceAxis::Sagittal => ("Sagittal", self.tex_sagittal.as_ref()),
                SliceAxis::Coronal => ("Coronal", self.tex_coronal.as_ref()),
                SliceAxis::Axial => ("Axial", self.tex_axial.as_ref()),
            };

            interaction.merge(draw_slice_panel(
                ui,
                title,
                texture,
                &self.cursor,
                self.dims(),
                axis,
                available,
                self.view_mode,
            ));

            if let Some(axis) = interaction.toggle_focus {
                self.toggle_focus(axis);
            }

            if let Some((axis, u, v)) = interaction.hit
                && let Some([dx, dy, dz, _]) = self.dims()
            {
                match axis {
                    SliceAxis::Sagittal => {
                        self.cursor.y = (u * (dy.saturating_sub(1)) as f32).round() as usize;
                        self.cursor.z =
                            ((1.0 - v) * (dz.saturating_sub(1)) as f32).round() as usize;
                    }
                    SliceAxis::Coronal => {
                        self.cursor.x = (u * (dx.saturating_sub(1)) as f32).round() as usize;
                        self.cursor.z =
                            ((1.0 - v) * (dz.saturating_sub(1)) as f32).round() as usize;
                    }
                    SliceAxis::Axial => {
                        self.cursor.x = (u * (dx.saturating_sub(1)) as f32).round() as usize;
                        self.cursor.y =
                            ((1.0 - v) * (dy.saturating_sub(1)) as f32).round() as usize;
                    }
                }
                self.clamp_cursor();
                self.mark_dirty();
            }
        });

        egui::TopBottomPanel::bottom("status").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Shortcuts:");
                ui.monospace("←/→ X");
                ui.monospace("↑/↓ Y");
                ui.monospace("Q/E Z");
                ui.monospace("PgUp/PgDn time");
                ui.monospace("R robust contrast");
                ui.monospace("1/2/3 switch view, 0/Esc axial");
                ui.monospace("Modes: Fit / Fill(crop) / Stretch");
                ui.label("Double-click view label area to switch. Click/drag to move crosshair.");
            });
        });
    }
}

fn set_texture(
    ctx: &egui::Context,
    slot: &mut Option<TextureHandle>,
    name: &str,
    image: ColorImage,
) {
    if let Some(tex) = slot.as_mut() {
        tex.set(image, TextureOptions::NEAREST);
    } else {
        *slot = Some(ctx.load_texture(name, image, TextureOptions::NEAREST));
    }
}

fn slice_to_image(slice: &Slice2D, min_val: f32, max_val: f32, invert: bool) -> ColorImage {
    let lo = min_val.min(max_val);
    let hi = max_val.max(min_val + f32::EPSILON);
    let denom = (hi - lo).max(f32::EPSILON);

    let mut gray = Vec::with_capacity(slice.values.len());
    for &v in &slice.values {
        let mut norm = ((v - lo) / denom).clamp(0.0, 1.0);
        if invert {
            norm = 1.0 - norm;
        }
        gray.push((norm * 255.0) as u8);
    }

    ColorImage::from_gray([slice.width, slice.height], &gray)
}

#[derive(Default)]
struct PanelInteraction {
    hit: Option<(SliceAxis, f32, f32)>,
    toggle_focus: Option<SliceAxis>,
}

impl PanelInteraction {
    fn merge(&mut self, other: PanelInteraction) {
        if self.hit.is_none() {
            self.hit = other.hit;
        }
        if self.toggle_focus.is_none() {
            self.toggle_focus = other.toggle_focus;
        }
    }
}

fn draw_slice_panel(
    ui: &mut egui::Ui,
    title: &str,
    texture: Option<&TextureHandle>,
    cursor: &Cursor3D,
    dims: Option<[usize; 4]>,
    axis: SliceAxis,
    desired_size: Vec2,
    view_mode: ViewMode,
) -> PanelInteraction {
    let (panel_rect, _) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
    let painter = ui.painter_at(panel_rect);

    painter.rect_stroke(
        panel_rect,
        0.0,
        Stroke::new(1.0, egui::Color32::DARK_GRAY),
        egui::StrokeKind::Inside,
    );

    // Use the full panel area for image rendering (no letterboxing, no reserved title row).
    let image_area = panel_rect;

    let Some(texture) = texture else {
        painter.text(
            image_area.center(),
            egui::Align2::CENTER_CENTER,
            "No slice",
            egui::FontId::proportional(14.0),
            egui::Color32::GRAY,
        );
        return PanelInteraction::default();
    };

    let (image_rect, uv_rect, keep_aspect) = match view_mode {
        ViewMode::Fit => (
            fit_rect_preserve_aspect(image_area, texture.size_vec2()),
            egui::Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
            true,
        ),
        ViewMode::FillCrop => (
            image_area,
            uv_for_fill_crop(image_area.size(), texture.size_vec2()),
            false,
        ),
        ViewMode::Stretch => (
            image_area,
            egui::Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
            false,
        ),
    };

    let image_response = ui.put(
        image_rect,
        egui::Image::from_texture(texture)
            .uv(uv_rect)
            .fit_to_exact_size(image_rect.size())
            .maintain_aspect_ratio(keep_aspect)
            .sense(egui::Sense::click_and_drag()),
    );

    // Overlay title on top-left so we don't sacrifice usable view space.
    painter.text(
        Pos2::new(panel_rect.left() + 8.0, panel_rect.top() + 6.0),
        egui::Align2::LEFT_TOP,
        title,
        egui::FontId::proportional(14.0),
        egui::Color32::WHITE,
    );

    if let Some([dx, dy, dz, _]) = dims {
        let (u, v) = match axis {
            SliceAxis::Sagittal => (
                norm(cursor.y, dy.saturating_sub(1)),
                1.0 - norm(cursor.z, dz.saturating_sub(1)),
            ),
            SliceAxis::Coronal => (
                norm(cursor.x, dx.saturating_sub(1)),
                1.0 - norm(cursor.z, dz.saturating_sub(1)),
            ),
            SliceAxis::Axial => (
                norm(cursor.x, dx.saturating_sub(1)),
                1.0 - norm(cursor.y, dy.saturating_sub(1)),
            ),
        };

        let x = image_rect.left() + u * image_rect.width();
        let y = image_rect.top() + v * image_rect.height();
        let stroke = Stroke::new(1.0, egui::Color32::from_rgb(240, 64, 64));
        painter.line_segment(
            [
                Pos2::new(x, image_rect.top()),
                Pos2::new(x, image_rect.bottom()),
            ],
            stroke,
        );
        painter.line_segment(
            [
                Pos2::new(image_rect.left(), y),
                Pos2::new(image_rect.right(), y),
            ],
            stroke,
        );
    }

    if (image_response.clicked() || image_response.dragged())
        && let Some(pos) = image_response.interact_pointer_pos()
        && image_rect.contains(pos)
    {
        let u = ((pos.x - image_rect.left()) / image_rect.width()).clamp(0.0, 1.0);
        let v = ((pos.y - image_rect.top()) / image_rect.height()).clamp(0.0, 1.0);
        return PanelInteraction {
            hit: Some((axis, u, v)),
            toggle_focus: if image_response.double_clicked() {
                Some(axis)
            } else {
                None
            },
        };
    }

    PanelInteraction {
        hit: None,
        toggle_focus: if image_response.double_clicked() {
            Some(axis)
        } else {
            None
        },
    }
}

fn fit_rect_preserve_aspect(bounds: egui::Rect, content: Vec2) -> egui::Rect {
    let scale = (bounds.width() / content.x).min(bounds.height() / content.y);
    let size = content * scale.max(0.001);
    egui::Rect::from_center_size(bounds.center(), size)
}

fn uv_for_fill_crop(view_size: Vec2, content_size: Vec2) -> egui::Rect {
    let view_aspect = view_size.x / view_size.y.max(f32::EPSILON);
    let content_aspect = content_size.x / content_size.y.max(f32::EPSILON);

    if content_aspect > view_aspect {
        // content is wider: crop left/right
        let shown = (view_aspect / content_aspect).clamp(0.0, 1.0);
        let margin = (1.0 - shown) * 0.5;
        egui::Rect::from_min_max(Pos2::new(margin, 0.0), Pos2::new(1.0 - margin, 1.0))
    } else {
        // content is taller: crop top/bottom
        let shown = (content_aspect / view_aspect).clamp(0.0, 1.0);
        let margin = (1.0 - shown) * 0.5;
        egui::Rect::from_min_max(Pos2::new(0.0, margin), Pos2::new(1.0, 1.0 - margin))
    }
}

fn norm(idx: usize, max: usize) -> f32 {
    if max == 0 {
        0.0
    } else {
        idx as f32 / max as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_rect_preserves_aspect_ratio() {
        let bounds = egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 200.0));
        let rect = fit_rect_preserve_aspect(bounds, Vec2::new(100.0, 100.0));
        assert!((rect.width() - 200.0).abs() < 0.001);
        assert!((rect.height() - 200.0).abs() < 0.001);
    }

    #[test]
    fn norm_handles_zero_max() {
        assert_eq!(norm(0, 0), 0.0);
        assert_eq!(norm(3, 0), 0.0);
    }

    #[test]
    fn fill_crop_uv_stays_in_bounds() {
        let uv = uv_for_fill_crop(Vec2::new(200.0, 100.0), Vec2::new(100.0, 100.0));
        assert!(uv.left() >= 0.0 && uv.right() <= 1.0);
        assert!(uv.top() >= 0.0 && uv.bottom() <= 1.0);
        assert!(uv.width() <= 1.0 && uv.height() <= 1.0);
    }
}
