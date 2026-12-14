use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crossbeam_channel::{Receiver, Sender};
use egui::{Color32, Pos2, Rect, RichText, Sense, Stroke};
use swapface_core::{AppSettingsPayload, GalleryStore, SwapEngine, SwapParams};
use swapface_video::{
    start_batch_job, BatchSwapRequest, ImageSwapRequest, JobEvent, JobStage,
};

use crate::platform::{open_path_with_shell, reveal_in_explorer, OpenPathResult};
use crate::presets::derive_swapped_image_output_path;
use crate::state::{
    build_face_mappings, CompareView, PhotoSubTab, PhotoTabState, SourceVaultEntry,
    VideoJobUiState,
};
use crate::theme::{
    alert_banner, badge, card_frame, inset_frame, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN,
    ACCENT_EMERALD, ACCENT_RED, BG_ELEVATED, BG_INSET, BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui_shared::render_people_found_bar;
use crate::worker::WorkerCommand;

pub fn render_photo_workspace(
    ui: &mut egui::Ui,
    state: &mut PhotoTabState,
    ready: bool,
    settings: &AppSettingsPayload,
    params: &SwapParams,
    source_vault: &[SourceVaultEntry],
    active_vault_idx: Option<usize>,
    engine: Option<&Arc<Mutex<SwapEngine>>>,
    gallery: Option<&Arc<GalleryStore>>,
    worker_tx: &Sender<WorkerCommand>,
    batch_event_rx: &mut Option<Receiver<JobEvent>>,
) {
    let active_source = active_vault_idx.and_then(|i| source_vault.get(i));
    let active_source_id = active_source.map(|e| e.source_id.as_str());
    let active_source_face_idx = active_source.map(|e| e.selected_face_index).unwrap_or(0);
    let active_source_label = active_source.map(|e| e.label.as_str());

    if state.batch_output_dir.trim().is_empty() && !settings.output_dir.trim().is_empty() {
        state.batch_output_dir = settings.output_dir.clone();
    }

    ui.horizontal_wrapped(|ui| {
        ui.vertical(|ui| {
            ui.label(
                RichText::new("2. Swap Photo")
                    .size(16.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                RichText::new(
                    "Drop a target photo to swap faces or process a whole folder at once",
                )
                .size(12.0)
                .color(TEXT_SECONDARY),
            );
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for (sub, label) in [
                (PhotoSubTab::Batch, "Folder of Photos"),
                (PhotoSubTab::Single, "One Photo"),
            ] {
                let active = state.sub_tab == sub;
                let btn = egui::Button::new(
                    RichText::new(label)
                        .size(12.0)
                        .color(if active { Color32::WHITE } else { TEXT_SECONDARY }),
                )
                .fill(if active { ACCENT_BLUE } else { BG_ELEVATED });
                if ui.add(btn).clicked() {
                    state.sub_tab = sub;
                }
            }
        });
    });

    match state.sub_tab {
        PhotoSubTab::Single => {
            render_single_photo(
                ui,
                state,
                ready,
                settings,
                params,
                source_vault,
                active_source_id,
                active_source_face_idx,
                active_source_label,
                worker_tx,
            );
        }
        PhotoSubTab::Batch => {
            render_batch_folder(
                ui,
                state,
                ready,
                params,
                source_vault,
                active_source_id,
                active_source_face_idx,
                active_source_label,
                engine,
                gallery,
                batch_event_rx,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_single_photo(
    ui: &mut egui::Ui,
    state: &mut PhotoTabState,
    ready: bool,
    settings: &AppSettingsPayload,
    params: &SwapParams,
    source_vault: &[SourceVaultEntry],
    active_source_id: Option<&str>,
    active_source_face_idx: usize,
    active_source_label: Option<&str>,
    worker_tx: &Sender<WorkerCommand>,
) {
    egui::ScrollArea::vertical()
        .id_salt("photo_single_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            card_frame().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Choose Photo").clicked() {
                        if let Some(picked) = rfd::FileDialog::new()
                            .set_title("Choose Target Photo")
                            .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp"])
                            .pick_file()
                        {
                            state.target_path = picked.to_string_lossy().into_owned();
                            state.output_path = derive_swapped_image_output_path(
                                &picked,
                                Some(Path::new(&settings.output_dir)),
                            )
                            .to_string_lossy()
                            .into_owned();
                            state.after_tex = None;
                            state.saved_output_path = None;
                            state.error = None;
                            state.shell_open_notice = None;
                            if ready {
                                state.analyzing_target = true;
                                let _ = worker_tx.send(WorkerCommand::AnalyzeTargetPhoto {
                                    path: picked,
                                    detect_thresh: params.face_detection_threshold,
                                });
                            }
                        }
                    }

                    if ui.button("Save Location").clicked() {
                        let default_save = if !state.output_path.trim().is_empty() {
                            PathBuf::from(state.output_path.trim())
                        } else if !state.target_path.trim().is_empty() {
                            derive_swapped_image_output_path(
                                Path::new(state.target_path.trim()),
                                Some(Path::new(&settings.output_dir)),
                            )
                        } else {
                            PathBuf::from(&settings.output_dir).join("swapped_photo.png")
                        };
                        let mut dlg = rfd::FileDialog::new()
                            .set_title("Save Swapped Photo As")
                            .add_filter("PNG Image", &["png"])
                            .add_filter("JPEG Image", &["jpg", "jpeg"]);
                        if let Some(dir) = default_save.parent() {
                            dlg = dlg.set_directory(dir);
                        }
                        if let Some(fname) = default_save.file_name().and_then(|s| s.to_str()) {
                            dlg = dlg.set_file_name(fname);
                        }
                        if let Some(picked) = dlg.save_file() {
                            state.output_path = picked.to_string_lossy().into_owned();
                        }
                    }

                    if !state.target_path.is_empty() {
                        let fname = Path::new(&state.target_path)
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or(&state.target_path);
                        ui.label(
                            RichText::new(fname)
                                .size(11.5)
                                .monospace()
                                .color(TEXT_SECONDARY),
                        );
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let swap_btn = egui::Button::new(
                            RichText::new(if state.swapping {
                                "Swapping..."
                            } else {
                                "Swap Photo"
                            })
                            .strong()
                            .color(Color32::WHITE),
                        )
                        .fill(ACCENT_BLUE);
                        let can_swap =
                            ready && !state.target_path.trim().is_empty() && !state.swapping;
                        if ui.add_enabled(can_swap, swap_btn).clicked() {
                            let mappings = build_face_mappings(
                                &state.target_faces,
                                &state.slot_assignments,
                                source_vault,
                                active_source_id,
                                active_source_face_idx,
                            );
                            let has_mapped = mappings.iter().any(|m| m.source_id.is_some());
                            if active_source_id.is_none() && !has_mapped {
                                state.error =
                                    Some("Upload or select a face on the left first.".to_string());
                            } else {
                                let tgt = PathBuf::from(state.target_path.trim());
                                let out = if state.output_path.trim().is_empty() {
                                    let derived = derive_swapped_image_output_path(
                                        &tgt,
                                        Some(Path::new(&settings.output_dir)),
                                    );
                                    state.output_path = derived.to_string_lossy().into_owned();
                                    derived
                                } else {
                                    PathBuf::from(state.output_path.trim())
                                };
                                state.swapping = true;
                                state.error = None;
                                state.shell_open_notice = None;
                                let _ = worker_tx.send(WorkerCommand::SwapSingleImage {
                                    req: ImageSwapRequest {
                                        target_path: tgt,
                                        output_path: Some(out),
                                        source_id: active_source_id.map(str::to_string),
                                        source_face_index: active_source_face_idx,
                                        swap_params: params.clone(),
                                        face_mappings: mappings,
                                        source_label: active_source_label.map(str::to_string),
                                    },
                                });
                            }
                        }

                        if state.before_tex.is_some() && state.after_tex.is_some() {
                            for (mode, lbl) in [
                                (CompareView::ResultOnly, "Result"),
                                (CompareView::SideBySide, "Side by Side"),
                                (CompareView::Split, "Before / After"),
                            ] {
                                let act = state.compare_view == mode;
                                if ui
                                    .selectable_label(act, lbl)
                                    .clicked()
                                {
                                    state.compare_view = mode;
                                }
                            }
                        }
                    });
                });
            });

            if !state.target_faces.is_empty() || state.analyzing_target {
                ui.add_space(6.0);
                render_people_found_bar(
                    ui,
                    "photo_people_bar",
                    &state.target_faces,
                    &mut state.slot_assignments,
                    source_vault,
                    active_source_label,
                    state.analyzing_target,
                    ready && !state.target_path.trim().is_empty(),
                    &mut || {
                        state.analyzing_target = true;
                        let _ = worker_tx.send(WorkerCommand::AnalyzeTargetPhoto {
                            path: PathBuf::from(state.target_path.trim()),
                            detect_thresh: params.face_detection_threshold,
                        });
                    },
                );
            }

            if let Some(err) = &state.error {
                ui.add_space(6.0);
                alert_banner(ui, err, true);
            }

            ui.add_space(8.0);

            // Preview / Interactive Before-After Split Stage
            inset_frame().show(ui, |ui| {
                ui.set_min_height(360.0);
                ui.set_width(ui.available_width());

                match (&state.before_tex, &state.after_tex) {
                    (None, None) => {
                        ui.vertical_centered(|ui| {
                            ui.add_space(120.0);
                            ui.label(
                                RichText::new("Drop a photo here or click Choose Photo")
                                    .size(14.0)
                                    .strong()
                                    .color(TEXT_SECONDARY),
                            );
                            ui.label(
                                RichText::new(
                                    "Pick a face on the left, adjust style on the right, and click Swap Photo.",
                                )
                                .size(11.5)
                                .color(TEXT_MUTED),
                            );
                        });
                    }
                    (Some(before), Some(after)) if state.compare_view == CompareView::Split => {
                        ui.horizontal_wrapped(|ui| {
                            badge(
                                ui,
                                "Before",
                                TEXT_PRIMARY,
                                BG_ELEVATED,
                                BORDER_SUBTLE,
                            );
                            badge(
                                ui,
                                "After",
                                ACCENT_CYAN,
                                Color32::from_rgba_unmultiplied(0, 212, 255, 25),
                                Color32::from_rgba_unmultiplied(0, 212, 255, 90),
                            );
                            ui.label(
                                RichText::new("Drag divider or slider to compare")
                                    .size(11.0)
                                    .color(TEXT_MUTED),
                            );

                            if let Some(saved_p) = state.saved_output_path.clone() {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui.button("Show in Folder").clicked() {
                                            if let Err(e) = reveal_in_explorer(&saved_p) {
                                                state.shell_open_notice = Some(e);
                                            }
                                        }
                                        if ui.button("Open Photo").clicked() {
                                            if let OpenPathResult::Failed(m)
                                            | OpenPathResult::NoAssociation { message: m, .. } =
                                                open_path_with_shell(&saved_p)
                                            {
                                                state.shell_open_notice = Some(m);
                                            }
                                        }
                                    },
                                );
                            }
                        });

                        ui.add_space(6.0);

                        // Draggable interactive Before / After split image
                        let tex_sz = after.size_vec2();
                        let max_w = ui.available_width().max(200.0);
                        let max_h = 390.0f32;
                        let scale = (max_w / tex_sz.x.max(1.0))
                            .min(max_h / tex_sz.y.max(1.0))
                            .min(1.0);
                        let draw_sz = tex_sz * scale;

                        ui.vertical_centered(|ui| {
                            let (rect, resp) =
                                ui.allocate_exact_size(draw_sz, Sense::click_and_drag());
                            if resp.dragged() || resp.clicked() {
                                if let Some(pos) = resp.interact_pointer_pos() {
                                    state.split_ratio =
                                        ((pos.x - rect.left()) / rect.width().max(1.0))
                                            .clamp(0.0, 1.0);
                                }
                            }

                            let split_x = rect.left() + rect.width() * state.split_ratio;
                            let painter = ui.painter_at(rect);

                            // Draw After across full rect
                            painter.image(
                                after.id(),
                                rect,
                                Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );

                            // Draw Before clipped on the left [0..split_ratio]
                            let before_rect = Rect::from_min_max(
                                rect.min,
                                Pos2::new(split_x, rect.max.y),
                            );
                            painter.image(
                                before.id(),
                                before_rect,
                                Rect::from_min_max(
                                    Pos2::new(0.0, 0.0),
                                    Pos2::new(state.split_ratio, 1.0),
                                ),
                                Color32::WHITE,
                            );

                            // Divider line & knob
                            painter.line_segment(
                                [Pos2::new(split_x, rect.top()), Pos2::new(split_x, rect.bottom())],
                                Stroke::new(2.0f32, ACCENT_CYAN),
                            );
                            let knob_center = Pos2::new(split_x, rect.center().y);
                            painter.circle_filled(knob_center, 13.0, BG_INSET);
                            painter.circle_stroke(knob_center, 13.0, Stroke::new(2.0f32, ACCENT_CYAN));
                            painter.text(
                                knob_center,
                                egui::Align2::CENTER_CENTER,
                                "<->",
                                egui::FontId::proportional(10.0),
                                ACCENT_CYAN,
                            );

                            ui.add_space(4.0);
                            ui.add(
                                egui::Slider::new(&mut state.split_ratio, 0.0..=1.0)
                                    .step_by(0.01)
                                    .show_value(false),
                            );
                        });
                    }
                    (Some(before), Some(after)) if state.compare_view == CompareView::SideBySide => {
                        ui.columns(2, |cols| {
                            cols[0].vertical_centered(|ui| {
                                ui.label(RichText::new("ORIGINAL").size(10.5).color(TEXT_MUTED));
                                ui.add(
                                    egui::Image::new(before)
                                        .max_size(egui::vec2(ui.available_width(), 380.0))
                                        .corner_radius(6.0),
                                );
                            });
                            cols[1].vertical_centered(|ui| {
                                ui.label(
                                    RichText::new("SWAPPED PHOTO")
                                        .size(10.5)
                                        .strong()
                                        .color(ACCENT_CYAN),
                                );
                                ui.add(
                                    egui::Image::new(after)
                                        .max_size(egui::vec2(ui.available_width(), 380.0))
                                        .corner_radius(6.0),
                                );
                            });
                        });
                    }
                    (_, Some(after)) => {
                        ui.vertical_centered(|ui| {
                            ui.add(
                                egui::Image::new(after)
                                    .max_size(egui::vec2(ui.available_width(), 400.0))
                                    .corner_radius(6.0),
                            );
                        });
                    }
                    (Some(before), None) => {
                        ui.vertical_centered(|ui| {
                            ui.add(
                                egui::Image::new(before)
                                    .max_size(egui::vec2(ui.available_width(), 400.0))
                                    .corner_radius(6.0),
                            );
                        });
                    }
                }

                if let Some(count) = state.last_faces_swapped {
                    ui.add_space(6.0);
                    ui.separator();
                    ui.horizontal_wrapped(|ui| {
                        badge(
                            ui,
                            &format!(
                                "{count} {} swapped",
                                if count == 1 { "face" } else { "faces" }
                            ),
                            ACCENT_EMERALD,
                            Color32::from_rgba_unmultiplied(16, 185, 129, 28),
                            Color32::from_rgba_unmultiplied(16, 185, 129, 100),
                        );
                        if let Some(ms) = state.last_elapsed_ms {
                            ui.label(
                                RichText::new(format!("Done in {:.2}s", ms / 1000.0))
                                    .size(11.5)
                                    .monospace()
                                    .color(TEXT_MUTED),
                            );
                        }
                        if let Some(ref p) = state.saved_output_path {
                            ui.label(
                                RichText::new(format!("Saved: {}", p.display()))
                                    .size(11.0)
                                    .monospace()
                                    .color(TEXT_SECONDARY),
                            );
                        }
                    });
                }

                if let Some(ref notice) = state.shell_open_notice {
                    ui.add_space(4.0);
                    alert_banner(ui, notice, false);
                }
            });
        });
}

#[allow(clippy::too_many_arguments)]
fn render_batch_folder(
    ui: &mut egui::Ui,
    state: &mut PhotoTabState,
    ready: bool,
    params: &SwapParams,
    source_vault: &[SourceVaultEntry],
    active_source_id: Option<&str>,
    active_source_face_idx: usize,
    active_source_label: Option<&str>,
    engine: Option<&Arc<Mutex<SwapEngine>>>,
    gallery: Option<&Arc<GalleryStore>>,
    batch_event_rx: &mut Option<Receiver<JobEvent>>,
) {
    card_frame().show(ui, |ui| {
        ui.columns(2, |cols| {
            cols[0].vertical(|ui| {
                ui.label(
                    RichText::new("Source Folder")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut state.batch_input_dir)
                            .hint_text("Folder with photos to swap...")
                            .desired_width((ui.available_width() - 80.0).max(120.0)),
                    );
                    if ui.button("Browse").clicked() {
                        if let Some(dir) = rfd::FileDialog::new()
                            .set_title("Choose Source Folder")
                            .pick_folder()
                        {
                            state.batch_input_dir = dir.to_string_lossy().into_owned();
                        }
                    }
                });
            });

            cols[1].vertical(|ui| {
                ui.label(
                    RichText::new("Destination Folder")
                        .size(12.0)
                        .color(TEXT_SECONDARY),
                );
                ui.horizontal(|ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut state.batch_output_dir)
                            .hint_text("Where to save swapped photos...")
                            .desired_width((ui.available_width() - 80.0).max(120.0)),
                    );
                    if ui.button("Browse").clicked() {
                        if let Some(dir) = rfd::FileDialog::new()
                            .set_title("Choose Destination Folder")
                            .pick_folder()
                        {
                            state.batch_output_dir = dir.to_string_lossy().into_owned();
                        }
                    }
                });
            });
        });

        ui.add_space(6.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let running = state
                .batch_job
                .as_ref()
                .map(|j| matches!(j.stage, JobStage::Queued | JobStage::Processing | JobStage::Finalizing))
                .unwrap_or(false);

            if running {
                if ui
                    .add(
                        egui::Button::new(RichText::new("Cancel").strong().color(Color32::WHITE))
                            .fill(ACCENT_RED),
                    )
                    .clicked()
                {
                    if let Some(ref handle) = state.batch_handle {
                        handle.cancel();
                    }
                }
            } else {
                let start_btn = egui::Button::new(
                    RichText::new("Start Folder Swap")
                        .strong()
                        .color(Color32::WHITE),
                )
                .fill(ACCENT_BLUE);
                if ui.add_enabled(ready, start_btn).clicked() {
                    if active_source_id.is_none() {
                        state.batch_error =
                            Some("Upload or select a face on the left first.".to_string());
                    } else if state.batch_input_dir.trim().is_empty()
                        || state.batch_output_dir.trim().is_empty()
                    {
                        state.batch_error = Some(
                            "Choose both a source folder and a destination folder.".to_string(),
                        );
                    } else if let Some(eng) = engine {
                        let mappings = build_face_mappings(
                            &[],
                            &state.slot_assignments,
                            source_vault,
                            active_source_id,
                            active_source_face_idx,
                        );
                        let (tx, rx) = crossbeam_channel::unbounded();
                        let out_dir = PathBuf::from(state.batch_output_dir.trim());
                        match start_batch_job(
                            Arc::clone(eng),
                            gallery.cloned(),
                            BatchSwapRequest {
                                input_dir: PathBuf::from(state.batch_input_dir.trim()),
                                output_dir: out_dir.clone(),
                                source_id: active_source_id.map(str::to_string),
                                source_face_index: active_source_face_idx,
                                swap_params: params.clone(),
                                face_mappings: mappings,
                                source_label: active_source_label.map(str::to_string),
                            },
                            tx,
                        ) {
                            Ok(handle) => {
                                state.batch_error = None;
                                state.batch_handle = Some(handle);
                                state.batch_job = Some(VideoJobUiState {
                                    stage: JobStage::Queued,
                                    progress_pct: 0.0,
                                    output_path: Some(out_dir),
                                    ..Default::default()
                                });
                                *batch_event_rx = Some(rx);
                            }
                            Err(err) => {
                                state.batch_error = Some(err.to_string());
                            }
                        }
                    }
                }
            }
        });
    });

    if let Some(err) = &state.batch_error {
        ui.add_space(6.0);
        alert_banner(ui, err, true);
    }

    if let Some(job) = &state.batch_job {
        ui.add_space(8.0);
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Folder Progress")
                        .size(13.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                let (lbl, fg) = match job.stage {
                    JobStage::Completed => ("Done!", ACCENT_EMERALD),
                    JobStage::Processing | JobStage::Finalizing => ("Swapping...", ACCENT_CYAN),
                    JobStage::Queued => ("Starting...", ACCENT_CYAN),
                    JobStage::Cancelled => ("Cancelled", ACCENT_AMBER),
                    JobStage::Failed => ("Stopped", ACCENT_RED),
                };
                badge(ui, lbl, fg, BG_ELEVATED, BORDER_STRONG);
                if job.stage == JobStage::Completed {
                    if let Some(ref dir) = job.output_path {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.button("Open Folder").clicked() {
                                let _ = reveal_in_explorer(dir);
                            }
                        });
                    }
                }
            });
            ui.add_space(4.0);
            ui.add(egui::ProgressBar::new((job.progress_pct / 100.0).clamp(0.0, 1.0)));
            ui.label(
                RichText::new(format!(
                    "{} / {} photos ({:.1}%)",
                    job.processed_frames, job.total_frames, job.progress_pct
                ))
                .size(11.5)
                .monospace()
                .color(TEXT_SECONDARY),
            );
            if let Some(ref err) = job.error {
                alert_banner(ui, err, true);
            }
        });
    }
}
