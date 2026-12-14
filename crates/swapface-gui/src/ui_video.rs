use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crossbeam_channel::{Receiver, Sender};
use egui::{Color32, RichText};
use swapface_core::{
    AppSettingsPayload, GalleryStore, ProfileConfig, SwapEngine, SwapParams,
};
use swapface_video::{start_video_job, JobEvent, JobStage, VideoSwapRequest};

use crate::platform::{open_path_with_shell, reveal_in_explorer, OpenPathResult};
use crate::presets::{
    derive_swapped_output_path, describe_video_quality_crf, format_time_mmss, NVENC_PRESETS,
    X264_PRESETS,
};
use crate::state::{
    build_face_mappings, SourceVaultEntry, VideoJobUiState, VideoTabState,
};
use crate::theme::{
    alert_banner, badge, card_frame, inset_frame, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN,
    ACCENT_EMERALD, ACCENT_RED, BG_ELEVATED, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY,
};
use crate::ui_shared::render_people_found_bar;
use crate::worker::WorkerCommand;

pub fn render_video_workspace(
    ui: &mut egui::Ui,
    state: &mut VideoTabState,
    ready: bool,
    settings: &AppSettingsPayload,
    profile: &ProfileConfig,
    params: &mut SwapParams,
    source_vault: &[SourceVaultEntry],
    active_vault_idx: Option<usize>,
    engine: Option<&Arc<Mutex<SwapEngine>>>,
    gallery: Option<&Arc<GalleryStore>>,
    worker_tx: &Sender<WorkerCommand>,
    job_event_tx: &Sender<JobEvent>,
    job_event_rx: &mut Option<Receiver<JobEvent>>,
) {
    let active_source = active_vault_idx.and_then(|i| source_vault.get(i));
    let active_source_id = active_source.map(|e| e.source_id.as_str());
    let active_source_face_idx = active_source.map(|e| e.selected_face_index).unwrap_or(0);
    let active_source_label = active_source.map(|e| e.label.as_str());

    ui.label(
        RichText::new("2. Swap Video")
            .size(16.0)
            .strong()
            .color(TEXT_PRIMARY),
    );
    ui.label(
        RichText::new(
            "Pick a video clip, optionally trim the scene, and render cleanly on your device",
        )
        .size(12.0)
        .color(TEXT_SECONDARY),
    );

    egui::ScrollArea::vertical()
        .id_salt("video_workspace_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // File Paths + Probe + Trim Card
            card_frame().show(ui, |ui| {
                ui.columns(2, |cols| {
                    // Left column: Video Clip
                    cols[0].vertical(|ui| {
                        ui.label(
                            RichText::new("Video Clip")
                                .size(11.5)
                                .color(TEXT_SECONDARY),
                        );
                        ui.horizontal(|ui| {
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut state.input_path)
                                    .hint_text("Choose a video (.mp4, .ts, .mkv, .mov)...")
                                    .desired_width((ui.available_width() - 132.0).max(120.0)),
                            );
                            if resp.changed() && !state.input_path.trim().is_empty() {
                                if state.output_path.trim().is_empty()
                                    || state.output_path.trim() == state.last_auto_output
                                {
                                    let derived = derive_swapped_output_path(
                                        Path::new(state.input_path.trim()),
                                        Some(Path::new(&settings.output_dir)),
                                    );
                                    let d_str = derived.to_string_lossy().into_owned();
                                    state.output_path = d_str.clone();
                                    state.last_auto_output = d_str;
                                }
                            }
                            if ui.button("Browse").clicked() {
                                if let Some(picked) = rfd::FileDialog::new()
                                    .set_title("Choose Video")
                                    .add_filter(
                                        "Video Files",
                                        &[
                                            "mp4", "ts", "m2ts", "mts", "mov", "mkv", "avi",
                                            "webm", "m4v",
                                        ],
                                    )
                                    .pick_file()
                                {
                                    let p_str = picked.to_string_lossy().into_owned();
                                    state.input_path = p_str.clone();
                                    if state.output_path.trim().is_empty()
                                        || state.output_path.trim() == state.last_auto_output
                                    {
                                        let derived = derive_swapped_output_path(
                                            &picked,
                                            Some(Path::new(&settings.output_dir)),
                                        );
                                        let d_str = derived.to_string_lossy().into_owned();
                                        state.output_path = d_str.clone();
                                        state.last_auto_output = d_str;
                                    }
                                    if ready {
                                        state.probing = true;
                                        state.error = None;
                                        let _ = worker_tx.send(WorkerCommand::ProbeVideo {
                                            path: picked,
                                            detect_thresh: params.face_detection_threshold,
                                        });
                                    }
                                }
                            }
                            if ui
                                .add_enabled(
                                    ready && !state.input_path.trim().is_empty() && !state.probing,
                                    egui::Button::new(if state.probing {
                                        "Loading..."
                                    } else {
                                        "Load"
                                    }),
                                )
                                .clicked()
                            {
                                state.probing = true;
                                state.error = None;
                                let _ = worker_tx.send(WorkerCommand::ProbeVideo {
                                    path: PathBuf::from(state.input_path.trim()),
                                    detect_thresh: params.face_detection_threshold,
                                });
                            }
                        });
                    });

                    // Right column: Save To
                    cols[1].vertical(|ui| {
                        ui.label(RichText::new("Save To").size(11.5).color(TEXT_SECONDARY));
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::TextEdit::singleline(&mut state.output_path)
                                    .hint_text(format!(
                                        "Auto-saves into {}",
                                        settings.output_dir
                                    ))
                                    .desired_width((ui.available_width() - 82.0).max(120.0)),
                            );
                            if ui.button("Save As").clicked() {
                                let default_path = if !state.output_path.trim().is_empty() {
                                    PathBuf::from(state.output_path.trim())
                                } else if !state.input_path.trim().is_empty() {
                                    derive_swapped_output_path(
                                        Path::new(state.input_path.trim()),
                                        Some(Path::new(&settings.output_dir)),
                                    )
                                } else {
                                    PathBuf::from(&settings.output_dir).join("swapped_video.mp4")
                                };
                                let mut dlg = rfd::FileDialog::new()
                                    .set_title("Save Swapped Video")
                                    .add_filter("MP4 Video", &["mp4"])
                                    .add_filter("MPEG-TS Video", &["ts", "m2ts"])
                                    .add_filter("Matroska / QuickTime", &["mkv", "mov"]);
                                if let Some(dir) = default_path.parent() {
                                    dlg = dlg.set_directory(dir);
                                }
                                if let Some(fname) =
                                    default_path.file_name().and_then(|s| s.to_str())
                                {
                                    dlg = dlg.set_file_name(fname);
                                }
                                if let Some(picked) = dlg.save_file() {
                                    state.output_path = picked.to_string_lossy().into_owned();
                                }
                            }
                        });
                        ui.label(
                            RichText::new(format!(
                                "Default destination: {}",
                                settings.output_dir
                            ))
                            .size(10.5)
                            .color(TEXT_MUTED),
                        );
                    });
                });

                // Probe Info & Trim Scrubber
                if let Some(info) = state.probe_info.clone() {
                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(4.0);

                    let has_preview = state.seek_preview_tex.is_some();
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            let left_w = if has_preview {
                                (ui.available_width() - 240.0).max(260.0)
                            } else {
                                ui.available_width()
                            };
                            ui.set_width(left_w);

                            ui.horizontal_wrapped(|ui| {
                                badge(
                                    ui,
                                    &format!("{}x{}", info.width, info.height),
                                    ACCENT_CYAN,
                                    Color32::from_rgba_unmultiplied(0, 212, 255, 25),
                                    Color32::from_rgba_unmultiplied(0, 212, 255, 90),
                                );
                                badge(
                                    ui,
                                    &format!("{:.1} fps · {}", info.fps, format_time_mmss(info.duration_s)),
                                    TEXT_PRIMARY,
                                    BG_ELEVATED,
                                    BORDER_SUBTLE,
                                );
                                badge(
                                    ui,
                                    if info.has_audio {
                                        "With Audio"
                                    } else {
                                        "Muted"
                                    },
                                    if info.has_audio {
                                        ACCENT_EMERALD
                                    } else {
                                        TEXT_MUTED
                                    },
                                    BG_ELEVATED,
                                    BORDER_SUBTLE,
                                );
                            });

                            ui.add_space(4.0);
                            let max_dur = info.duration_s.max(0.1);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(if state.seek_pending {
                                        "Preview Frame (updating...)"
                                    } else {
                                        "Preview Frame"
                                    })
                                    .size(11.5)
                                    .color(TEXT_SECONDARY),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        ui.label(
                                            RichText::new(format_time_mmss(state.seek_time_s))
                                                .size(11.5)
                                                .monospace()
                                                .color(ACCENT_CYAN),
                                        );
                                    },
                                );
                            });

                            let seek_resp = ui.add(
                                egui::Slider::new(&mut state.seek_time_s, 0.0..=max_dur)
                                    .step_by(0.1)
                                    .show_value(false),
                            );
                            if seek_resp.drag_stopped()
                                || (seek_resp.changed() && !seek_resp.dragged())
                            {
                                if ready && !state.input_path.trim().is_empty() {
                                    state.seek_pending = true;
                                    let _ = worker_tx.send(WorkerCommand::SeekVideoFrame {
                                        path: PathBuf::from(state.input_path.trim()),
                                        time_s: state.seek_time_s,
                                        detect_thresh: params.face_detection_threshold,
                                    });
                                }
                            }

                            // Trim Start / End Sliders in MM:SS.d
                            let mut t_start = state.options.trim_start_s.unwrap_or(0.0);
                            let mut t_end = state.options.trim_end_s.unwrap_or(max_dur);

                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "Start ({})",
                                        format_time_mmss(t_start)
                                    ))
                                    .size(11.5)
                                    .color(TEXT_SECONDARY),
                                );
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut t_start,
                                            0.0..=(t_end - 0.1).max(0.0),
                                        )
                                        .step_by(0.1)
                                        .show_value(false),
                                    )
                                    .changed()
                                {
                                    state.options.trim_start_s = Some(t_start);
                                }
                                if ui
                                    .small_button("In")
                                    .on_hover_text("Set start to current frame")
                                    .clicked()
                                {
                                    state.options.trim_start_s =
                                        Some(state.seek_time_s.min((t_end - 0.1).max(0.0)));
                                }
                            });

                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("End ({})", format_time_mmss(t_end)))
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut t_end,
                                            (t_start + 0.1).min(max_dur)..=max_dur,
                                        )
                                        .step_by(0.1)
                                        .show_value(false),
                                    )
                                    .changed()
                                {
                                    state.options.trim_end_s = Some(t_end);
                                }
                                if ui
                                    .small_button("Out")
                                    .on_hover_text("Set end to current frame")
                                    .clicked()
                                {
                                    state.options.trim_end_s =
                                        Some(state.seek_time_s.max((t_start + 0.1).min(max_dur)));
                                }
                                if ui.small_button("Full Clip").clicked() {
                                    state.options.trim_start_s = None;
                                    state.options.trim_end_s = None;
                                }
                            });
                        });

                        if let Some(tex) = &state.seek_preview_tex {
                            inset_frame().show(ui, |ui| {
                                ui.set_width(220.0);
                                ui.set_height(132.0);
                                ui.centered_and_justified(|ui| {
                                    ui.add(
                                        egui::Image::new(tex)
                                            .max_size(egui::vec2(212.0, 124.0))
                                            .corner_radius(6.0),
                                    );
                                });
                            });
                        }
                    });
                }

                // Action Row + Options
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut state.options.keep_audio, "Keep Audio");
                    ui.checkbox(&mut state.options.upscale_2x, "Double Clarity (2x HD)");
                    let arrow = if state.export_options_open { "v" } else { ">" };
                    if ui
                        .button(format!("{arrow} Video Quality & Options"))
                        .clicked()
                    {
                        state.export_options_open = !state.export_options_open;
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let is_running = state
                            .active_job
                            .as_ref()
                            .map(|j| {
                                matches!(
                                    j.stage,
                                    JobStage::Queued | JobStage::Processing | JobStage::Finalizing
                                )
                            })
                            .unwrap_or(false);

                        if is_running {
                            if ui
                                .add(
                                    egui::Button::new(
                                        RichText::new("Cancel").strong().color(Color32::WHITE),
                                    )
                                    .fill(ACCENT_RED),
                                )
                                .clicked()
                            {
                                if let Some(ref handle) = state.active_handle {
                                    handle.cancel();
                                }
                            }
                        } else {
                            let start_btn = egui::Button::new(
                                RichText::new("Start Video Swap")
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(ACCENT_BLUE);
                            if ui.add_enabled(ready, start_btn).clicked() {
                                start_video_swap_from_ui(
                                    state,
                                    settings,
                                    params,
                                    source_vault,
                                    active_source_id,
                                    active_source_face_idx,
                                    active_source_label,
                                    engine,
                                    gallery,
                                    job_event_tx,
                                    job_event_rx,
                                );
                            }
                        }
                    });
                });

                // Collapsible Video Quality & Options
                if state.export_options_open {
                    ui.add_space(6.0);
                    ui.separator();
                    ui.columns(2, |cols| {
                        cols[0].vertical(|ui| {
                            ui.label(
                                RichText::new("Processing Method")
                                    .size(11.5)
                                    .color(TEXT_SECONDARY),
                            );
                            let codec_label = if state.options.codec == "h264_nvenc" {
                                "Graphics Card (Much Faster)"
                            } else {
                                "Main Processor (Backup)"
                            };
                            egui::ComboBox::from_id_salt("video_codec_combo")
                                .width(ui.available_width())
                                .selected_text(codec_label)
                                .show_ui(ui, |ui| {
                                    if ui
                                        .selectable_label(
                                            state.options.codec == "h264_nvenc",
                                            "Graphics Card (Much Faster)",
                                        )
                                        .clicked()
                                    {
                                        state.options.codec = "h264_nvenc".to_string();
                                        state.options.use_hw_encode = true;
                                        state.options.preset = "p4".to_string();
                                    }
                                    if ui
                                        .selectable_label(
                                            state.options.codec == "libx264",
                                            "Main Processor (Backup)",
                                        )
                                        .clicked()
                                    {
                                        state.options.codec = "libx264".to_string();
                                        state.options.use_hw_encode = false;
                                        state.options.preset = "veryfast".to_string();
                                    }
                                });

                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new("Saved Video Quality")
                                        .size(11.5)
                                        .color(TEXT_SECONDARY),
                                );
                                ui.label(
                                    RichText::new(describe_video_quality_crf(
                                        state.options.cq_or_crf,
                                    ))
                                    .size(11.0)
                                    .color(ACCENT_CYAN),
                                );
                            });
                            let mut crf = state.options.cq_or_crf as i32;
                            if ui
                                .add(egui::Slider::new(&mut crf, 14..=32).show_value(true))
                                .changed()
                            {
                                state.options.cq_or_crf = crf as u32;
                            }
                        });

                        cols[1].vertical(|ui| {
                            ui.label(
                                RichText::new("Saving Speed vs Detail")
                                    .size(11.5)
                                    .color(TEXT_SECONDARY),
                            );
                            let presets = if state.options.codec == "h264_nvenc" {
                                NVENC_PRESETS
                            } else {
                                X264_PRESETS
                            };
                            let preset_label = presets
                                .iter()
                                .find(|(v, _)| *v == state.options.preset)
                                .map(|(_, l)| *l)
                                .unwrap_or(state.options.preset.as_str());
                            egui::ComboBox::from_id_salt("video_preset_combo")
                                .width(ui.available_width())
                                .selected_text(preset_label)
                                .show_ui(ui, |ui| {
                                    for (val, label) in presets {
                                        if ui
                                            .selectable_label(state.options.preset == *val, *label)
                                            .clicked()
                                        {
                                            state.options.preset = (*val).to_string();
                                        }
                                    }
                                });

                            ui.add_space(4.0);
                            ui.label(
                                RichText::new("Frame Rate Limit (optional)")
                                    .size(11.5)
                                    .color(TEXT_SECONDARY),
                            );
                            if ui
                                .add(
                                    egui::TextEdit::singleline(&mut state.fps_limit_text)
                                        .hint_text("Keep original speed"),
                                )
                                .changed()
                            {
                                state.options.fps_limit =
                                    state.fps_limit_text.trim().parse::<f64>().ok().filter(|&v| v > 0.0);
                            }
                        });
                    });

                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(&mut state.options.nvenc_hq, "Extra Crisp Video Details");
                        ui.add_enabled_ui(profile.restorer_allowed, |ui| {
                            ui.checkbox(&mut params.restoration_enabled, "Crisp Face Sharpness");
                        });
                        ui.checkbox(&mut state.options.live_preview, "Watch Live Preview");
                        ui.checkbox(&mut state.options.auto_rotate, "Fix Sideways Phone Video");
                        ui.checkbox(&mut state.options.use_hw_decode, "Fast Video Reader");
                    });
                }
            });

            ui.add_space(8.0);

            // People Found Slot Mapping Bar
            render_people_found_bar(
                ui,
                "video_people_bar",
                &state.target_faces,
                &mut state.slot_assignments,
                source_vault,
                active_source_label,
                state.seek_pending || state.probing,
                ready && !state.input_path.trim().is_empty(),
                &mut || {
                    state.seek_pending = true;
                    let _ = worker_tx.send(WorkerCommand::SeekVideoFrame {
                        path: PathBuf::from(state.input_path.trim()),
                        time_s: state.seek_time_s,
                        detect_thresh: params.face_detection_threshold,
                    });
                },
            );

            if let Some(err) = &state.error {
                ui.add_space(8.0);
                alert_banner(ui, err, true);
            }

            // Job Progress + Live Preview + Open Video / Show in Folder
            if let Some(job) = state.active_job.as_mut() {
                ui.add_space(8.0);
                card_frame().show(ui, |ui| {
                    let has_live = state.live_preview_tex.is_some();
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            let left_w = if has_live {
                                (ui.available_width() - 250.0).max(260.0)
                            } else {
                                ui.available_width()
                            };
                            ui.set_width(left_w);

                            ui.horizontal_wrapped(|ui| {
                                ui.label(
                                    RichText::new("Video Progress")
                                        .size(13.0)
                                        .strong()
                                        .color(TEXT_PRIMARY),
                                );
                                let (lbl, fg) = match job.stage {
                                    JobStage::Completed => ("Done!", ACCENT_EMERALD),
                                    JobStage::Finalizing => ("Finalizing...", ACCENT_CYAN),
                                    JobStage::Processing => ("Swapping...", ACCENT_CYAN),
                                    JobStage::Queued => ("Starting...", ACCENT_CYAN),
                                    JobStage::Cancelled => ("Cancelled", ACCENT_AMBER),
                                    JobStage::Failed => ("Stopped", ACCENT_RED),
                                };
                                badge(
                                    ui,
                                    lbl,
                                    fg,
                                    BG_ELEVATED,
                                    fg,
                                );

                                if job.stage == JobStage::Completed {
                                    if let Some(out_path) = job.output_path.clone() {
                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                if ui.button("Show in Folder").clicked() {
                                                    if let Err(e) = reveal_in_explorer(&out_path) {
                                                        job.shell_open_notice = Some(e);
                                                    }
                                                }
                                                let open_btn = egui::Button::new(
                                                    RichText::new("Open Video")
                                                        .strong()
                                                        .color(Color32::WHITE),
                                                )
                                                .fill(ACCENT_BLUE);
                                                if ui.add(open_btn).clicked() {
                                                    match open_path_with_shell(&out_path) {
                                                        OpenPathResult::Opened => {
                                                            job.shell_open_notice = None;
                                                        }
                                                        OpenPathResult::NoAssociation {
                                                            message,
                                                            ..
                                                        } => {
                                                            job.shell_open_notice = Some(message);
                                                        }
                                                        OpenPathResult::Failed(msg) => {
                                                            job.shell_open_notice = Some(msg);
                                                        }
                                                    }
                                                }
                                            },
                                        );
                                    }
                                }
                            });

                            ui.add_space(6.0);
                            let frac = (job.progress_pct / 100.0).clamp(0.0, 1.0);
                            let bar = egui::ProgressBar::new(frac)
                                .desired_height(10.0)
                                .fill(match job.stage {
                                    JobStage::Failed => ACCENT_RED,
                                    JobStage::Completed => ACCENT_EMERALD,
                                    _ => ACCENT_CYAN,
                                });
                            ui.add(bar);

                            ui.horizontal(|ui| {
                                let status_line = if job.stage == JobStage::Finalizing
                                    && !job.status_message.is_empty()
                                {
                                    format!(
                                        "{:.1}% · {}",
                                        job.progress_pct, job.status_message
                                    )
                                } else if job.total_frames > 0 {
                                    format!(
                                        "{} / {} frames ({:.1}%)",
                                        job.processed_frames, job.total_frames, job.progress_pct
                                    )
                                } else {
                                    format!("{:.1}%", job.progress_pct)
                                };
                                ui.label(
                                    RichText::new(status_line)
                                        .size(11.5)
                                        .monospace()
                                        .color(TEXT_SECONDARY),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if job.fps > 0.0 && job.stage == JobStage::Processing {
                                            ui.label(
                                                RichText::new(format!("{:.2} fps", job.fps))
                                                    .size(11.5)
                                                    .monospace()
                                                    .color(ACCENT_CYAN),
                                            );
                                        }
                                    },
                                );
                            });

                            if let Some(ref out_p) = job.output_path {
                                let prefix = if job.stage == JobStage::Completed {
                                    "Saved: "
                                } else {
                                    "Will save to: "
                                };
                                ui.label(
                                    RichText::new(format!("{prefix}{}", out_p.display()))
                                        .size(11.0)
                                        .monospace()
                                        .color(TEXT_MUTED),
                                );
                            }

                            if let Some(ref notice) = job.shell_open_notice {
                                ui.add_space(4.0);
                                alert_banner(ui, notice, false);
                            }

                            if let Some(ref err) = job.error {
                                ui.add_space(4.0);
                                alert_banner(ui, err, true);
                            }
                        });

                        if let Some(tex) = &state.live_preview_tex {
                            inset_frame().show(ui, |ui| {
                                ui.set_width(236.0);
                                ui.set_height(145.0);
                                ui.centered_and_justified(|ui| {
                                    ui.add(
                                        egui::Image::new(tex)
                                            .max_size(egui::vec2(228.0, 138.0))
                                            .corner_radius(6.0),
                                    );
                                });
                            });
                        }
                    });
                });
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn start_video_swap_from_ui(
    state: &mut VideoTabState,
    settings: &AppSettingsPayload,
    params: &SwapParams,
    source_vault: &[SourceVaultEntry],
    active_source_id: Option<&str>,
    active_source_face_idx: usize,
    active_source_label: Option<&str>,
    engine: Option<&Arc<Mutex<SwapEngine>>>,
    gallery: Option<&Arc<GalleryStore>>,
    job_event_tx: &Sender<JobEvent>,
    job_event_rx: &mut Option<Receiver<JobEvent>>,
) {
    let mappings = build_face_mappings(
        &state.target_faces,
        &state.slot_assignments,
        source_vault,
        active_source_id,
        active_source_face_idx,
    );
    let has_mapped_source = mappings.iter().any(|m| m.source_id.is_some());
    if active_source_id.is_none() && !has_mapped_source {
        state.error = Some("Upload or select a face on the left first.".to_string());
        return;
    }
    if state.input_path.trim().is_empty() {
        state.error = Some("Choose an input video clip first.".to_string());
        return;
    }
    let in_path = PathBuf::from(state.input_path.trim());
    let out_path = if state.output_path.trim().is_empty() {
        let derived =
            derive_swapped_output_path(&in_path, Some(Path::new(&settings.output_dir)));
        state.output_path = derived.to_string_lossy().into_owned();
        state.last_auto_output = state.output_path.clone();
        derived
    } else {
        PathBuf::from(state.output_path.trim())
    };

    let Some(eng) = engine else {
        state.error = Some("Engine is still getting ready.".to_string());
        return;
    };

    let mut opts = state.options.clone();
    if let Some(info) = &state.probe_info {
        if opts.trim_start_s.unwrap_or(0.0) <= 0.05 {
            opts.trim_start_s = None;
        }
        if opts.trim_end_s.unwrap_or(info.duration_s) >= info.duration_s - 0.05 {
            opts.trim_end_s = None;
        }
    }

    let (tx, rx) = crossbeam_channel::unbounded::<JobEvent>();
    let _ = job_event_tx;

    match start_video_job(
        Arc::clone(eng),
        gallery.cloned(),
        VideoSwapRequest {
            input_path: in_path,
            output_path: out_path.clone(),
            source_id: active_source_id.map(str::to_string),
            source_face_index: active_source_face_idx,
            swap_params: params.clone(),
            face_mappings: mappings,
            video_options: opts,
            source_label: active_source_label.map(str::to_string),
        },
        tx,
    ) {
        Ok(handle) => {
            state.error = None;
            state.live_preview_tex = None;
            state.active_handle = Some(handle);
            state.active_job = Some(VideoJobUiState {
                stage: JobStage::Queued,
                progress_pct: 0.0,
                output_path: Some(out_path),
                ..Default::default()
            });
            *job_event_rx = Some(rx);
        }
        Err(err) => {
            state.error = Some(err.to_string());
        }
    }
}
