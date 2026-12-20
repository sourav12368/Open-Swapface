use std::sync::{Arc, Mutex};

use crossbeam_channel::Sender;
use egui::{Color32, RichText};
use swapface_core::{SwapEngine, SwapParams};
use swapface_video::{start_live_session, LiveSessionConfig, LiveSessionHandle};

use crate::state::{LiveTabState, SourceVaultEntry};
use crate::theme::{
    alert_banner, badge, card_frame, inset_frame, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN,
    ACCENT_EMERALD, ACCENT_RED, BG_ELEVATED, BG_INSET, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY,
};
use crate::worker::WorkerCommand;

const RESOLUTION_PRESETS: &[(&str, u32, u32)] = &[
    ("480p (Faster & Lighter)", 640, 480),
    ("720p (Sharp HD)", 1280, 720),
    ("1080p (Full HD)", 1920, 1080),
];

pub fn render_live_workspace(
    ui: &mut egui::Ui,
    state: &mut LiveTabState,
    ready: bool,
    restorer_allowed: bool,
    params: &mut SwapParams,
    source_vault: &[SourceVaultEntry],
    active_vault_idx: &mut Option<usize>,
    engine: Option<&Arc<Mutex<SwapEngine>>>,
    live_handle: &mut Option<LiveSessionHandle>,
    worker_tx: &Sender<WorkerCommand>,
) {
    let active_source = (*active_vault_idx).and_then(|i| source_vault.get(i));
    let active_source_id = active_source.map(|e| e.source_id.clone());
    let active_source_face_idx = active_source.map(|e| e.selected_face_index).unwrap_or(0);

    ui.horizontal_wrapped(|ui| {
        ui.vertical(|ui| {
            ui.label(
                RichText::new("2. Live Camera")
                    .size(16.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                RichText::new(
                    "Real-time webcam face swap for video calls, streaming, and recording",
                )
                .size(12.0)
                .color(TEXT_SECONDARY),
            );
        });
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button("Video Call Setup").clicked() {
                let _ = worker_tx.send(WorkerCommand::RefreshCameras);
                state.vcam_help_open = true;
            }
            let has_vcam = !state.virtual_cam_backends.is_empty();
            let vcam_lbl = if let Some(first) = state.virtual_cam_backends.first() {
                format!("Virtual Cam Found: {first}")
            } else {
                "Virtual Cam: Not Installed".to_string()
            };
            badge(
                ui,
                &vcam_lbl,
                if has_vcam { ACCENT_CYAN } else { ACCENT_AMBER },
                BG_ELEVATED,
                BORDER_SUBTLE,
            );
        });
    });

    // Control Strip
    card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("Camera:").size(12.0).color(TEXT_SECONDARY));
            let cam_label = state
                .cameras
                .iter()
                .find(|c| c.index == state.selected_camera_idx)
                .map(|c| c.name.clone())
                .unwrap_or_else(|| {
                    if state.cameras.is_empty() {
                        "No Camera Attached".to_string()
                    } else {
                        format!("Camera #{}", state.selected_camera_idx)
                    }
                });

            ui.add_enabled_ui(!state.running, |ui| {
                egui::ComboBox::from_id_salt("live_cam_select")
                    .width(200.0)
                    .selected_text(cam_label)
                    .show_ui(ui, |ui| {
                        if state.cameras.is_empty() {
                            ui.label("No cameras attached");
                        } else {
                            for cam in &state.cameras {
                                if ui
                                    .selectable_label(
                                        state.selected_camera_idx == cam.index,
                                        &cam.name,
                                    )
                                    .clicked()
                                {
                                    state.selected_camera_idx = cam.index;
                                }
                            }
                        }
                    });

                if ui.button("Refresh").clicked() {
                    let _ = worker_tx.send(WorkerCommand::RefreshCameras);
                }

                let res_label = RESOLUTION_PRESETS
                    .get(state.resolution_idx)
                    .map(|r| r.0)
                    .unwrap_or("720p (Sharp HD)");
                egui::ComboBox::from_id_salt("live_res_select")
                    .width(170.0)
                    .selected_text(res_label)
                    .show_ui(ui, |ui| {
                        for (idx, (lbl, _, _)) in RESOLUTION_PRESETS.iter().enumerate() {
                            if ui.selectable_label(state.resolution_idx == idx, *lbl).clicked() {
                                state.resolution_idx = idx;
                            }
                        }
                    });
            });
        });

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui
                .selectable_label(state.mirror, if state.mirror { "Mirror On" } else { "Mirror Off" })
                .clicked()
            {
                state.mirror = !state.mirror;
                if let Some(ref h) = live_handle {
                    h.set_mirror(state.mirror);
                }
            }

            if ui
                .selectable_label(
                    state.paused,
                    if state.paused {
                        "Resume Swap"
                    } else {
                        "Pause Swap"
                    },
                )
                .clicked()
            {
                state.paused = !state.paused;
                if let Some(ref h) = live_handle {
                    h.set_paused(state.paused);
                }
            }

            let mut params_changed = false;
            if ui
                .selectable_label(params.hold_lost_face, "Freeze If No Face")
                .on_hover_text("Hold the last clear swapped frame when the face briefly turns away or hides")
                .clicked()
            {
                params.hold_lost_face = !params.hold_lost_face;
                params_changed = true;
            }
            ui.add_enabled_ui(restorer_allowed, |ui| {
                let enh_on = restorer_allowed && params.restoration_enabled;
                if ui
                    .selectable_label(enh_on, "Face Enhancer")
                    .on_hover_text(if restorer_allowed {
                        "Sharpen face clarity on the live feed (uses more GPU memory)"
                    } else {
                        "Unavailable in Cool & Quiet mode"
                    })
                    .clicked()
                {
                    params.restoration_enabled = !params.restoration_enabled;
                    params_changed = true;
                }
            });
            let shape_on = params.face_structure_strength > 0.05;
            if ui
                .selectable_label(shape_on, "Face Shape")
                .on_hover_text("Match the chosen face's jaw and cheekbone proportions")
                .clicked()
            {
                params.face_structure_strength = if shape_on { 0.0 } else { 0.35 };
                params_changed = true;
            }
            if params_changed {
                if let Some(ref h) = live_handle {
                    h.update_params(params.clone());
                }
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if state.running {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Stop Camera")
                                    .strong()
                                    .color(Color32::WHITE),
                            )
                            .fill(ACCENT_RED),
                        )
                        .clicked()
                    {
                        if let Some(mut h) = live_handle.take() {
                            h.wait();
                        }
                        state.running = false;
                    }
                } else {
                    let can_start = ready && !state.cameras.is_empty();
                    let btn = egui::Button::new(
                        RichText::new("Start Camera")
                            .strong()
                            .color(Color32::WHITE),
                    )
                    .fill(ACCENT_BLUE);
                    if ui.add_enabled(can_start, btn).clicked() {
                        if active_source_id.is_none() {
                            state.error =
                                Some("Upload or select a face on the left first.".to_string());
                        } else if let Some(eng) = engine {
                            let (_, w, h) = RESOLUTION_PRESETS
                                .get(state.resolution_idx)
                                .copied()
                                .unwrap_or(("720p", 1280, 720));
                            let cfg = LiveSessionConfig {
                                camera_index: state.selected_camera_idx,
                                width: w,
                                height: h,
                                mirror: state.mirror,
                                paused: state.paused,
                                source_id: active_source_id.clone(),
                                source_face_index: active_source_face_idx,
                                swap_params: params.clone(),
                                face_mappings: Vec::new(),
                            };
                            match start_live_session(Arc::clone(eng), cfg) {
                                Ok(handle) => {
                                    state.error = None;
                                    state.running = true;
                                    *live_handle = Some(handle);
                                }
                                Err(err) => {
                                    state.error = Some(err.to_string());
                                }
                            }
                        }
                    }
                }
            });
        });
    });

    // Quick Switch Strip
    if !source_vault.is_empty() {
        card_frame().show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(
                    RichText::new("QUICK SWITCH:")
                        .size(10.5)
                        .strong()
                        .color(TEXT_MUTED),
                );
                for (idx, entry) in source_vault.iter().enumerate() {
                    let active = *active_vault_idx == Some(idx);
                    if ui.selectable_label(active, &entry.label).clicked() {
                        *active_vault_idx = Some(idx);
                        if let Some(ref h) = live_handle {
                            h.update_source(
                                Some(entry.source_id.clone()),
                                entry.selected_face_index,
                            );
                        }
                    }
                }
            });
        });
    }

    if let Some(err) = &state.error {
        alert_banner(ui, err, true);
    }

    // Live Preview Canvas + HUD
    inset_frame().show(ui, |ui| {
        ui.set_min_height(360.0);
        ui.set_width(ui.available_width());

        if state.running {
            ui.horizontal_wrapped(|ui| {
                badge(
                    ui,
                    &format!("LIVE · {:.1} FPS", state.fps),
                    ACCENT_EMERALD,
                    Color32::from_rgba_unmultiplied(16, 185, 129, 25),
                    Color32::from_rgba_unmultiplied(16, 185, 129, 95),
                );
                badge(
                    ui,
                    &format!("{:.1} ms", state.latency_ms),
                    ACCENT_CYAN,
                    BG_INSET,
                    BORDER_SUBTLE,
                );
                if state.vram_used_mb > 0.0 {
                    badge(
                        ui,
                        &format!("VRAM {:.0} MiB", state.vram_used_mb),
                        TEXT_PRIMARY,
                        BG_INSET,
                        BORDER_SUBTLE,
                    );
                }
                if state.paused {
                    badge(ui, "Swap Paused", ACCENT_AMBER, BG_INSET, BORDER_SUBTLE);
                }
                if state.mirror {
                    badge(ui, "Mirrored", ACCENT_CYAN, BG_INSET, BORDER_SUBTLE);
                }
            });
        }

        if let Some(tex) = &state.preview_tex {
            ui.vertical_centered(|ui| {
                ui.add(
                    egui::Image::new(tex)
                        .max_size(egui::vec2(ui.available_width(), 380.0))
                        .corner_radius(6.0),
                );
            });
        } else {
            ui.vertical_centered(|ui| {
                ui.add_space(120.0);
                if state.cameras.is_empty() {
                    ui.label(
                        RichText::new("No webcam detected on this computer")
                            .size(14.0)
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    ui.label(
                        RichText::new(
                            "Plug in a USB camera (or start a camera device) and click Refresh.",
                        )
                        .size(11.5)
                        .color(TEXT_MUTED),
                    );
                } else {
                    ui.label(
                        RichText::new("Camera is ready")
                            .size(14.0)
                            .strong()
                            .color(TEXT_SECONDARY),
                    );
                    ui.label(
                        RichText::new("Pick a face on the left, then click Start Camera.")
                            .size(11.5)
                            .color(TEXT_MUTED),
                    );
                }
            });
        }
    });

    // Virtual Camera Setup Info Window (read-only status)
    if state.vcam_help_open {
        let mut open = state.vcam_help_open;
        egui::Window::new("Use in Zoom, Teams or Discord")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ui.ctx(), |ui| {
                ui.set_width(440.0);
                ui.label(
                    RichText::new("Detected Virtual Camera Drivers:")
                        .size(12.0)
                        .strong()
                        .color(TEXT_PRIMARY),
                );
                if state.virtual_cam_backends.is_empty() {
                    ui.label(
                        RichText::new("No virtual camera drivers found on this PC yet.")
                            .size(11.5)
                            .color(TEXT_MUTED),
                    );
                } else {
                    for b in &state.virtual_cam_backends {
                        ui.label(RichText::new(format!("• {b}")).size(11.5).color(ACCENT_CYAN));
                    }
                }
                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "Open Swapface checks for OBS Virtual Camera or UnityCapture on your PC without making system changes. Live preview plays directly inside this window.",
                    )
                    .size(11.5)
                    .color(TEXT_SECONDARY),
                );
                ui.add_space(8.0);
                if ui.button("Close").clicked() {
                    state.vcam_help_open = false;
                }
            });
        if !open {
            state.vcam_help_open = false;
        }
    }
}
