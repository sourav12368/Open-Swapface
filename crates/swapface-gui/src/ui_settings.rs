use std::path::PathBuf;

use crossbeam_channel::Sender;
use egui::{Color32, RichText, Stroke};
use swapface_core::{
    AppConfig, AppSettingsPayload, ColorTransferMode, HardwareReport, LutItem, ModelItem,
    ProfileConfig, ProfileName, SwapParams, APP_VERSION,
};

use crate::platform::{open_path_with_shell, reveal_in_explorer, OpenPathResult};
use crate::presets::{
    describe_face_sensitivity, describe_tracking_steadiness, get_friendly_model_info, LookPresetId,
    COLOR_STYLE_OPTIONS, FEATURE_PACK_GROUPS, SPEED_PROFILE_CARDS,
};
use crate::state::{SettingsModalState, SettingsTab};
use crate::theme::{
    alert_banner, badge, card_frame, inset_frame, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN,
    ACCENT_EMERALD, ACCENT_RED, BG_ELEVATED, BG_INSET, BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui_shared::{plain_slider_row, plain_switch_row, render_swap_look_controls};
use crate::worker::WorkerCommand;

#[allow(clippy::too_many_arguments)]
pub fn render_settings_modal(
    ctx: &egui::Context,
    modal: &mut SettingsModalState,
    config: &AppConfig,
    active_profile: ProfileName,
    profile_config: &ProfileConfig,
    hardware: Option<&HardwareReport>,
    models: &[ModelItem],
    luts: &[LutItem],
    params: &mut SwapParams,
    active_preset: &mut Option<LookPresetId>,
    fine_tune_open: &mut bool,
    worker_tx: &Sender<WorkerCommand>,
) {
    if !modal.open {
        return;
    }

    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        modal.open = false;
        return;
    }

    // Dimmed backdrop
    let screen = ctx.screen_rect();
    egui::Area::new(egui::Id::new("settings_backdrop"))
        .fixed_pos(screen.min)
        .order(egui::Order::Middle)
        .show(ctx, |ui| {
            let resp = ui.allocate_response(screen.size(), egui::Sense::click());
            ui.painter().rect_filled(
                screen,
                0.0,
                Color32::from_rgba_unmultiplied(4, 7, 14, 185),
            );
            if resp.clicked() {
                modal.open = false;
            }
        });

    let mut is_open = modal.open;
    let win_w = (screen.width() - 48.0).clamp(520.0, 940.0);
    let win_h = (screen.height() - 48.0).clamp(400.0, 680.0);

    egui::Window::new("All Settings & Setup")
        .open(&mut is_open)
        .collapsible(false)
        .resizable(false)
        .order(egui::Order::Foreground)
        .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
        .fixed_size(egui::vec2(win_w, win_h))
        .frame(egui::Frame::window(&ctx.style()).fill(crate::theme::BG_PANEL))
        .show(ctx, |ui| {
            ui.label(
                RichText::new("Configure everything in plain English — saved privately on your PC")
                    .size(11.5)
                    .color(TEXT_MUTED),
            );
            ui.add_space(4.0);

            // Navigation Tabs
            let installed_count = models.iter().filter(|m| m.present).count();
            let features_lbl = format!("Installed Features ({installed_count}/{})", models.len());
            ui.horizontal_wrapped(|ui| {
                for (tab, label) in [
                    (SettingsTab::General, "Basics & Saving"),
                    (SettingsTab::FaceLook, "Face & Look"),
                    (SettingsTab::Performance, "Speed & Battery"),
                    (SettingsTab::Tracking, "Face Tracking"),
                    (SettingsTab::Models, features_lbl.as_str()),
                ] {
                    let active = modal.tab == tab;
                    let btn = egui::Button::new(
                        RichText::new(label)
                            .size(12.0)
                            .color(if active { Color32::WHITE } else { TEXT_SECONDARY }),
                    )
                    .fill(if active { ACCENT_BLUE } else { BG_ELEVATED });
                    if ui.add(btn).clicked() {
                        modal.tab = tab;
                        modal.saved_notice = false;
                    }
                }
            });
            ui.separator();

            if let Some(ref err) = modal.error {
                alert_banner(ui, err, true);
                ui.add_space(4.0);
            }

            let body_h = (ui.available_height() - 46.0).max(200.0);
            egui::ScrollArea::vertical()
                .id_salt("settings_modal_body_scroll")
                .max_height(body_h)
                .auto_shrink([false, false])
                .show(ui, |ui| match modal.tab {
                    SettingsTab::General => {
                        render_general_tab(ui, modal, worker_tx);
                    }
                    SettingsTab::FaceLook => {
                        render_swap_look_controls(
                            ui,
                            params,
                            active_preset,
                            fine_tune_open,
                            luts,
                            models,
                            profile_config,
                            true,
                            None,
                        );
                    }
                    SettingsTab::Performance => {
                        render_performance_tab(
                            ui,
                            modal,
                            active_profile,
                            profile_config,
                            hardware,
                            worker_tx,
                        );
                    }
                    SettingsTab::Tracking => {
                        render_tracking_tab(ui, &mut modal.draft);
                    }
                    SettingsTab::Models => {
                        render_models_tab(ui, config, models, worker_tx);
                    }
                });

            ui.separator();
            ui.horizontal(|ui| {
                let auto_saved =
                    matches!(modal.tab, SettingsTab::FaceLook | SettingsTab::Models);
                ui.label(
                    RichText::new(if auto_saved {
                        "Changes in this tab take effect immediately."
                    } else {
                        "Your preferences stay safely saved on this computer."
                    })
                    .size(11.5)
                    .color(TEXT_MUTED),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Done").clicked() {
                        modal.open = false;
                    }
                    if !auto_saved {
                        let save_btn = egui::Button::new(
                            RichText::new(if modal.saving {
                                "Saving..."
                            } else {
                                "Save Settings"
                            })
                            .strong()
                            .color(Color32::WHITE),
                        )
                        .fill(ACCENT_BLUE);
                        if ui.add_enabled(!modal.saving, save_btn).clicked() {
                            modal.saving = true;
                            modal.error = None;
                            let _ = worker_tx.send(WorkerCommand::SaveSettings {
                                settings: modal.draft.clone(),
                            });
                        }
                    }
                    if modal.saved_notice {
                        badge(
                            ui,
                            "Saved!",
                            ACCENT_EMERALD,
                            BG_ELEVATED,
                            BORDER_STRONG,
                        );
                    }
                });
            });
        });

    if !is_open {
        modal.open = false;
    }
}

fn render_general_tab(
    ui: &mut egui::Ui,
    modal: &mut SettingsModalState,
    worker_tx: &Sender<WorkerCommand>,
) {
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Where Your Files Save")
                .size(13.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.label(
            RichText::new(
                "Swapped photos and finished videos are placed in this folder on your computer.",
            )
            .size(11.5)
            .color(TEXT_MUTED),
        );
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut modal.draft.output_dir)
                    .desired_width((ui.available_width() - 130.0).max(180.0)),
            );
            if ui.button("Choose Folder").clicked() {
                if let Some(dir) = rfd::FileDialog::new()
                    .set_title("Choose Where to Save Your Files")
                    .pick_folder()
                {
                    modal.draft.output_dir = dir.to_string_lossy().into_owned();
                }
            }
        });
    });

    ui.add_space(8.0);
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Video & Photo Saving Preferences")
                .size(13.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        plain_switch_row(
            ui,
            "Show Live Mini-Preview While Saving Videos",
            Some("Watch your swapped video frame-by-frame while it renders"),
            &mut modal.draft.live_preview,
            true,
        );
        plain_switch_row(
            ui,
            "Fix Sideways or Upside-Down Phone Videos Automatically",
            Some("Detects phone video orientation and turns clips upright before swapping"),
            &mut modal.draft.auto_rotate,
            true,
        );
        plain_switch_row(
            ui,
            "Extra-Clear Video Saving Quality",
            Some("Keeps shadows, hair, and fast motion sharper when your graphics card saves MP4 files"),
            &mut modal.draft.nvenc_hq,
            true,
        );
    });

    ui.add_space(8.0);
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Turn a Moving Picture (GIF / WebP) into a Video")
                .size(13.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.label(
            RichText::new(
                "Want to swap faces inside a moving GIF or animated WebP? Convert it into an MP4 clip here, then open it in the Video tab.",
            )
            .size(11.5)
            .color(TEXT_SECONDARY),
        );
        ui.horizontal_wrapped(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut modal.gif_input_path)
                    .hint_text("Pick a .gif or .webp file...")
                    .desired_width((ui.available_width() - 220.0).max(180.0)),
            );
            if ui.button("Pick File").clicked() {
                if let Some(picked) = rfd::FileDialog::new()
                    .set_title("Choose Moving Picture (GIF or WebP)")
                    .add_filter("Animated Pictures", &["gif", "webp"])
                    .pick_file()
                {
                    modal.gif_input_path = picked.to_string_lossy().into_owned();
                    modal.gif_result = None;
                    modal.gif_error = None;
                }
            }
            let can_convert = !modal.gif_converting && !modal.gif_input_path.trim().is_empty();
            if ui
                .add_enabled(
                    can_convert,
                    egui::Button::new(if modal.gif_converting {
                        "Converting..."
                    } else {
                        "Make Video Clip"
                    })
                    .fill(ACCENT_BLUE),
                )
                .clicked()
            {
                modal.gif_converting = true;
                modal.gif_error = None;
                modal.gif_result = None;
                let _ = worker_tx.send(WorkerCommand::ConvertGifToMp4 {
                    input_path: PathBuf::from(modal.gif_input_path.trim()),
                    output_dir: PathBuf::from(modal.draft.output_dir.trim()),
                });
            }
        });

        if let Some(ref err) = modal.gif_error {
            ui.add_space(4.0);
            alert_banner(ui, err, true);
        }
        if let Some(res) = modal.gif_result.clone() {
            ui.add_space(4.0);
            inset_frame().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Ready! Saved {}x{} ({:.1}s) -> {}",
                            res.width,
                            res.height,
                            res.duration_s,
                            res.output_path.display()
                        ))
                        .size(11.5)
                        .color(ACCENT_CYAN),
                    );
                    if ui.small_button("Open Video").clicked() {
                        if let OpenPathResult::Failed(m)
                        | OpenPathResult::NoAssociation { message: m, .. } =
                            open_path_with_shell(&res.output_path)
                        {
                            modal.gif_error = Some(m);
                        }
                    }
                    if ui.small_button("Open Folder").clicked() {
                        let _ = reveal_in_explorer(&res.output_path);
                    }
                });
            });
        }
    });
}

fn render_performance_tab(
    ui: &mut egui::Ui,
    modal: &mut SettingsModalState,
    active_profile: ProfileName,
    profile_config: &ProfileConfig,
    hardware: Option<&HardwareReport>,
    worker_tx: &Sender<WorkerCommand>,
) {
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Speed vs. Battery Comfort")
                .size(13.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.label(
            RichText::new(
                "Pick how hard your laptop or computer works. Balanced works great for almost everyone.",
            )
            .size(11.5)
            .color(TEXT_MUTED),
        );

        ui.columns(3, |cols| {
            for (idx, card) in SPEED_PROFILE_CARDS.iter().enumerate() {
                let active = active_profile == card.profile;
                let fill = if active {
                    Color32::from_rgba_unmultiplied(22, 119, 255, 50)
                } else {
                    BG_ELEVATED
                };
                let stroke = if active {
                    Stroke::new(1.5f32, ACCENT_CYAN)
                } else {
                    Stroke::new(1.0f32, BORDER_SUBTLE)
                };
                let resp = egui::Frame::new()
                    .fill(fill)
                    .stroke(stroke)
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(10))
                    .show(&mut cols[idx], |ui| {
                        ui.set_min_height(88.0);
                        ui.label(RichText::new(card.title).size(12.5).strong().color(TEXT_PRIMARY));
                        ui.label(RichText::new(card.subtitle).size(11.0).color(ACCENT_CYAN));
                        ui.label(RichText::new(card.detail).size(10.5).color(TEXT_SECONDARY));
                    })
                    .response
                    .interact(egui::Sense::click());
                if resp.clicked() {
                    let _ = worker_tx.send(WorkerCommand::SwitchProfile {
                        profile: card.profile,
                    });
                }
            }
        });
    });

    ui.add_space(8.0);
    card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("How Busy Your Computer Is Right Now")
                    .size(13.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let using_gpu = hardware
                    .map(|h| h.capabilities.cuda_ep || h.capabilities.directml_ep)
                    .unwrap_or(false);
                badge(
                    ui,
                    if using_gpu {
                        "Fast Graphics Card Active"
                    } else {
                        "Standard Processor Mode"
                    },
                    if using_gpu {
                        ACCENT_EMERALD
                    } else {
                        ACCENT_AMBER
                    },
                    BG_INSET,
                    BORDER_SUBTLE,
                );
                if ui.small_button("Refresh").clicked() {
                    let _ = worker_tx.send(WorkerCommand::RefreshTelemetry);
                }
            });
        });

        if let Some(hw) = hardware {
            if let Some(ref gpu) = hw.gpu {
                let budget = gpu.vram_budget_mb.max(profile_config.vram_cap_mb).max(1) as f32;
                let frac = (gpu.vram_used_mb / budget).clamp(0.0, 1.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Graphics Memory Used (NVML)")
                            .size(12.0)
                            .color(TEXT_PRIMARY),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "{:.0} / {:.0} MiB budget ({:.0}%)",
                                gpu.vram_used_mb,
                                budget,
                                frac * 100.0
                            ))
                            .size(11.5)
                            .monospace()
                            .color(ACCENT_CYAN),
                        );
                    });
                });
                ui.add(
                    egui::ProgressBar::new(frac)
                        .desired_height(9.0)
                        .fill(if frac > 0.88 { ACCENT_AMBER } else { ACCENT_CYAN }),
                );
            }

            let cpu_frac = (hw.cpu.usage_pct / 100.0).clamp(0.0, 1.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Main Processor Activity")
                        .size(12.0)
                        .color(TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("{:.0}% busy", hw.cpu.usage_pct))
                            .size(11.5)
                            .monospace()
                            .color(ACCENT_CYAN),
                    );
                });
            });
            ui.add(
                egui::ProgressBar::new(cpu_frac)
                    .desired_height(9.0)
                    .fill(ACCENT_BLUE),
            );

            ui.add_space(4.0);
            plain_switch_row(
                ui,
                "Use Fast Compact Graphics Mode",
                Some("Recommended for modern graphics cards — gives faster speeds with the same look"),
                &mut modal.draft.prefer_fp16,
                true,
            );

            ui.separator();
            let arrow = if modal.tech_details_open { "v" } else { ">" };
            if ui
                .button(format!("{arrow} Technical Hardware Details (Optional)"))
                .clicked()
            {
                modal.tech_details_open = !modal.tech_details_open;
            }
            if modal.tech_details_open {
                inset_frame().show(ui, |ui| {
                    if let Some(ref gpu) = hw.gpu {
                        ui.label(
                            RichText::new(format!(
                                "Graphics Card: {} (Driver {}) | Total VRAM: {:.0} MiB",
                                gpu.name,
                                gpu.driver_version.as_deref().unwrap_or("Unknown"),
                                gpu.vram_total_mb
                            ))
                            .size(11.0)
                            .monospace()
                            .color(TEXT_SECONDARY),
                        );
                    }
                    ui.label(
                        RichText::new(format!(
                            "Processor: {} ({} cores / {} threads) | RAM: {:.0}/{:.0} MiB free",
                            hw.cpu.name,
                            hw.cpu.physical_cores,
                            hw.cpu.logical_processors,
                            hw.ram.available_mb,
                            hw.ram.total_mb
                        ))
                        .size(11.0)
                        .monospace()
                        .color(TEXT_SECONDARY),
                    );
                    ui.label(
                        RichText::new(format!(
                            "CUDA EP: {} | NVENC H.264: {} | App v{}",
                            hw.capabilities.cuda_ep, hw.capabilities.nvenc_h264, APP_VERSION
                        ))
                        .size(11.0)
                        .monospace()
                        .color(TEXT_MUTED),
                    );
                });
            }
        } else {
            ui.label(RichText::new("Collecting hardware telemetry...").color(TEXT_MUTED));
        }
    });
}

fn render_tracking_tab(ui: &mut egui::Ui, draft: &mut AppSettingsPayload) {
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Face Finding & Steadiness")
                .size(13.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.label(
            RichText::new(
                "Fine-tune how easily faces are picked up and how steady they feel on video or live camera.",
            )
            .size(11.5)
            .color(TEXT_MUTED),
        );

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("How Strict Face Finding Should Be")
                    .size(12.0)
                    .color(TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(describe_face_sensitivity(draft.face_detection_threshold))
                        .size(11.0)
                        .color(ACCENT_CYAN),
                );
            });
        });
        ui.add(
            egui::Slider::new(&mut draft.face_detection_threshold, 0.20..=0.85)
                .step_by(0.05),
        );

        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Head Movement Smoothness")
                    .size(12.0)
                    .color(TEXT_PRIMARY),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(describe_tracking_steadiness(draft.face_tracking_smoothing))
                        .size(11.0)
                        .color(ACCENT_CYAN),
                );
            });
        });
        ui.add(
            egui::Slider::new(&mut draft.face_tracking_smoothing, 0.0..=1.0)
                .step_by(0.05),
        );

        plain_slider_row(
            ui,
            "Default Extra Detail When Sharpening Faces",
            Some("Controls how much crisp skin and eye texture comes back when Crisp Face Sharpness is on"),
            &mut draft.restorer_detail_boost,
            0.0..=1.0,
            0.05,
        );

        ui.label(
            RichText::new("Default Lighting & Skin Color Matching")
                .size(12.0)
                .color(TEXT_PRIMARY),
        );
        let cur_color = COLOR_STYLE_OPTIONS
            .iter()
            .find(|o| o.0 == draft.color_transfer_mode)
            .map(|o| o.1)
            .unwrap_or("Smart Room Light & Shadows (Recommended)");
        egui::ComboBox::from_id_salt("settings_color_mode")
            .width(ui.available_width())
            .selected_text(cur_color)
            .show_ui(ui, |ui| {
                for (mode, label, _) in COLOR_STYLE_OPTIONS {
                    if ui
                        .selectable_label(draft.color_transfer_mode == *mode, *label)
                        .clicked()
                    {
                        draft.color_transfer_mode = *mode;
                    }
                }
            });

        plain_switch_row(
            ui,
            "Hold Swapped Face Briefly If Blocked",
            Some("Prevents flashing back to the original face if a hand crosses the face"),
            &mut draft.hold_lost_face,
            true,
        );
    });
}

fn render_models_tab(
    ui: &mut egui::Ui,
    config: &AppConfig,
    models: &[ModelItem],
    worker_tx: &Sender<WorkerCommand>,
) {
    let ready_count = models.iter().filter(|m| m.present).count();
    let core_ready = [
        swapface_core::ModelRole::Detector,
        swapface_core::ModelRole::Recognizer,
        swapface_core::ModelRole::Swapper,
    ]
    .iter()
    .all(|role| models.iter().any(|m| m.role == *role && m.present));

    card_frame().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(if core_ready {
                        format!(
                            "Everything Ready ({ready_count} of {} Offline Helpers Installed)",
                            models.len()
                        )
                    } else {
                        "Core Face-Swapping Files Missing".to_string()
                    })
                    .size(13.0)
                    .strong()
                    .color(TEXT_PRIMARY),
                );
                ui.label(
                    RichText::new(format!(
                        "All features run 100% offline from {}",
                        config.checkpoints_dir.display()
                    ))
                    .size(11.0)
                    .color(TEXT_MUTED),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Check Again").clicked() {
                    let _ = worker_tx.send(WorkerCommand::RescanModels);
                }
            });
        });
    });

    for group in FEATURE_PACK_GROUPS {
        let group_items: Vec<&ModelItem> = models
            .iter()
            .filter(|m| group.roles.contains(&m.role))
            .collect();
        if group_items.is_empty() {
            continue;
        }
        let installed = group_items.iter().filter(|m| m.present).count();

        ui.add_space(6.0);
        card_frame().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(RichText::new(group.title).size(12.5).strong().color(TEXT_PRIMARY));
                    ui.label(RichText::new(group.description).size(11.0).color(TEXT_SECONDARY));
                });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    badge(
                        ui,
                        &format!("{installed}/{} Installed", group_items.len()),
                        if installed == group_items.len() {
                            ACCENT_EMERALD
                        } else {
                            ACCENT_AMBER
                        },
                        BG_INSET,
                        BORDER_SUBTLE,
                    );
                });
            });

            ui.add_space(4.0);
            for item in group_items {
                let (title, summary) = get_friendly_model_info(item);
                let damaged = item.signature_valid == Some(false) || item.validation_error.is_some();
                let (status_lbl, status_fg) = if damaged {
                    ("Needs Repair", ACCENT_RED)
                } else if !item.present {
                    ("Not Installed", ACCENT_AMBER)
                } else if item.loaded {
                    ("Ready in Memory", ACCENT_EMERALD)
                } else if item.verified {
                    ("Present & Verified", ACCENT_CYAN)
                } else {
                    ("Present (Custom)", ACCENT_BLUE)
                };

                inset_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&title).size(12.0).strong().color(TEXT_PRIMARY));
                            ui.label(RichText::new(&summary).size(11.0).color(TEXT_SECONDARY));
                            ui.label(
                                RichText::new(format!(
                                    "{} · {} · {:.1} MB",
                                    item.filename,
                                    item.precision.to_ascii_uppercase(),
                                    item.size_mb
                                ))
                                .size(10.5)
                                .monospace()
                                .color(TEXT_MUTED),
                            );
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            badge(ui, status_lbl, status_fg, BG_ELEVATED, BORDER_SUBTLE);
                        });
                    });
                });
            }
        });
    }

    let _ = ColorTransferMode::SpatialLab;
}
