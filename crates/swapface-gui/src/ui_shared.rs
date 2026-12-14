use std::collections::HashMap;

use egui::{Color32, RichText, Stroke};
use swapface_core::{
    BlendMode, ColorTransferMode, LutItem, MaskMode, ModelItem, ModelRole, ProfileConfig,
    SwapMode, SwapParams,
};

use crate::presets::{
    apply_look_preset, format_friendly_lut_name, LookPresetId, BLEND_STYLE_OPTIONS,
    COLOR_STYLE_OPTIONS, CUTOUT_SHAPE_OPTIONS, LOOK_FILTER_OPTIONS, LOOK_PRESETS,
    SWAP_STYLE_CARDS,
};
use crate::state::{SlotAssignment, SourceVaultEntry, TargetFaceUi};
use crate::theme::{
    card_frame, ACCENT_BLUE, ACCENT_CYAN, ACCENT_RED, BG_ELEVATED, BG_INSET, BORDER_STRONG,
    BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};

pub fn plain_slider_row(
    ui: &mut egui::Ui,
    label: &str,
    hint: Option<&str>,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f64,
) -> bool {
    let mut changed = false;
    ui.vertical(|ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(label).size(12.0).color(TEXT_PRIMARY));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{}%", (*value * 100.0).round() as i32))
                        .size(11.5)
                        .strong()
                        .color(ACCENT_CYAN),
                );
            });
        });
        if let Some(h) = hint {
            ui.label(RichText::new(h).size(10.5).color(TEXT_MUTED));
        }
        let resp = ui.add(
            egui::Slider::new(value, range)
                .step_by(step)
                .show_value(false),
        );
        if resp.changed() {
            changed = true;
        }
    });
    changed
}

pub fn plain_switch_row(
    ui: &mut egui::Ui,
    label: &str,
    hint: Option<&str>,
    checked: &mut bool,
    enabled: bool,
) -> bool {
    let mut changed = false;
    ui.add_enabled_ui(enabled, |ui| {
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.set_max_width((ui.available_width() - 52.0).max(80.0));
                ui.label(RichText::new(label).size(12.0).color(TEXT_PRIMARY));
                if let Some(h) = hint {
                    ui.label(RichText::new(h).size(10.5).color(TEXT_MUTED));
                }
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.checkbox(checked, "").changed() {
                    changed = true;
                }
            });
        });
    });
    changed
}

pub fn render_people_found_bar(
    ui: &mut egui::Ui,
    id_salt: &str,
    faces: &[TargetFaceUi],
    assignments: &mut HashMap<usize, SlotAssignment>,
    vault: &[SourceVaultEntry],
    active_source_label: Option<&str>,
    analyzing: bool,
    can_rescan: bool,
    on_rescan: &mut dyn FnMut(),
) {
    card_frame().show(ui, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label(
                RichText::new("People Found")
                    .size(12.5)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            crate::theme::badge(
                ui,
                &format!(
                    "{} {}",
                    faces.len(),
                    if faces.len() == 1 { "person" } else { "people" }
                ),
                ACCENT_CYAN,
                Color32::from_rgba_unmultiplied(0, 212, 255, 25),
                Color32::from_rgba_unmultiplied(0, 212, 255, 90),
            );
            ui.label(
                RichText::new("Choose who replaces each person, or skip anyone")
                    .size(11.0)
                    .color(TEXT_MUTED),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(
                        can_rescan && !analyzing,
                        egui::Button::new(if analyzing {
                            "Scanning..."
                        } else {
                            "Find People"
                        }),
                    )
                    .clicked()
                {
                    on_rescan();
                }
            });
        });

        if faces.is_empty() {
            ui.label(
                RichText::new(if analyzing {
                    "Scanning for faces..."
                } else {
                    "Load a photo or video to assign specific faces to each person."
                })
                .size(11.5)
                .color(TEXT_MUTED),
            );
            return;
        }

        ui.add_space(4.0);
        egui::ScrollArea::horizontal()
            .id_salt(id_salt)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for face in faces {
                        let current = assignments
                            .get(&face.index)
                            .copied()
                            .unwrap_or(SlotAssignment::Default);
                        let is_skipped = matches!(current, SlotAssignment::Skip);

                        let fill = if is_skipped {
                            Color32::from_rgba_unmultiplied(239, 68, 68, 22)
                        } else {
                            BG_ELEVATED
                        };
                        let stroke = if is_skipped {
                            Stroke::new(1.0f32, Color32::from_rgba_unmultiplied(239, 68, 68, 110))
                        } else {
                            Stroke::new(1.0f32, BORDER_SUBTLE)
                        };

                        egui::Frame::new()
                            .fill(fill)
                            .stroke(stroke)
                            .corner_radius(egui::CornerRadius::same(8))
                            .inner_margin(egui::Margin::same(8))
                            .show(ui, |ui| {
                                ui.set_width(185.0);
                                ui.horizontal(|ui| {
                                    if let Some(tex) = &face.thumb_tex {
                                        let size = egui::vec2(42.0, 42.0);
                                        let tint = if is_skipped {
                                            Color32::from_white_alpha(120)
                                        } else {
                                            Color32::WHITE
                                        };
                                        ui.add(
                                            egui::Image::new((tex.id(), size))
                                                .corner_radius(6.0)
                                                .tint(tint),
                                        );
                                    } else {
                                        let (rect, _) = ui.allocate_exact_size(
                                            egui::vec2(42.0, 42.0),
                                            egui::Sense::hover(),
                                        );
                                        ui.painter().rect_filled(rect, 6.0, BG_INSET);
                                    }
                                    ui.vertical(|ui| {
                                        ui.label(
                                            RichText::new(format!("Person {}", face.index + 1))
                                                .size(12.0)
                                                .strong()
                                                .color(TEXT_PRIMARY),
                                        );
                                        if is_skipped {
                                            ui.label(
                                                RichText::new("Skipped")
                                                    .size(10.5)
                                                    .color(ACCENT_RED),
                                            );
                                        } else {
                                            ui.label(
                                                RichText::new("Ready to swap")
                                                    .size(10.5)
                                                    .color(TEXT_MUTED),
                                            );
                                        }
                                    });
                                });

                                ui.add_space(4.0);
                                let selected_text = match current {
                                    SlotAssignment::Default => format!(
                                        "Selected ({})",
                                        active_source_label.unwrap_or("Default")
                                    ),
                                    SlotAssignment::Skip => "Skip (Keep Original)".to_string(),
                                    SlotAssignment::Source { vault_idx } => vault
                                        .get(vault_idx)
                                        .map(|e| format!("{} (#{})", e.label, e.selected_face_index + 1))
                                        .unwrap_or_else(|| "Selected".to_string()),
                                };

                                egui::ComboBox::from_id_salt(format!("{id_salt}_slot_{}", face.index))
                                    .width(178.0)
                                    .selected_text(selected_text)
                                    .show_ui(ui, |ui| {
                                        let mut next = current;
                                        if ui
                                            .selectable_label(
                                                matches!(current, SlotAssignment::Default),
                                                format!(
                                                    "Selected Face ({})",
                                                    active_source_label.unwrap_or("Default")
                                                ),
                                            )
                                            .clicked()
                                        {
                                            next = SlotAssignment::Default;
                                        }
                                        for (v_idx, entry) in vault.iter().enumerate() {
                                            let is_sel = matches!(
                                                current,
                                                SlotAssignment::Source { vault_idx } if vault_idx == v_idx
                                            );
                                            if ui
                                                .selectable_label(
                                                    is_sel,
                                                    format!(
                                                        "{} (Face #{})",
                                                        entry.label,
                                                        entry.selected_face_index + 1
                                                    ),
                                                )
                                                .clicked()
                                            {
                                                next = SlotAssignment::Source { vault_idx: v_idx };
                                            }
                                        }
                                        if ui
                                            .selectable_label(
                                                matches!(current, SlotAssignment::Skip),
                                                "Skip (Keep Original)",
                                            )
                                            .clicked()
                                        {
                                            next = SlotAssignment::Skip;
                                        }
                                        if next != current {
                                            assignments.insert(face.index, next);
                                        }
                                    });
                            });
                    }
                });
            });
    });
}

pub fn render_swap_look_controls(
    ui: &mut egui::Ui,
    params: &mut SwapParams,
    active_preset: &mut Option<LookPresetId>,
    fine_tune_open: &mut bool,
    luts: &[LutItem],
    models: &[ModelItem],
    profile: &ProfileConfig,
    is_modal: bool,
    on_open_full_settings: Option<&mut dyn FnMut()>,
) -> bool {
    let mut changed = false;
    let restorer_allowed = profile.restorer_allowed;
    let portrait_models: Vec<&ModelItem> = models
        .iter()
        .filter(|m| m.role.as_str().starts_with("portrait_"))
        .collect();
    let portrait_available =
        portrait_models.is_empty() || portrait_models.iter().all(|m| m.present);
    let swapper_models: Vec<&ModelItem> = models
        .iter()
        .filter(|m| m.role == ModelRole::Swapper && m.present)
        .collect();

    // 1. One-Click Looks
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("One-Click Looks")
                .size(12.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        if is_modal {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Reset to Natural").clicked() {
                    *params = apply_look_preset(LookPresetId::Natural);
                    *active_preset = Some(LookPresetId::Natural);
                    changed = true;
                }
            });
        }
    });

    egui::Grid::new(if is_modal {
        "look_presets_modal"
    } else {
        "look_presets_sidebar"
    })
    .num_columns(if is_modal { 4 } else { 2 })
    .spacing([6.0, 6.0])
    .show(ui, |ui| {
        let cols = if is_modal { 4 } else { 2 };
        for (i, preset) in LOOK_PRESETS.iter().enumerate() {
            let active = *active_preset == Some(preset.id);
            let fill = if active {
                Color32::from_rgba_unmultiplied(22, 119, 255, 55)
            } else {
                BG_ELEVATED
            };
            let stroke = if active {
                Stroke::new(1.5f32, ACCENT_CYAN)
            } else {
                Stroke::new(1.0f32, BORDER_SUBTLE)
            };
            let btn = egui::Button::new(
                RichText::new(preset.label)
                    .size(11.5)
                    .strong()
                    .color(if active { Color32::WHITE } else { TEXT_PRIMARY }),
            )
            .fill(fill)
            .stroke(stroke)
            .min_size(egui::vec2(if is_modal { 170.0 } else { 112.0 }, 28.0));
            if ui.add(btn).on_hover_text(preset.subtitle).clicked() {
                *params = apply_look_preset(preset.id);
                *active_preset = Some(preset.id);
                changed = true;
            }
            if (i + 1) % cols == 0 {
                ui.end_row();
            }
        }
    });

    ui.add_space(4.0);

    // 2. Swap Style Cards
    ui.label(
        RichText::new("How Should the Face Swap Work?")
            .size(12.0)
            .strong()
            .color(TEXT_PRIMARY),
    );
    for card in SWAP_STYLE_CARDS {
        let active = params.swap_mode == card.mode;
        let disabled = card.mode == SwapMode::PortraitMimic && !portrait_available;
        let fill = if active {
            Color32::from_rgba_unmultiplied(22, 119, 255, 45)
        } else {
            BG_ELEVATED
        };
        let stroke = if active {
            Stroke::new(1.5f32, ACCENT_CYAN)
        } else {
            Stroke::new(1.0f32, BORDER_SUBTLE)
        };
        ui.add_enabled_ui(!disabled, |ui| {
            let frame_resp = egui::Frame::new()
                .fill(fill)
                .stroke(stroke)
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(card.title).size(12.0).strong().color(TEXT_PRIMARY));
                        if let Some(badge_txt) = card.badge {
                            crate::theme::badge(
                                ui,
                                badge_txt,
                                ACCENT_CYAN,
                                Color32::from_rgba_unmultiplied(0, 212, 255, 25),
                                Color32::from_rgba_unmultiplied(0, 212, 255, 90),
                            );
                        }
                    });
                    ui.label(
                        RichText::new(if disabled {
                            "Needs Talking Portrait helpers (check Installed Features)"
                        } else {
                            card.desc
                        })
                        .size(10.5)
                        .color(TEXT_SECONDARY),
                    );
                });
            if frame_resp.response.interact(egui::Sense::click()).clicked() {
                params.swap_mode = card.mode;
                *active_preset = None;
                changed = true;
            }
        });
    }

    // 3. Head, Hair & Expressions
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Head, Hair & Expressions")
                .size(12.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        if plain_switch_row(
            ui,
            "Include Hair & Full Head",
            Some("Blends in the chosen hairstyle instead of keeping the old hair"),
            &mut params.include_hair,
            true,
        ) {
            changed = true;
        }
        if params.include_hair
            && plain_slider_row(
                ui,
                "Hair Blend Amount",
                None,
                &mut params.hair_blend_strength,
                0.0..=1.0,
                0.02,
            )
        {
            changed = true;
        }
        if plain_slider_row(
            ui,
            "Match Face & Jaw Shape",
            None,
            &mut params.face_structure_strength,
            0.0..=1.0,
            0.02,
        ) {
            changed = true;
        }
        if plain_slider_row(
            ui,
            "Copy Smiles & Lip Movement",
            None,
            &mut params.expression_mimic_strength,
            0.0..=1.0,
            0.02,
        ) {
            changed = true;
        }
        if params.swap_mode == SwapMode::PortraitMimic
            && plain_slider_row(
                ui,
                "Head Turning Follow",
                None,
                &mut params.portrait_head_follow,
                0.0..=1.0,
                0.02,
            )
        {
            changed = true;
        }
    });

    // 4. Clarity & Natural Touch-Ups
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Clarity & Natural Touch-Ups")
                .size(12.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        let mut rest_checked = restorer_allowed && params.restoration_enabled;
        if plain_switch_row(
            ui,
            "Crisp Face Sharpness",
            Some(if restorer_allowed {
                "Sharpens blurry faces so eyes and skin look clear"
            } else {
                "Turn on Balanced or Maximum Speed under Speed & Battery to use this"
            }),
            &mut rest_checked,
            restorer_allowed,
        ) {
            params.restoration_enabled = rest_checked;
            changed = true;
        }
        if restorer_allowed && params.restoration_enabled
            && plain_slider_row(
                ui,
                "Sharpness Amount",
                None,
                &mut params.restoration_strength,
                0.0..=1.0,
                0.02,
            )
        {
            changed = true;
        }
        if plain_slider_row(
            ui,
            "Smooth Skin",
            None,
            &mut params.beauty_smooth,
            0.0..=1.0,
            0.02,
        ) {
            changed = true;
        }
        if plain_slider_row(
            ui,
            "Brighten & Warm Glow",
            None,
            &mut params.beauty_brighten,
            0.0..=1.0,
            0.02,
        ) {
            changed = true;
        }
        if plain_slider_row(
            ui,
            "Slim Cheeks & Jaw",
            None,
            &mut params.beauty_thin_face,
            0.0..=1.0,
            0.02,
        ) {
            changed = true;
        }
        if plain_slider_row(
            ui,
            "Slightly Bigger Eyes",
            None,
            &mut params.beauty_big_eye,
            0.0..=1.0,
            0.02,
        ) {
            changed = true;
        }
    });

    // 5. Photo Color Mood + Saved Color Theme (.cube LUT)
    card_frame().show(ui, |ui| {
        ui.label(
            RichText::new("Photo Color Mood")
                .size(12.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        egui::Grid::new(if is_modal {
            "color_mood_modal"
        } else {
            "color_mood_sidebar"
        })
        .num_columns(if is_modal { 4 } else { 2 })
        .spacing([6.0, 6.0])
        .show(ui, |ui| {
            let cols = if is_modal { 4 } else { 2 };
            let cur_filter = params.look_filter.clone().unwrap_or_else(|| "natural".to_string());
            for (i, (id, label)) in LOOK_FILTER_OPTIONS.iter().enumerate() {
                let active = cur_filter == *id;
                let btn = egui::Button::new(
                    RichText::new(*label)
                        .size(11.0)
                        .color(if active { Color32::WHITE } else { TEXT_PRIMARY }),
                )
                .fill(if active {
                    Color32::from_rgba_unmultiplied(22, 119, 255, 55)
                } else {
                    BG_ELEVATED
                })
                .stroke(if active {
                    Stroke::new(1.2f32, ACCENT_CYAN)
                } else {
                    Stroke::new(1.0f32, BORDER_SUBTLE)
                })
                .min_size(egui::vec2(100.0, 24.0));
                if ui.add(btn).clicked() {
                    params.look_filter = if *id == "natural" {
                        None
                    } else {
                        Some((*id).to_string())
                    };
                    changed = true;
                }
                if (i + 1) % cols == 0 {
                    ui.end_row();
                }
            }
        });

        if !luts.is_empty() {
            ui.add_space(4.0);
            ui.label(
                RichText::new("Saved Color Theme (.cube LUT)")
                    .size(11.5)
                    .color(TEXT_SECONDARY),
            );
            let current_lut_label = params
                .lut_id
                .as_deref()
                .and_then(|id| luts.iter().find(|l| l.id == id))
                .map(|l| format_friendly_lut_name(&l.name))
                .unwrap_or_else(|| "None (Use Photo Mood Above)".to_string());

            egui::ComboBox::from_id_salt(if is_modal { "lut_modal" } else { "lut_sidebar" })
                .width(ui.available_width())
                .selected_text(current_lut_label)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(params.lut_id.is_none(), "None (Use Photo Mood Above)")
                        .clicked()
                    {
                        params.lut_id = None;
                        changed = true;
                    }
                    for lut in luts {
                        let sel = params.lut_id.as_deref() == Some(lut.id.as_str());
                        if ui
                            .selectable_label(sel, format_friendly_lut_name(&lut.name))
                            .clicked()
                        {
                            params.lut_id = Some(lut.id.clone());
                            changed = true;
                        }
                    }
                });

            if params.lut_id.is_some()
                && plain_slider_row(
                    ui,
                    "Color Theme Strength",
                    None,
                    &mut params.lut_intensity,
                    0.0..=1.0,
                    0.02,
                )
            {
                changed = true;
            }
        }
    });

    // 6. Collapsible Extra Adjustments & Protection
    card_frame().show(ui, |ui| {
        let arrow = if *fine_tune_open { "v" } else { ">" };
        if ui
            .button(
                RichText::new(format!("{arrow} Extra Adjustments & Protection"))
                    .size(12.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            )
            .clicked()
        {
            *fine_tune_open = !*fine_tune_open;
        }

        if *fine_tune_open {
            ui.add_space(4.0);
            if !swapper_models.is_empty() {
                ui.label(RichText::new("Face Swap Engine").size(11.5).color(TEXT_SECONDARY));
                let cur_sw = params
                    .swapper_model_id
                    .as_deref()
                    .and_then(|id| swapper_models.iter().find(|m| m.id == id))
                    .map(|m| crate::presets::get_friendly_model_info(m).0)
                    .unwrap_or_else(|| "Automatic (Recommended)".to_string());
                egui::ComboBox::from_id_salt(if is_modal {
                    "swapper_modal"
                } else {
                    "swapper_sidebar"
                })
                .width(ui.available_width())
                .selected_text(cur_sw)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(
                            params.swapper_model_id.is_none(),
                            "Automatic (Recommended)",
                        )
                        .clicked()
                    {
                        params.swapper_model_id = None;
                        changed = true;
                    }
                    for m in &swapper_models {
                        let sel = params.swapper_model_id.as_deref() == Some(m.id.as_str());
                        if ui
                            .selectable_label(sel, crate::presets::get_friendly_model_info(m).0)
                            .clicked()
                        {
                            params.swapper_model_id = Some(m.id.clone());
                            changed = true;
                        }
                    }
                });
            }

            ui.label(
                RichText::new("How to Trace Around the Face")
                    .size(11.5)
                    .color(TEXT_SECONDARY),
            );
            let cur_mask = CUTOUT_SHAPE_OPTIONS
                .iter()
                .find(|o| o.mode == params.mask_mode)
                .map(|o| o.label)
                .unwrap_or("Full Protection + Hair");
            egui::ComboBox::from_id_salt(if is_modal { "mask_modal" } else { "mask_sidebar" })
                .width(ui.available_width())
                .selected_text(cur_mask)
                .show_ui(ui, |ui| {
                    for opt in CUTOUT_SHAPE_OPTIONS {
                        if ui
                            .selectable_label(params.mask_mode == opt.mode, opt.label)
                            .on_hover_text(opt.hint)
                            .clicked()
                        {
                            params.mask_mode = opt.mode;
                            changed = true;
                        }
                    }
                });

            ui.label(
                RichText::new("Skin Edge Blending Style")
                    .size(11.5)
                    .color(TEXT_SECONDARY),
            );
            let cur_blend = BLEND_STYLE_OPTIONS
                .iter()
                .find(|o| o.0 == params.blend_mode)
                .map(|o| o.1)
                .unwrap_or("Seamless Natural Blend (Recommended)");
            egui::ComboBox::from_id_salt(if is_modal { "blend_modal" } else { "blend_sidebar" })
                .width(ui.available_width())
                .selected_text(cur_blend)
                .show_ui(ui, |ui| {
                    for (mode, label, hint) in BLEND_STYLE_OPTIONS {
                        if ui
                            .selectable_label(params.blend_mode == *mode, *label)
                            .on_hover_text(*hint)
                            .clicked()
                        {
                            params.blend_mode = *mode;
                            changed = true;
                        }
                    }
                });

            ui.label(
                RichText::new("Match Room Lighting & Skin Color")
                    .size(11.5)
                    .color(TEXT_SECONDARY),
            );
            let cur_color = COLOR_STYLE_OPTIONS
                .iter()
                .find(|o| o.0 == params.color_transfer_mode)
                .map(|o| o.1)
                .unwrap_or("Smart Room Light & Shadows (Recommended)");
            egui::ComboBox::from_id_salt(if is_modal { "color_modal" } else { "color_sidebar" })
                .width(ui.available_width())
                .selected_text(cur_color)
                .show_ui(ui, |ui| {
                    for (mode, label, hint) in COLOR_STYLE_OPTIONS {
                        if ui
                            .selectable_label(params.color_transfer_mode == *mode, *label)
                            .on_hover_text(*hint)
                            .clicked()
                        {
                            params.color_transfer_mode = *mode;
                            params.color_match = *mode != ColorTransferMode::None;
                            changed = true;
                        }
                    }
                });

            if plain_switch_row(
                ui,
                "Protect Glasses, Hair & Hands",
                Some("Prevents glasses frames, bangs, or hands from getting swapped over"),
                &mut params.occlusion_enabled,
                true,
            ) {
                changed = true;
            }
            if plain_slider_row(
                ui,
                "Overall Swap Strength",
                None,
                &mut params.swap_strength,
                0.0..=1.0,
                0.02,
            ) {
                changed = true;
            }
            if plain_slider_row(
                ui,
                "Edge Softness",
                None,
                &mut params.mask_feather,
                0.0..=0.5,
                0.01,
            ) {
                changed = true;
            }
            if plain_slider_row(
                ui,
                "Keep Original Eyebrows",
                None,
                &mut params.eyebrow_preserve,
                0.0..=1.0,
                0.02,
            ) {
                changed = true;
            }
            if plain_slider_row(
                ui,
                "Keep Original Mouth",
                None,
                &mut params.mouth_preserve,
                0.0..=1.0,
                0.02,
            ) {
                changed = true;
            }
            if restorer_allowed
                && params.restoration_enabled
                && plain_slider_row(
                    ui,
                    "Extra Fine Detail Boost",
                    None,
                    &mut params.restorer_detail_boost,
                    0.0..=1.0,
                    0.02,
                )
            {
                changed = true;
            }
            if plain_slider_row(
                ui,
                "Brighter Teeth & Smile",
                None,
                &mut params.beauty_whiten,
                0.0..=1.0,
                0.02,
            ) {
                changed = true;
            }
            if plain_slider_row(
                ui,
                "Lip Tint",
                None,
                &mut params.beauty_lip_tint,
                0.0..=1.0,
                0.02,
            ) {
                changed = true;
            }
            if plain_slider_row(
                ui,
                "Cheek Blush",
                None,
                &mut params.beauty_blusher,
                0.0..=1.0,
                0.02,
            ) {
                changed = true;
            }
            if plain_slider_row(
                ui,
                "Crisp Focus Finish",
                None,
                &mut params.beauty_sharpness,
                0.0..=1.0,
                0.02,
            ) {
                changed = true;
            }
        }
    });

    if let Some(open_cb) = on_open_full_settings {
        if ui
            .add_sized(
                [ui.available_width(), 28.0],
                egui::Button::new("Open Full Settings & Setup Guide")
                    .stroke(Stroke::new(1.0f32, BORDER_STRONG)),
            )
            .clicked()
        {
            open_cb();
        }
    }

    let _ = MaskMode::Auto;
    let _ = BlendMode::Alpha;
    let _ = ACCENT_BLUE;
    changed
}
