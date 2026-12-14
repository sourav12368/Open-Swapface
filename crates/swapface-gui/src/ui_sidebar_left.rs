use crossbeam_channel::Sender;
use egui::{Color32, RichText, Stroke};
use swapface_core::{SwapParams, TargetFaceMode};

use crate::state::SourceVaultEntry;
use crate::theme::{
    alert_banner, badge, card_frame, inset_frame, ACCENT_BLUE, ACCENT_CYAN, BG_ELEVATED, BG_INSET,
    BORDER_STRONG, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::worker::WorkerCommand;

pub fn render_left_sidebar(
    ui: &mut egui::Ui,
    ready: bool,
    analyzing_source: bool,
    source_error: &Option<String>,
    source_vault: &mut [SourceVaultEntry],
    active_vault_idx: &mut Option<usize>,
    params: &mut SwapParams,
    worker_tx: &Sender<WorkerCommand>,
    on_remove_vault: &mut dyn FnMut(usize),
    on_clear_source: &mut dyn FnMut(),
) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("1. Choose Face")
                .size(13.5)
                .strong()
                .color(TEXT_PRIMARY),
        );
        if active_vault_idx.is_some() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Clear").clicked() {
                    on_clear_source();
                }
            });
        }
    });
    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt("left_sidebar_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            // Upload / Dropzone Card
            inset_frame()
                .stroke(Stroke::new(1.2f32, BORDER_STRONG))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.vertical_centered(|ui| {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(if analyzing_source {
                                "Finding face..."
                            } else {
                                "Upload Face Photo"
                            })
                            .size(12.5)
                            .strong()
                            .color(TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new("Pick or drop a clear, well-lit portrait photo")
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(6.0);
                        let btn = egui::Button::new(
                            RichText::new("Upload Face Photo")
                                .strong()
                                .color(Color32::WHITE),
                        )
                        .fill(ACCENT_BLUE);
                        if ui.add_enabled(ready && !analyzing_source, btn).clicked() {
                            if let Some(picked) = rfd::FileDialog::new()
                                .set_title("Choose Face Photo")
                                .add_filter("Images", &["png", "jpg", "jpeg", "webp", "bmp"])
                                .pick_file()
                            {
                                let _ = worker_tx.send(WorkerCommand::AnalyzeSource { path: picked });
                            }
                        }
                        ui.add_space(4.0);
                    });
                });

            if let Some(err) = source_error {
                ui.add_space(4.0);
                alert_banner(ui, err, false);
            }

            // Recent Faces Strip (SourceVault)
            if !source_vault.is_empty() {
                ui.add_space(6.0);
                ui.label(
                    RichText::new("RECENT FACES")
                        .size(10.5)
                        .strong()
                        .color(TEXT_MUTED),
                );
                egui::ScrollArea::horizontal()
                    .id_salt("recent_faces_strip")
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let mut remove_idx: Option<usize> = None;
                            for (idx, entry) in source_vault.iter().enumerate() {
                                let is_active = *active_vault_idx == Some(idx);
                                ui.vertical(|ui| {
                                    ui.set_width(60.0);
                                    let thumb = entry
                                        .faces
                                        .get(entry.selected_face_index)
                                        .or_else(|| entry.faces.first())
                                        .and_then(|f| f.thumb_tex.as_ref());

                                    let stroke = if is_active {
                                        Stroke::new(2.0f32, ACCENT_CYAN)
                                    } else {
                                        Stroke::new(1.0f32, BORDER_SUBTLE)
                                    };
                                    egui::Frame::new()
                                        .fill(BG_INSET)
                                        .stroke(stroke)
                                        .corner_radius(egui::CornerRadius::same(7))
                                        .inner_margin(egui::Margin::same(2))
                                        .show(ui, |ui| {
                                            if let Some(tex) = thumb {
                                                let resp = ui.add(
                                                    egui::Image::new((
                                                        tex.id(),
                                                        egui::vec2(52.0, 52.0),
                                                    ))
                                                    .corner_radius(5.0)
                                                    .sense(egui::Sense::click()),
                                                );
                                                if resp.clicked() {
                                                    *active_vault_idx = Some(idx);
                                                }
                                            } else if ui
                                                .add_sized([52.0, 52.0], egui::Button::new("Face"))
                                                .clicked()
                                            {
                                                *active_vault_idx = Some(idx);
                                            }
                                        });

                                    ui.horizontal(|ui| {
                                        ui.add(
                                            egui::Label::new(
                                                RichText::new(&entry.label)
                                                    .size(10.0)
                                                    .color(if is_active {
                                                        ACCENT_CYAN
                                                    } else {
                                                        TEXT_MUTED
                                                    }),
                                            )
                                            .truncate(),
                                        );
                                        if ui
                                            .small_button("x")
                                            .on_hover_text("Remove face")
                                            .clicked()
                                        {
                                            remove_idx = Some(idx);
                                        }
                                    });
                                });
                            }
                            if let Some(rm) = remove_idx {
                                on_remove_vault(rm);
                            }
                        });
                    });
            }

            // Active Face Selector (96x96 thumbnails)
            if let Some(v_idx) = *active_vault_idx {
                if let Some(entry) = source_vault.get_mut(v_idx) {
                    ui.add_space(6.0);
                    card_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(&entry.label)
                                        .size(11.5)
                                        .strong()
                                        .color(TEXT_SECONDARY),
                                )
                                .truncate(),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    badge(
                                        ui,
                                        &format!(
                                            "{} {}",
                                            entry.faces.len(),
                                            if entry.faces.len() == 1 {
                                                "face"
                                            } else {
                                                "faces"
                                            }
                                        ),
                                        ACCENT_CYAN,
                                        Color32::from_rgba_unmultiplied(0, 212, 255, 25),
                                        Color32::from_rgba_unmultiplied(0, 212, 255, 90),
                                    );
                                },
                            );
                        });
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            let mut next_selected = entry.selected_face_index;
                            for face in &entry.faces {
                                let is_sel = face.index == entry.selected_face_index;
                                let fill = if is_sel {
                                    Color32::from_rgba_unmultiplied(0, 212, 255, 26)
                                } else {
                                    BG_ELEVATED
                                };
                                let stroke = if is_sel {
                                    Stroke::new(1.5f32, ACCENT_CYAN)
                                } else {
                                    Stroke::new(1.0f32, BORDER_SUBTLE)
                                };
                                let resp = egui::Frame::new()
                                    .fill(fill)
                                    .stroke(stroke)
                                    .corner_radius(egui::CornerRadius::same(8))
                                    .inner_margin(egui::Margin::same(5))
                                    .show(ui, |ui| {
                                        if let Some(tex) = &face.thumb_tex {
                                            ui.add(
                                                egui::Image::new((
                                                    tex.id(),
                                                    egui::vec2(96.0, 96.0),
                                                ))
                                                .corner_radius(6.0),
                                            );
                                        }
                                        ui.label(
                                            RichText::new(format!("Face #{}", face.index + 1))
                                                .size(11.0)
                                                .strong()
                                                .color(TEXT_PRIMARY),
                                        );
                                    })
                                    .response
                                    .interact(egui::Sense::click());
                                if resp.clicked() {
                                    next_selected = face.index;
                                }
                            }
                            entry.selected_face_index = next_selected;
                        });
                    });
                }
            }

            // Who to Swap
            ui.add_space(8.0);
            ui.separator();
            ui.label(
                RichText::new("Who to Swap")
                    .size(11.5)
                    .strong()
                    .color(TEXT_SECONDARY),
            );
            ui.horizontal(|ui| {
                for (mode, label) in [
                    (TargetFaceMode::Largest, "Main Person"),
                    (TargetFaceMode::All, "Everyone"),
                    (TargetFaceMode::Index, "Pick #"),
                ] {
                    let active = params.target_face_mode == mode;
                    let btn = egui::Button::new(
                        RichText::new(label)
                            .size(11.0)
                            .color(if active { Color32::WHITE } else { TEXT_SECONDARY }),
                    )
                    .fill(if active {
                        Color32::from_rgba_unmultiplied(22, 119, 255, 58)
                    } else {
                        BG_INSET
                    })
                    .stroke(if active {
                        Stroke::new(1.0f32, ACCENT_CYAN)
                    } else {
                        Stroke::new(1.0f32, BORDER_SUBTLE)
                    });
                    if ui.add(btn).clicked() {
                        params.target_face_mode = mode;
                    }
                }
            });

            if params.target_face_mode == TargetFaceMode::Index {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Person Number")
                            .size(12.0)
                            .color(TEXT_SECONDARY),
                    );
                    let mut human_num = (params.target_face_index + 1) as i32;
                    if ui
                        .add(egui::DragValue::new(&mut human_num).range(1..=32).speed(0.2))
                        .changed()
                    {
                        params.target_face_index = (human_num.max(1) - 1) as usize;
                    }
                });
            }
        });
}
