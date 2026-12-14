use std::path::Path;

use crossbeam_channel::Sender;
use egui::{Color32, RichText, Stroke};
use swapface_core::JobKind;

use crate::platform::{open_path_with_shell, reveal_in_explorer, OpenPathResult};
use crate::state::{GalleryFilter, SavedTabState};
use crate::theme::{
    alert_banner, badge, card_frame, inset_frame, ACCENT_BLUE, ACCENT_CYAN, ACCENT_RED,
    BG_ELEVATED, BG_INSET, BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::worker::WorkerCommand;

pub fn render_saved_workspace(
    ui: &mut egui::Ui,
    state: &mut SavedTabState,
    worker_tx: &Sender<WorkerCommand>,
) {
    ui.horizontal_wrapped(|ui| {
        ui.vertical(|ui| {
            ui.label(
                RichText::new("Saved Creations")
                    .size(16.0)
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                RichText::new("Photos and videos saved locally on your device")
                    .size(12.0)
                    .color(TEXT_SECONDARY),
            );
        });

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .add_enabled(!state.refreshing, egui::Button::new("Refresh"))
                .clicked()
            {
                state.refreshing = true;
                let _ = worker_tx.send(WorkerCommand::RefreshGallery);
            }

            for (filter, lbl) in [
                (GalleryFilter::Batch, "Folders"),
                (GalleryFilter::Video, "Videos"),
                (GalleryFilter::Image, "Photos"),
                (GalleryFilter::All, "All"),
            ] {
                let active = state.filter == filter;
                let btn = egui::Button::new(
                    RichText::new(lbl)
                        .size(12.0)
                        .color(if active { Color32::WHITE } else { TEXT_SECONDARY }),
                )
                .fill(if active { ACCENT_BLUE } else { BG_ELEVATED });
                if ui.add(btn).clicked() {
                    state.filter = filter;
                }
            }
        });
    });

    if let Some(ref err) = state.error {
        alert_banner(ui, err, true);
    }
    if let Some(ref notice) = state.shell_open_notice {
        alert_banner(ui, notice, false);
    }

    let visible: Vec<_> = state
        .items
        .iter()
        .filter(|item| match state.filter {
            GalleryFilter::All => true,
            GalleryFilter::Image => item.kind == JobKind::Image,
            GalleryFilter::Video => item.kind == JobKind::Video,
            GalleryFilter::Batch => item.kind == JobKind::Batch,
        })
        .cloned()
        .collect();

    if visible.is_empty() {
        inset_frame().show(ui, |ui| {
            ui.set_min_height(320.0);
            ui.set_width(ui.available_width());
            ui.vertical_centered(|ui| {
                ui.add_space(120.0);
                ui.label(
                    RichText::new("No saved creations yet")
                        .size(14.0)
                        .strong()
                        .color(TEXT_SECONDARY),
                );
                ui.label(
                    RichText::new("Swapped photos and videos saved to disk will show up here.")
                        .size(11.5)
                        .color(TEXT_MUTED),
                );
            });
        });
        return;
    }

    egui::ScrollArea::vertical()
        .id_salt("saved_gallery_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            let avail = ui.available_width().max(260.0);
            let cols = ((avail / 280.0).floor() as usize).clamp(1, 3);
            let gap = 12.0;
            let card_w = ((avail - gap * (cols.saturating_sub(1) as f32) - 16.0) / cols as f32)
                .clamp(210.0, 340.0);
            let inner_w = (card_w - 22.0).max(180.0);

            egui::Grid::new("saved_gallery_grid")
                .num_columns(cols)
                .spacing([gap, gap])
                .show(ui, |ui| {
                    for (idx, item) in visible.iter().enumerate() {
                        let out_p = Path::new(&item.output_path);
                        let filename = out_p
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or(&item.id);
                        let kind_lbl = match item.kind {
                            JobKind::Image => "Photo",
                            JobKind::Video => "Video",
                            JobKind::Batch => "Folder",
                        };

                        card_frame().show(ui, |ui| {
                            ui.vertical(|ui| {
                                ui.set_width(inner_w);
                                ui.set_max_width(inner_w);

                                // Preview Thumbnail
                                egui::Frame::new()
                                    .fill(BG_INSET)
                                    .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                                    .corner_radius(egui::CornerRadius::same(7))
                                    .show(ui, |ui| {
                                        ui.set_width(inner_w - 4.0);
                                        ui.set_height(130.0);
                                        if let Some(tex) = state.thumbs.get(&item.id) {
                                            ui.centered_and_justified(|ui| {
                                                ui.add(
                                                    egui::Image::new(tex)
                                                        .max_size(egui::vec2(inner_w - 8.0, 126.0))
                                                        .corner_radius(5.0),
                                                );
                                            });
                                        } else {
                                            ui.vertical_centered(|ui| {
                                                ui.add_space(45.0);
                                                badge(
                                                    ui,
                                                    kind_lbl,
                                                    ACCENT_CYAN,
                                                    BG_ELEVATED,
                                                    BORDER_SUBTLE,
                                                );
                                            });
                                        }
                                    });

                                ui.add_space(4.0);
                                ui.horizontal(|ui| {
                                    badge(
                                        ui,
                                        kind_lbl,
                                        ACCENT_CYAN,
                                        BG_ELEVATED,
                                        BORDER_SUBTLE,
                                    );
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(filename)
                                                .size(12.0)
                                                .strong()
                                                .color(TEXT_PRIMARY),
                                        )
                                        .truncate(),
                                    );
                                });

                                ui.horizontal_wrapped(|ui| {
                                    if let (Some(w), Some(h)) = (item.width, item.height) {
                                        ui.label(
                                            RichText::new(format!("{w}x{h}"))
                                                .size(11.0)
                                                .monospace()
                                                .color(TEXT_MUTED),
                                        );
                                    }
                                    if let Some(faces) = item.faces_swapped {
                                        let label = if faces == 1 {
                                            "1 face".to_string()
                                        } else {
                                            format!("{faces} faces")
                                        };
                                        ui.label(
                                            RichText::new(label)
                                                .size(11.0)
                                                .color(TEXT_MUTED),
                                        );
                                    }
                                });

                                ui.add_space(4.0);
                                ui.horizontal_wrapped(|ui| {
                                    if ui.small_button("Open").clicked() {
                                        match open_path_with_shell(out_p) {
                                            OpenPathResult::Opened => {
                                                state.shell_open_notice = None;
                                            }
                                            OpenPathResult::NoAssociation { message, .. }
                                            | OpenPathResult::Failed(message) => {
                                                state.shell_open_notice = Some(message);
                                            }
                                        }
                                    }
                                    if ui.small_button("Open Folder").clicked() {
                                        if let Err(e) = reveal_in_explorer(out_p) {
                                            state.shell_open_notice = Some(e);
                                        }
                                    }
                                    if ui
                                        .add(
                                            egui::Button::new(
                                                RichText::new("Remove")
                                                    .size(11.0)
                                                    .color(Color32::WHITE),
                                            )
                                            .fill(ACCENT_RED)
                                            .small(),
                                        )
                                        .clicked()
                                    {
                                        let _ = worker_tx.send(WorkerCommand::DeleteGalleryItem {
                                            item_id: item.id.clone(),
                                        });
                                    }
                                });
                            });
                        });

                        if (idx + 1) % cols == 0 {
                            ui.end_row();
                        }
                    }
                });
        });
}
