use egui::RichText;
use swapface_core::{LutItem, ModelItem, ProfileConfig, SwapParams};

use crate::presets::{apply_look_preset, LookPresetId};
use crate::theme::TEXT_PRIMARY;
use crate::ui_shared::render_swap_look_controls;

pub fn render_right_sidebar(
    ui: &mut egui::Ui,
    drawer_open: &mut bool,
    params: &mut SwapParams,
    active_preset: &mut Option<LookPresetId>,
    fine_tune_open: &mut bool,
    luts: &[LutItem],
    models: &[ModelItem],
    profile: &ProfileConfig,
    on_open_full_settings: &mut dyn FnMut(),
) {
    if !*drawer_open {
        ui.vertical_centered(|ui| {
            ui.add_space(6.0);
            if ui
                .button("<<")
                .on_hover_text("Show Style & Look panel")
                .clicked()
            {
                *drawer_open = true;
            }
        });
        return;
    }

    ui.horizontal(|ui| {
        ui.label(
            RichText::new("3. Style & Look")
                .size(13.5)
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button(">>").on_hover_text("Hide panel").clicked() {
                *drawer_open = false;
            }
            if ui
                .small_button("Reset")
                .on_hover_text("Reset back to natural look")
                .clicked()
            {
                *params = apply_look_preset(LookPresetId::Natural);
                *active_preset = Some(LookPresetId::Natural);
            }
        });
    });
    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt("right_sidebar_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            render_swap_look_controls(
                ui,
                params,
                active_preset,
                fine_tune_open,
                luts,
                models,
                profile,
                false,
                Some(on_open_full_settings),
            );
        });
}
