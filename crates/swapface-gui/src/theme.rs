use egui::{Color32, CornerRadius, Margin, Stroke, Style, Visuals};

pub const BG_CANVAS: Color32 = Color32::from_rgb(10, 14, 23);
pub const BG_PANEL: Color32 = Color32::from_rgb(15, 22, 36);
pub const BG_ELEVATED: Color32 = Color32::from_rgb(22, 31, 49);
pub const BG_INSET: Color32 = Color32::from_rgb(8, 11, 18);

pub const BORDER_SUBTLE: Color32 = Color32::from_rgb(38, 49, 71);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(62, 80, 114);

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(238, 244, 255);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(168, 182, 206);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(115, 130, 158);

pub const ACCENT_CYAN: Color32 = Color32::from_rgb(0, 212, 255);
pub const ACCENT_BLUE: Color32 = Color32::from_rgb(22, 119, 255);
pub const ACCENT_EMERALD: Color32 = Color32::from_rgb(16, 185, 129);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
pub const ACCENT_RED: Color32 = Color32::from_rgb(239, 68, 68);

pub fn apply_studio_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.dark_mode = true;
    visuals.panel_fill = BG_CANVAS;
    visuals.window_fill = BG_PANEL;
    visuals.extreme_bg_color = BG_INSET;
    visuals.faint_bg_color = BG_ELEVATED;

    visuals.window_corner_radius = CornerRadius::same(10);
    visuals.window_stroke = Stroke::new(1.0f32, BORDER_STRONG);
    visuals.menu_corner_radius = CornerRadius::same(8);

    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0f32, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0f32, TEXT_PRIMARY);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(7);

    visuals.widgets.inactive.bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.weak_bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0f32, BORDER_SUBTLE);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0f32, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(7);

    visuals.widgets.hovered.bg_fill = Color32::from_rgb(31, 44, 69);
    visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(31, 44, 69);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0f32, ACCENT_CYAN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.2f32, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(7);

    visuals.widgets.active.bg_fill = Color32::from_rgb(22, 85, 175);
    visuals.widgets.active.weak_bg_fill = Color32::from_rgb(22, 85, 175);
    visuals.widgets.active.bg_stroke = Stroke::new(1.2f32, ACCENT_CYAN);
    visuals.widgets.active.fg_stroke = Stroke::new(1.5f32, Color32::WHITE);
    visuals.widgets.active.corner_radius = CornerRadius::same(7);

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(0, 212, 255, 55);
    visuals.selection.stroke = Stroke::new(1.0f32, ACCENT_CYAN);

    let mut style = Style::default();
    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(10.0, 5.0);
    style.spacing.window_margin = Margin::same(12);
    style.spacing.slider_width = 140.0;
    ctx.set_style(style);
}

pub fn card_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(BG_PANEL)
        .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::same(10))
}

pub fn inset_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(BG_INSET)
        .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::same(8))
}

pub fn badge(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32, border: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0f32, border))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(11.0).strong().color(fg));
        });
}

pub fn alert_banner(ui: &mut egui::Ui, text: &str, is_error: bool) {
    let (bg, border, fg) = if is_error {
        (
            Color32::from_rgba_unmultiplied(239, 68, 68, 32),
            Color32::from_rgba_unmultiplied(239, 68, 68, 120),
            Color32::from_rgb(254, 202, 202),
        )
    } else {
        (
            Color32::from_rgba_unmultiplied(245, 158, 11, 28),
            Color32::from_rgba_unmultiplied(245, 158, 11, 110),
            Color32::from_rgb(253, 230, 138),
        )
    };
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0f32, border))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).size(12.0).color(fg));
        });
}
