#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod platform;
mod presets;
mod state;
mod theme;
mod ui_gallery;
mod ui_live;
mod ui_photo;
mod ui_settings;
mod ui_shared;
mod ui_sidebar_left;
mod ui_sidebar_right;
mod ui_video;
mod worker;

use std::path::PathBuf;

use eframe::egui_wgpu::{wgpu, WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use swapface_core::{get_vram_used_mb, APP_VERSION};

use crate::app::{OpenSwapfaceApp, TourConfig};

fn parse_cli_args() -> Result<Option<PathBuf>, String> {
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    let mut tour_dir: Option<PathBuf> = None;

    while i < args.len() {
        match args[i].as_str() {
            "--help" | "-h" => {
                let exe = swapface_platform::exe_name("open-swapface");
                println!(
                    "Open Swapface v{APP_VERSION}\n\
                     Usage: {exe} [OPTIONS]\n\
                     \n\
                     Options:\n\
                       --capture-ui-tour <DIR>   Run automated live window screenshot & VRAM check tour\n\
                       -h, --help                Show help"
                );
                std::process::exit(0);
            }
            "--capture-ui-tour" => {
                i += 1;
                if i >= args.len() {
                    return Err("--capture-ui-tour requires a destination directory".to_string());
                }
                tour_dir = Some(PathBuf::from(&args[i]));
            }
            other => {
                return Err(format!("Unknown argument: {other}"));
            }
        }
        i += 1;
    }

    Ok(tour_dir)
}

fn main() -> eframe::Result<()> {
    let tour_dir = match parse_cli_args() {
        Ok(d) => d,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    };

    let vram_before_mb = get_vram_used_mb(0);
    let tour_cfg = tour_dir.map(|output_dir| TourConfig {
        output_dir,
        vram_before_mb,
        wgpu_adapter_info: String::new(),
        wgpu_backend: String::new(),
    });

    // Enforce wgpu LowPower so Windows Optimus keeps GUI compositing on the AMD Radeon iGPU
    // (~0 MiB RTX 3050 VRAM overhead).
    let wgpu_options = WgpuConfiguration {
        wgpu_setup: WgpuSetup::CreateNew(WgpuSetupCreateNew {
            power_preference: wgpu::PowerPreference::LowPower,
            ..Default::default()
        }),
        ..Default::default()
    };

    let native_options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        viewport: egui::ViewportBuilder::default()
            .with_title("Open Swapface")
            .with_inner_size([1366.0, 768.0])
            .with_min_inner_size([1024.0, 640.0]),
        ..Default::default()
    };

    eframe::run_native(
        "Open Swapface",
        native_options,
        Box::new(move |cc| Ok(Box::new(OpenSwapfaceApp::new(cc, tour_cfg.clone())))),
    )
}
