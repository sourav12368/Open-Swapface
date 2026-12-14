//! Read-only probe for installed virtual cameras (OBS, NVIDIA Broadcast, v4l2loopback, …).
//! Used to tell the user where Live output can be sent. Nothing is changed on the system.

/// Name fragments that mark a camera as virtual.
const KNOWN_VIRTUAL_TOKENS: &[&str] = &[
    "obs",
    "virtual",
    "nvidia broadcast",
    "snap camera",
    "manycam",
    "splitcam",
    "xsplit",
    "droidcam",
    "iriun",
    "epoccam",
    "camo",
    "ndi",
    "youcam",
    "altercam",
    "loopback",
];

fn looks_virtual(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    KNOWN_VIRTUAL_TOKENS.iter().any(|tok| lower.contains(tok))
}

/// Friendly names of the virtual cameras found, sorted and de-duplicated.
pub fn probe_virtual_cameras() -> Vec<String> {
    let mut found = std::collections::BTreeSet::new();
    probe_os(&mut found);
    found.into_iter().collect()
}

/// Windows: DirectShow video-input filter instances and OBS COM registrations in the registry.
#[cfg(windows)]
fn probe_os(found: &mut std::collections::BTreeSet<String>) {
    use winreg::enums::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE, KEY_READ};
    use winreg::RegKey;

    const VIDEO_INPUT_CATEGORY: &str = "{860BB310-5D01-11d0-BD3B-00A0C911CE86}";
    let instance_paths = [
        (
            HKEY_LOCAL_MACHINE,
            format!(r"SOFTWARE\Classes\CLSID\{VIDEO_INPUT_CATEGORY}\Instance"),
        ),
        (
            HKEY_LOCAL_MACHINE,
            format!(r"SOFTWARE\WOW6432Node\Classes\CLSID\{VIDEO_INPUT_CATEGORY}\Instance"),
        ),
        (
            HKEY_CURRENT_USER,
            format!(r"Software\Classes\CLSID\{VIDEO_INPUT_CATEGORY}\Instance"),
        ),
    ];

    for (hive, subkey_path) in &instance_paths {
        let Ok(inst_key) = RegKey::predef(*hive).open_subkey_with_flags(subkey_path, KEY_READ)
        else {
            continue;
        };
        for name in inst_key.enum_keys().flatten() {
            if let Ok(dev_key) = inst_key.open_subkey_with_flags(&name, KEY_READ) {
                if let Ok(friendly) = dev_key.get_value::<String, _>("FriendlyName") {
                    if looks_virtual(&friendly) {
                        found.insert(friendly.trim().to_string());
                    }
                }
            }
        }
    }

    // Direct CLSID checks for OBS Virtual Camera / OBS-Camera COM registrations.
    let clsid_checks = [
        (
            r"SOFTWARE\Classes\CLSID\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}",
            "OBS Virtual Camera",
        ),
        (
            r"SOFTWARE\Classes\CLSID\{27B05C2D-93DC-474A-A5DA-9BBA34857380}",
            "OBS-Camera",
        ),
    ];
    let hklm = RegKey::predef(HKEY_LOCAL_MACHINE);
    for (clsid_path, fallback_label) in clsid_checks {
        if let Ok(k) = hklm.open_subkey_with_flags(clsid_path, KEY_READ) {
            let label = k
                .get_value::<String, _>("")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| fallback_label.to_string());
            found.insert(label);
        }
    }
}

/// Linux: V4L2 device names from sysfs (v4l2loopback devices show up here).
#[cfg(target_os = "linux")]
fn probe_os(found: &mut std::collections::BTreeSet<String>) {
    let Ok(entries) = std::fs::read_dir("/sys/class/video4linux") else {
        return;
    };
    for entry in entries.flatten() {
        if let Ok(name) = std::fs::read_to_string(entry.path().join("name")) {
            let name = name.trim();
            if looks_virtual(name) {
                found.insert(name.to_string());
            }
        }
    }
}

/// macOS: CoreMediaIO DAL plug-ins (older virtual cameras) and camera system extensions.
#[cfg(target_os = "macos")]
fn probe_os(found: &mut std::collections::BTreeSet<String>) {
    for dir in [
        "/Library/CoreMediaIO/Plug-Ins/DAL",
        "/Library/SystemExtensions",
    ] {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let stem = name.trim_end_matches(".plugin").to_string();
            if looks_virtual(&stem) {
                found.insert(stem);
            }
        }
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn probe_os(_found: &mut std::collections::BTreeSet<String>) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_name_matching() {
        assert!(looks_virtual("OBS Virtual Camera"));
        assert!(
            looks_virtual("Dummy video device (v4l2loopback)") || looks_virtual("v4l2 loopback")
        );
        assert!(!looks_virtual("Integrated Webcam"));
    }

    #[test]
    fn probe_does_not_panic() {
        let _ = probe_virtual_cameras();
    }
}
