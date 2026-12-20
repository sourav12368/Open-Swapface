use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use ndarray::Array3;

use crate::config::AppConfig;
use crate::detector::{DetectOptions, DetectedFace, FaceDetector};
use crate::error::Result;
use crate::imgproc::{
    align_face, apply_beauty_postprocess, resize_bgr, AlignTemplate, Affine2x3, BeautyParams,
    ImageBgr, Interpolation, MaskF32,
};
use crate::landmarker::FaceLandmarker;
use crate::live_portrait::{
    compute_eye_ratios_68, compute_lip_ratio_68, create_rotation, LivePortraitEngine, MotionResult,
};
use crate::lut::LutCache;
use crate::masker::{project_xseg_to_ffhq_occlusion, BisenetRegions, FaceMasker};
use crate::recognizer::{
    match_mapping_slot_to_face, select_target_faces, FaceIdentityMatcher, FaceRecognizer,
};
use crate::registry::ModelRegistry;
use crate::restorer::FaceRestorer;
use crate::schemas::{
    DetectedFaceSummary, FrameProcessContext, FrameProcessStats, MaskMode, ModelRole,
    SourceAnalyzeResult, SwapMode, SwapParams, TargetAnalyzeResult, TargetFaceSummary,
};
use crate::storage::{SourceFaceRecord, SourcePortraitRecord, SourceVault};
use crate::swapper::FaceSwapper;
use crate::telemetry::get_vram_used_mb;
use crate::tracker::{FaceTracker, SceneCutDetector};
use crate::vram::{LoadedSession, VramManager};

fn resolve_effective_lut(params: &SwapParams) -> Option<String> {
    if let Some(ref id) = params.lut_id {
        if !id.trim().is_empty() {
            return Some(id.clone());
        }
    }
    if let Some(ref lf) = params.look_filter {
        let mapped = match lf.trim().to_ascii_lowercase().as_str() {
            "warm" => Some("warm_glow"),
            "cinema" => Some("cinema_contrast"),
            "noir" => Some("monochrome_noir"),
            _ => None,
        };
        return mapped.map(str::to_string);
    }
    None
}

fn crop_thumbnail_rgb(image_bgr: &ImageBgr, bbox: &[f32; 4], size: usize) -> Vec<u8> {
    let bw = (bbox[2] - bbox[0]).max(8.0);
    let bh = (bbox[3] - bbox[1]).max(8.0);
    let pad_x = bw * 0.18;
    let pad_y = bh * 0.18;
    let ix1 = ((bbox[0] - pad_x).round().max(0.0) as usize).min(image_bgr.width);
    let iy1 = ((bbox[1] - pad_y).round().max(0.0) as usize).min(image_bgr.height);
    let ix2 = ((bbox[2] + pad_x).round() as usize).min(image_bgr.width);
    let iy2 = ((bbox[3] + pad_y).round() as usize).min(image_bgr.height);
    let crop = if ix2 > ix1 + 2 && iy2 > iy1 + 2 {
        image_bgr.crop_roi(ix1, iy1, ix2, iy2)
    } else {
        image_bgr.clone()
    };
    let thumb_bgr = resize_bgr(&crop, size, size, Interpolation::Linear);
    let mut rgb = Vec::with_capacity(size * size * 3);
    for px in thumb_bgr.data.chunks_exact(3) {
        rgb.push(px[2]);
        rgb.push(px[1]);
        rgb.push(px[0]);
    }
    rgb
}

fn generate_source_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id() as u128;
    let mixed = nanos ^ (pid << 48) ^ 0x517c_c1b7_2722_0a95_u128;
    format!("{mixed:016x}")
        .chars()
        .take(16)
        .collect()
}

fn image_bgr_to_array3(img: &ImageBgr) -> Array3<u8> {
    Array3::from_shape_vec((img.height, img.width, 3), img.data.clone())
        .expect("ImageBgr shape matches data len")
}

fn array3_to_image_bgr(arr: &Array3<u8>) -> ImageBgr {
    let (h, w, _) = arr.dim();
    let data = if let Some(sl) = arr.as_slice() {
        sl.to_vec()
    } else {
        arr.iter().copied().collect()
    };
    ImageBgr {
        width: w,
        height: h,
        data,
    }
}

#[derive(Clone, Debug)]
struct ResolvedAssignment {
    face: DetectedFace,
    embedding: Vec<f32>,
    source_id: Option<String>,
    source_face_index: usize,
}

#[derive(Clone, Debug)]
struct CachedSourceAssets {
    crop_512: ImageBgr,
    affine_512: Affine2x3,
    kps5_orig: [[f32; 2]; 5],
    hair_mask: Option<MaskF32>,
    head_mask: Option<MaskF32>,
    face_mask: Option<MaskF32>,
    kps68_ffhq: Option<Vec<[f32; 2]>>,
    lp_feature_volume: Option<(Vec<usize>, Vec<f32>)>,
    lp_source_motion: Option<MotionResult>,
}

/// Hyper-realistic end-to-end face/hair swap & LivePortrait orchestration engine (`SPEC.md` §5.3 & §6).
pub struct SwapEngine {
    config: AppConfig,
    #[allow(dead_code)]
    registry: Arc<ModelRegistry>,
    vram_manager: Arc<VramManager>,
    source_vault: Arc<SourceVault>,
    lut_cache: LutCache,
    detector: FaceDetector,
    tracker: FaceTracker,
    scene_cut: SceneCutDetector,
    recognizer: FaceRecognizer,
    identity_matcher: FaceIdentityMatcher,
    landmarker: FaceLandmarker,
    masker: FaceMasker,
    restorer: FaceRestorer,
    live_portrait: LivePortraitEngine,
    swapper: FaceSwapper,
    smoothed_motions: HashMap<u64, (MotionResult, f32, f32)>,
    frame_seq: u64,
}

impl SwapEngine {
    pub fn new(
        config: AppConfig,
        registry: Arc<ModelRegistry>,
        vram_manager: Arc<VramManager>,
        source_vault: Arc<SourceVault>,
    ) -> Self {
        Self {
            config,
            registry,
            vram_manager,
            source_vault,
            lut_cache: LutCache::new(),
            detector: FaceDetector::default(),
            tracker: FaceTracker::default(),
            scene_cut: SceneCutDetector::new(),
            recognizer: FaceRecognizer::new(),
            identity_matcher: FaceIdentityMatcher::new(),
            landmarker: FaceLandmarker::new(),
            masker: FaceMasker::new(),
            restorer: FaceRestorer::new(),
            live_portrait: LivePortraitEngine::new(),
            swapper: FaceSwapper::new(),
            smoothed_motions: HashMap::new(),
            frame_seq: 0,
        }
    }

    pub fn from_config(config: AppConfig) -> Result<Self> {
        let profile = config.active_profile_config();
        let registry = Arc::new(ModelRegistry::new(config.clone())?);
        let vram_manager = Arc::new(VramManager::new(
            config.clone(),
            Arc::clone(&registry),
            profile,
        ));
        let source_vault = Arc::new(SourceVault::new(16));
        Ok(Self::new(config, registry, vram_manager, source_vault))
    }

    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    pub fn vram_manager(&self) -> &Arc<VramManager> {
        &self.vram_manager
    }

    pub fn source_vault(&self) -> &Arc<SourceVault> {
        &self.source_vault
    }

    pub fn lut_cache(&self) -> &LutCache {
        &self.lut_cache
    }

    pub fn last_hyperswap_mask_stats(&self) -> Option<(f32, f32, f32)> {
        self.swapper.last_hyperswap_mask_stats
    }

    /// Reset all temporal caches keyed by `track_id` (`tracker`, `landmarker`, `masker`, `restorer`,
    /// `swapper`, `identity_matcher`, `smoothed_motions`).
    pub fn reset_temporal(&mut self) {
        self.tracker.reset();
        self.scene_cut.reset();
        self.landmarker.reset_temporal();
        self.masker.reset_temporal();
        self.restorer.reset_temporal();
        self.swapper.reset_temporal();
        self.identity_matcher.reset();
        self.smoothed_motions.clear();
        self.frame_seq = 0;
    }

    fn unload_roles(&self, roles: &[ModelRole]) {
        for &role in roles {
            if let Some(loaded) = self.vram_manager.get_loaded_for_role(role) {
                self.vram_manager.unload_model(&loaded.model.id);
            }
        }
    }

    pub fn prepare_for_pipeline(&self, params: &SwapParams) {
        let profile = self.vram_manager.profile();
        let want_restorer = params.restoration_enabled
            && profile.restorer_allowed
            && !(params.swap_mode == SwapMode::PortraitMimic && profile.vram_cap_mb < 4096);
        if !want_restorer {
            self.unload_roles(&[ModelRole::Restorer]);
        }
    }

    fn ensure_landmarker_session(
        &self,
        prefer_fast: bool,
        exclude_roles: &HashSet<ModelRole>,
    ) -> Option<Arc<LoadedSession>> {
        if prefer_fast {
            if let Some(fast) = self.vram_manager.ensure_optional_role(
                ModelRole::Landmarker,
                Some("fan_68_5"),
                Some(exclude_roles),
            ) {
                return Some(fast);
            }
        } else if let Some(hq) = self.vram_manager.ensure_optional_role(
            ModelRole::Landmarker,
            Some("2dfan4"),
            Some(exclude_roles),
        ) {
            return Some(hq);
        }
        self.vram_manager
            .ensure_optional_role(ModelRole::Landmarker, None, Some(exclude_roles))
    }

    fn detect_with_fallback(
        &mut self,
        frame: &ImageBgr,
        opts: &DetectOptions,
        roi_hints: Option<&[[f32; 4]]>,
    ) -> Result<Vec<DetectedFace>> {
        let det_sess = self
            .vram_manager
            .ensure_role_loaded(ModelRole::Detector, None, false, None)?;
        let mut faces = self
            .detector
            .detect(&det_sess, &[], frame, opts, roi_hints)?;

        let top_score = faces.iter().map(|f| f.score).fold(0.0f32, f32::max);
        let need_fb = faces.is_empty() || top_score < (opts.score_thresh + 0.12).max(0.56);
        if need_fb {
            if let Some(fb) =
                self.vram_manager
                    .ensure_optional_role(ModelRole::Detector, Some("yoloface_8n"), None)
            {
                if fb.model.id != det_sess.model.id {
                    let fb_faces = self.detector.detect(&fb, &[], frame, opts, roi_hints)?;
                    if !fb_faces.is_empty() {
                        faces.extend(fb_faces);
                    }
                    // Restore primary SCRFD detector so subsequent frames do not thrash
                    let _ = self
                        .vram_manager
                        .ensure_role_loaded(ModelRole::Detector, None, false, None);
                }
            }
        }
        Ok(faces)
    }

    pub fn detect_faces(&mut self, frame: &ImageBgr, score_thresh: f32) -> Result<Vec<DetectedFace>> {
        let opts = DetectOptions {
            score_thresh,
            ..DetectOptions::default()
        };
        self.detect_with_fallback(frame, &opts, None)
    }

    /// Analyze a source portrait image (`BGR`), extract 512-d ArcFace embeddings & `FFHQ_512` crops,
    /// and store into `SourceVault`.
    pub fn analyze_source(&mut self, image_bgr: &[u8], w: u32, h: u32) -> Result<SourceAnalyzeResult> {
        let img = ImageBgr::new(w as usize, h as usize, image_bgr.to_vec())?;
        let opts = DetectOptions {
            score_thresh: 0.42,
            multi_scale: true,
            retry_rotated: true,
            refine_crops: true,
            ..DetectOptions::default()
        };
        let faces = self.detect_with_fallback(&img, &opts, None)?;

        let mut rec_excl = HashSet::new();
        rec_excl.insert(ModelRole::Detector);
        let rec_sess = self.vram_manager.ensure_role_loaded(
            ModelRole::Recognizer,
            None,
            false,
            Some(&rec_excl),
        )?;

        let mut summaries = Vec::with_capacity(faces.len());
        let mut face_records = Vec::with_capacity(faces.len());
        for (idx, face) in faces.iter().enumerate() {
            let emb = self.recognizer.extract_embedding(&rec_sess, &img, face)?;
            let (crop512, _) = align_face(&img, &face.kps5, 512, AlignTemplate::Ffhq512, face.kps_scores);
            let thumb_rgb = crop_thumbnail_rgb(&img, &face.bbox, 96);
            let summary = DetectedFaceSummary {
                index: idx,
                bbox: [
                    (face.bbox[0] * 100.0).round() / 100.0,
                    (face.bbox[1] * 100.0).round() / 100.0,
                    (face.bbox[2] * 100.0).round() / 100.0,
                    (face.bbox[3] * 100.0).round() / 100.0,
                ],
                score: (face.score * 10000.0).round() / 10000.0,
                thumbnail_b64: String::new(),
                thumbnail_rgb: thumb_rgb,
                thumbnail_w: 96,
                thumbnail_h: 96,
            };
            summaries.push(summary.clone());
            face_records.push(SourceFaceRecord {
                summary,
                embedding: emb,
                kps5: face.kps5,
                kps68: face.kps68.clone(),
                kps68_ffhq_512: None,
                ffhq_512_bgr: Some(image_bgr_to_array3(&crop512)),
                hair_mask_512: None,
                head_mask_512: None,
                lp_feature_volume: None,
                lp_source_motion: None,
            });
        }

        let source_id = generate_source_id();
        self.source_vault.insert(SourcePortraitRecord {
            source_id: source_id.clone(),
            label: None,
            width: w,
            height: h,
            faces: face_records,
        });

        Ok(SourceAnalyzeResult {
            source_id,
            faces: summaries,
        })
    }

    /// Pre-cache LivePortrait `feature_volume` & `source_motion` in `SourceVault` RAM for a source face.
    pub fn cache_source_live_portrait(&self, source_id: &str, face_idx: usize) -> Result<bool> {
        let Some(rec) = self.source_vault.get(source_id) else {
            return Ok(false);
        };
        if face_idx >= rec.faces.len() {
            return Ok(false);
        }
        let Some(arr) = &rec.faces[face_idx].ffhq_512_bgr else {
            return Ok(false);
        };
        let crop_512 = array3_to_image_bgr(arr);
        let mut protect = HashSet::new();
        protect.insert(ModelRole::Detector);
        let Some(feat_sess) = self.vram_manager.ensure_optional_role(
            ModelRole::PortraitFeature,
            None,
            Some(&protect),
        ) else {
            return Ok(false);
        };
        protect.insert(ModelRole::PortraitFeature);
        let Some(mot_sess) = self.vram_manager.ensure_optional_role(
            ModelRole::PortraitMotion,
            None,
            Some(&protect),
        ) else {
            return Ok(false);
        };

        let fv = self.live_portrait.extract_feature_volume(&feat_sess, &crop_512)?;
        let mot = self.live_portrait.extract_motion(&mot_sess, &crop_512)?;
        self.unload_roles(&[ModelRole::PortraitFeature]);

        let mut updated = (*rec).clone();
        updated.faces[face_idx].lp_feature_volume = Some(fv);
        updated.faces[face_idx].lp_source_motion = Some(mot.to_vec());
        self.source_vault.insert(updated);
        Ok(true)
    }

    /// Analyze a target image (`BGR`) for detected faces, thumbnails, and ArcFace embeddings.
    pub fn analyze_target(
        &mut self,
        image_bgr: &[u8],
        w: u32,
        h: u32,
        thresh: f32,
    ) -> Result<TargetAnalyzeResult> {
        let img = ImageBgr::new(w as usize, h as usize, image_bgr.to_vec())?;
        let opts = DetectOptions {
            score_thresh: thresh,
            ..DetectOptions::default()
        };
        let faces = self.detect_with_fallback(&img, &opts, None)?;

        let mut rec_excl = HashSet::new();
        rec_excl.insert(ModelRole::Detector);
        let rec_sess = if !faces.is_empty() {
            self.vram_manager
                .ensure_optional_role(ModelRole::Recognizer, None, Some(&rec_excl))
        } else {
            None
        };

        let mut summaries = Vec::with_capacity(faces.len());
        for (idx, face) in faces.iter().enumerate() {
            let mut emb_norm = 0.0f32;
            let mut emb_vec = None;
            if let Some(rs) = &rec_sess {
                let emb = self.recognizer.extract_embedding(rs, &img, face)?;
                emb_norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt();
                emb_vec = Some(emb);
            }
            let thumb_rgb = crop_thumbnail_rgb(&img, &face.bbox, 96);
            summaries.push(TargetFaceSummary {
                index: idx,
                bbox: [
                    (face.bbox[0] * 100.0).round() / 100.0,
                    (face.bbox[1] * 100.0).round() / 100.0,
                    (face.bbox[2] * 100.0).round() / 100.0,
                    (face.bbox[3] * 100.0).round() / 100.0,
                ],
                score: (face.score * 10000.0).round() / 10000.0,
                thumbnail_b64: String::new(),
                thumbnail_rgb: thumb_rgb,
                thumbnail_w: 96,
                thumbnail_h: 96,
                embedding_norm: (emb_norm * 10000.0).round() / 10000.0,
                embedding: emb_vec,
            });
        }

        Ok(TargetAnalyzeResult {
            width: w,
            height: h,
            faces: summaries,
        })
    }

    fn resolve_assignments(
        &mut self,
        frame: &ImageBgr,
        faces: &[DetectedFace],
        ctx: &FrameProcessContext<'_>,
    ) -> Result<Vec<ResolvedAssignment>> {
        if faces.is_empty() {
            return Ok(Vec::new());
        }

        if !ctx.face_mappings.is_empty() {
            let need_target_embs = ctx
                .face_mappings
                .iter()
                .any(|s| s.target_embedding.is_some() && s.source_id.is_some());
            let mut target_embs: Option<Vec<Vec<f32>>> = None;
            if need_target_embs {
                let mut excl = HashSet::new();
                excl.insert(ModelRole::Detector);
                excl.insert(ModelRole::Swapper);
                if let Some(rec_sess) =
                    self.vram_manager
                        .ensure_optional_role(ModelRole::Recognizer, None, Some(&excl))
                {
                    let mut embs = Vec::with_capacity(faces.len());
                    for f in faces {
                        let (raw_emb, q) = self
                            .recognizer
                            .extract_embedding_with_quality(&rec_sess, frame, f, true, true)?;
                        let proto = if let Some(tid) = f.track_id {
                            self.identity_matcher.update_prototype(tid, &raw_emb, q)
                        } else {
                            raw_emb
                        };
                        embs.push(proto);
                    }
                    target_embs = Some(embs);
                }
            }

            let mut used = vec![false; faces.len()];
            let mut assignments = Vec::new();
            for slot in ctx.face_mappings {
                let Some(ref sid) = slot.source_id else {
                    if slot.target_face_index < used.len() {
                        used[slot.target_face_index] = true;
                    }
                    continue;
                };
                let Some(src_rec) = self.source_vault.get(sid) else {
                    continue;
                };
                let Some(src_face) = src_rec.faces.get(slot.source_face_index) else {
                    continue;
                };
                if let Some(chosen_idx) = match_mapping_slot_to_face(
                    slot,
                    faces.len(),
                    target_embs.as_deref(),
                    &used,
                    ctx.params.similarity_threshold,
                ) {
                    used[chosen_idx] = true;
                    assignments.push(ResolvedAssignment {
                        face: faces[chosen_idx].clone(),
                        embedding: src_face.embedding.clone(),
                        source_id: Some(sid.clone()),
                        source_face_index: slot.source_face_index,
                    });
                }
            }
            return Ok(assignments);
        }

        let resolved_source_id = ctx
            .source_id
            .map(str::to_string)
            .or_else(|| self.source_vault.list_ids().last().cloned());
        let Some(sid) = resolved_source_id else {
            return Ok(Vec::new());
        };
        let Some(src_rec) = self.source_vault.get(&sid) else {
            return Ok(Vec::new());
        };
        let Some(src_face) = src_rec
            .faces
            .get(ctx.source_face_index)
            .or_else(|| src_rec.faces.first())
        else {
            return Ok(Vec::new());
        };
        let s_idx = if ctx.source_face_index < src_rec.faces.len() {
            ctx.source_face_index
        } else {
            0
        };

        let selected_indices = select_target_faces(
            faces,
            ctx.params.target_face_mode,
            ctx.params.target_face_index,
        );
        Ok(selected_indices
            .into_iter()
            .map(|idx| ResolvedAssignment {
                face: faces[idx].clone(),
                embedding: src_face.embedding.clone(),
                source_id: Some(sid.clone()),
                source_face_index: s_idx,
            })
            .collect())
    }

    fn ensure_source_ffhq_assets(
        &mut self,
        source_id: Option<&str>,
        s_idx: usize,
        need_lp: bool,
        need_hair: bool,
        need_kps68: bool,
        prefer_fast_landmarker: bool,
        protected_roles: &HashSet<ModelRole>,
    ) -> Result<Option<CachedSourceAssets>> {
        let Some(sid) = source_id else {
            return Ok(None);
        };
        let Some(rec) = self.source_vault.get(sid) else {
            return Ok(None);
        };
        let Some(face_rec) = rec.faces.get(s_idx) else {
            return Ok(None);
        };
        let Some(arr) = &face_rec.ffhq_512_bgr else {
            return Ok(None);
        };

        let crop_512 = array3_to_image_bgr(arr);
        let (_, affine_512) = align_face(
            &ImageBgr::zeros(1, 1),
            &face_rec.kps5,
            512,
            AlignTemplate::Ffhq512,
            None,
        );

        let mut updated = (*rec).clone();
        let mut dirty = false;

        if (need_hair || need_lp) && updated.faces[s_idx].head_mask_512.is_none() {
            if let Some(bise_sess) = self.vram_manager.ensure_optional_role(
                ModelRole::Parser,
                None,
                Some(protected_roles),
            ) {
                let regions = self.masker.predict_bisenet_regions(&bise_sess, &crop_512)?;
                updated.faces[s_idx].head_mask_512 = Some(regions.head_mask.data.clone());
                let hair_vec = if regions.hair_ratio >= 0.02 {
                    regions.hair_ear_mask.data
                } else {
                    vec![0.0f32; 512 * 512]
                };
                updated.faces[s_idx].hair_mask_512 = Some(hair_vec);
                dirty = true;
            }
        }

        if need_kps68 && updated.faces[s_idx].kps68_ffhq_512.is_none() {
            let kps5_ffhq_vec = affine_512.transform_points(&face_rec.kps5);
            let mut kps5_ffhq = [[0.0f32; 2]; 5];
            kps5_ffhq.copy_from_slice(&kps5_ffhq_vec[..5]);
            let src_face = DetectedFace {
                bbox: [40.0, 40.0, 472.0, 472.0],
                score: 1.0,
                kps5: kps5_ffhq,
                kps68: None,
                kps_scores: None,
                pose_roll_deg: 0.0,
                detector_id: "source_ffhq".to_string(),
                track_id: None,
            };
            let land_sess = self.ensure_landmarker_session(prefer_fast_landmarker, protected_roles);
            let k68 = self.landmarker.predict_68(
                land_sess.as_deref(),
                &crop_512,
                &src_face,
                0.0,
                false,
                None,
            )?;
            updated.faces[s_idx].kps68_ffhq_512 = Some(k68);
            dirty = true;
        }

        if need_lp
            && (updated.faces[s_idx].lp_feature_volume.is_none()
                || updated.faces[s_idx].lp_source_motion.is_none())
        {
            let feat_sess = self.vram_manager.ensure_optional_role(
                ModelRole::PortraitFeature,
                None,
                Some(protected_roles),
            );
            let mut mot_prot = protected_roles.clone();
            mot_prot.insert(ModelRole::PortraitFeature);
            let mot_sess = self.vram_manager.ensure_optional_role(
                ModelRole::PortraitMotion,
                None,
                Some(&mot_prot),
            );
            if let (Some(fs), Some(ms)) = (feat_sess, mot_sess) {
                if updated.faces[s_idx].lp_feature_volume.is_none() {
                    updated.faces[s_idx].lp_feature_volume =
                        Some(self.live_portrait.extract_feature_volume(&fs, &crop_512)?);
                    dirty = true;
                }
                if updated.faces[s_idx].lp_source_motion.is_none() {
                    let mot = self.live_portrait.extract_motion(&ms, &crop_512)?;
                    updated.faces[s_idx].lp_source_motion = Some(mot.to_vec());
                    dirty = true;
                }
            }
        }

        if dirty {
            self.source_vault.insert(updated.clone());
        }

        let f_rec = &updated.faces[s_idx];
        let head_mask = f_rec
            .head_mask_512
            .as_ref()
            .and_then(|d| MaskF32::new(512, 512, d.clone()).ok());
        let hair_mask = f_rec
            .hair_mask_512
            .as_ref()
            .and_then(|d| MaskF32::new(512, 512, d.clone()).ok());
        let face_mask = head_mask.as_ref().map(|hm| {
            let data = match &hair_mask {
                Some(hair) => hm
                    .data
                    .iter()
                    .zip(hair.data.iter())
                    .map(|(&h, &hr)| (h - hr * 0.9).clamp(0.0, 1.0))
                    .collect(),
                None => hm.data.clone(),
            };
            MaskF32 {
                width: 512,
                height: 512,
                data,
            }
        });

        Ok(Some(CachedSourceAssets {
            crop_512,
            affine_512,
            kps5_orig: f_rec.kps5,
            hair_mask,
            head_mask,
            face_mask,
            kps68_ffhq: f_rec.kps68_ffhq_512.clone(),
            lp_feature_volume: f_rec.lp_feature_volume.clone(),
            lp_source_motion: f_rec
                .lp_source_motion
                .as_deref()
                .and_then(MotionResult::from_slice),
        }))
    }

    fn smooth_target_motion(
        &mut self,
        track_id: u64,
        m_d: MotionResult,
        tgt_eye: f32,
        tgt_lip: f32,
    ) -> (MotionResult, f32, f32) {
        let Some((prev_m, prev_eye, prev_lip)) = self.smoothed_motions.get(&track_id).cloned()
        else {
            self.smoothed_motions
                .insert(track_id, (m_d.clone(), tgt_eye, tgt_lip));
            return (m_d, tgt_eye, tgt_lip);
        };

        let exp_speed = m_d
            .exp
            .iter()
            .zip(prev_m.exp.iter())
            .map(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()))
            .fold(0.0f32, f32::max);
        let pose_speed = (m_d.pitch - prev_m.pitch)
            .abs()
            .max((m_d.yaw - prev_m.yaw).abs())
            .max((m_d.roll - prev_m.roll).abs());
        if pose_speed > 26.0 || exp_speed > 0.35 {
            self.smoothed_motions
                .insert(track_id, (m_d.clone(), tgt_eye, tgt_lip));
            return (m_d, tgt_eye, tgt_lip);
        }

        let a_exp = (0.55 + exp_speed * 10.0).clamp(0.55, 0.96);
        let a_pose = (0.45 + pose_speed * 0.08).clamp(0.45, 0.92);

        let p = prev_m.pitch + a_pose * (m_d.pitch - prev_m.pitch);
        let y = prev_m.yaw + a_pose * (m_d.yaw - prev_m.yaw);
        let r = prev_m.roll + a_pose * (m_d.roll - prev_m.roll);
        let scale = prev_m.scale + a_pose * (m_d.scale - prev_m.scale);
        let translation = [
            prev_m.translation[0] + a_pose * (m_d.translation[0] - prev_m.translation[0]),
            prev_m.translation[1] + a_pose * (m_d.translation[1] - prev_m.translation[1]),
            prev_m.translation[2] + a_pose * (m_d.translation[2] - prev_m.translation[2]),
        ];
        let exp: Vec<[f32; 3]> = prev_m
            .exp
            .iter()
            .zip(m_d.exp.iter())
            .map(|(pm, cm)| {
                [
                    pm[0] + a_exp * (cm[0] - pm[0]),
                    pm[1] + a_exp * (cm[1] - pm[1]),
                    pm[2] + a_exp * (cm[2] - pm[2]),
                ]
            })
            .collect();
        let rot = create_rotation(p, y, r);
        let canonical_kp =
            MotionResult::compute_canonical_kp(&m_d.kp, &rot, &exp, scale, translation);
        let smoothed = MotionResult {
            pitch: p,
            yaw: y,
            roll: r,
            scale,
            translation,
            exp,
            kp: m_d.kp,
            rotation: rot,
            canonical_kp,
        };
        let s_eye = prev_eye + a_exp * (tgt_eye - prev_eye);
        let s_lip = prev_lip + a_exp * (tgt_lip - prev_lip);
        self.smoothed_motions
            .insert(track_id, (smoothed.clone(), s_eye, s_lip));
        (smoothed, s_eye, s_lip)
    }

    fn try_portrait_mimic(
        &mut self,
        frame: &mut ImageBgr,
        assignments: &[ResolvedAssignment],
        params: &SwapParams,
        use_temporal: bool,
        live_fast: bool,
        timestamp_s: f64,
    ) -> Result<Option<usize>> {
        let profile = self.vram_manager.profile();
        if profile.vram_cap_mb < 4096 {
            // Unload swapper, restorer, occlusion, recognizer upfront on < 4096 MiB (`SPEC.md` §5.2.4)
            self.unload_roles(&[
                ModelRole::Swapper,
                ModelRole::Restorer,
                ModelRole::Occlusion,
                ModelRole::Recognizer,
            ]);
        } else {
            self.unload_roles(&[ModelRole::Recognizer, ModelRole::Swapper, ModelRole::Occlusion]);
        }

        let mut det_excl = HashSet::new();
        det_excl.insert(ModelRole::Detector);
        let Some(gen_sess) = self.vram_manager.ensure_optional_role(
            ModelRole::PortraitGenerator,
            None,
            Some(&det_excl),
        ) else {
            return Ok(None);
        };
        det_excl.insert(ModelRole::PortraitGenerator);
        let Some(mot_sess) = self.vram_manager.ensure_optional_role(
            ModelRole::PortraitMotion,
            None,
            Some(&det_excl),
        ) else {
            return Ok(None);
        };

        let mut mimic_protect = HashSet::from([
            ModelRole::Detector,
            ModelRole::Parser,
            ModelRole::Landmarker,
            ModelRole::PortraitGenerator,
            ModelRole::PortraitMotion,
            ModelRole::PortraitStitcher,
            ModelRole::PortraitEye,
            ModelRole::PortraitLip,
        ]);

        let stitch_sess = self.vram_manager.ensure_optional_role(
            ModelRole::PortraitStitcher,
            None,
            Some(&det_excl),
        );
        let eye_sess =
            self.vram_manager
                .ensure_optional_role(ModelRole::PortraitEye, None, Some(&det_excl));
        let lip_sess =
            self.vram_manager
                .ensure_optional_role(ModelRole::PortraitLip, None, Some(&det_excl));
        let bise_sess = if matches!(
            params.mask_mode,
            MaskMode::Auto | MaskMode::Fused | MaskMode::Bisenet
        ) {
            self.vram_manager
                .ensure_optional_role(ModelRole::Parser, None, Some(&det_excl))
        } else {
            None
        };
        let land_sess =
            self.ensure_landmarker_session(live_fast || use_temporal, &det_excl);

        let mut assets_list = Vec::with_capacity(assignments.len());
        for a in assignments {
            let assets = self.ensure_source_ffhq_assets(
                a.source_id.as_deref(),
                a.source_face_index,
                true,
                params.include_hair,
                true,
                live_fast || use_temporal,
                &mimic_protect,
            )?;
            let Some(ass) = assets else {
                return Ok(None);
            };
            if ass.lp_feature_volume.is_none() || ass.lp_source_motion.is_none() {
                return Ok(None);
            }
            assets_list.push(ass);
        }

        // `feature_volume` is now cached in SourceVault RAM; unload `portrait_feature` VRAM
        self.unload_roles(&[ModelRole::PortraitFeature]);
        mimic_protect.remove(&ModelRole::PortraitFeature);

        let use_restorer = params.restoration_enabled
            && profile.restorer_allowed
            && params.restoration_strength > 0.001
            && profile.vram_cap_mb >= 4096;

        let mut swapped_count = 0usize;
        for (a, assets) in assignments.iter().zip(assets_list.iter()) {
            let (fv_shape, fv) = assets.lp_feature_volume.as_ref().unwrap();
            let m_s = assets.lp_source_motion.as_ref().unwrap();

            let (tgt_ffhq, m_tgt_ffhq) = align_face(
                frame,
                &a.face.kps5,
                512,
                AlignTemplate::Ffhq512,
                a.face.kps_scores,
            );
            let mut m_d = self.live_portrait.extract_motion(&mot_sess, &tgt_ffhq)?;
            let tgt_kps68 = self.landmarker.predict_68(
                land_sess.as_deref(),
                frame,
                &a.face,
                if use_temporal {
                    params.face_tracking_smoothing
                } else {
                    0.0
                },
                use_temporal,
                Some(timestamp_s),
            )?;

            let src_eye = compute_eye_ratios_68(assets.kps68_ffhq.as_deref());
            let src_lip = compute_lip_ratio_68(assets.kps68_ffhq.as_deref());
            let tgt_eye_pair = compute_eye_ratios_68(Some(&tgt_kps68));
            let mut tgt_eye = (tgt_eye_pair.0 + tgt_eye_pair.1) * 0.5;
            let mut tgt_lip = compute_lip_ratio_68(Some(&tgt_kps68));

            if use_temporal {
                if let Some(tid) = a.face.track_id {
                    let sm = self.smooth_target_motion(tid, m_d, tgt_eye, tgt_lip);
                    m_d = sm.0;
                    tgt_eye = sm.1;
                    tgt_lip = sm.2;
                }
            }

            let gen_512 = self.live_portrait.animate_portrait(
                fv_shape,
                fv,
                m_s,
                &m_d,
                &gen_sess,
                stitch_sess.as_deref(),
                eye_sess.as_deref(),
                lip_sess.as_deref(),
                src_eye,
                tgt_eye,
                src_lip,
                tgt_lip,
                params.expression_mimic_strength,
                params.portrait_head_follow,
            )?;

            let mut tgt_cloth_hat = None;
            let mut tgt_cloth_only = None;
            let mut tgt_raw_head = None;
            let mut tgt_skin_mask = None;
            let mut gen_head_mask = assets.head_mask.clone();
            let mut gen_face_mask = assets.face_mask.clone();
            let mut gen_skin_mask = assets.face_mask.clone();
            let mut gen_hair_mask = assets.hair_mask.clone();

            if let Some(bs) = &bise_sess {
                let mut tgt_reg = self.masker.predict_bisenet_regions(bs, &tgt_ffhq)?;
                let mut gen_reg = self.masker.predict_bisenet_regions(bs, &gen_512)?;
                if use_temporal {
                    if let Some(tid) = a.face.track_id {
                        tgt_reg = self.masker.smooth_bisenet_regions(
                            &tgt_reg,
                            Some(tid),
                            params.face_tracking_smoothing,
                        );
                        gen_reg = self.masker.smooth_bisenet_regions(
                            &gen_reg,
                            Some(tid ^ 0x8000_0000_0000_0000),
                            params.face_tracking_smoothing,
                        );
                    }
                }
                tgt_cloth_hat = Some(tgt_reg.cloth_hat_mask);
                tgt_cloth_only = Some(tgt_reg.cloth_only_mask);
                tgt_raw_head = Some(tgt_reg.raw_head_union_mask);
                tgt_skin_mask = tgt_reg.skin_mask.or(Some(tgt_reg.swap_mask));
                gen_head_mask = Some(gen_reg.head_mask);
                gen_face_mask = Some(gen_reg.swap_mask.clone());
                gen_skin_mask = gen_reg.skin_mask.or(Some(gen_reg.swap_mask));
                gen_hair_mask = Some(gen_reg.hair_ear_mask);
            }

            let rest_sess = if use_restorer {
                self.vram_manager.ensure_optional_role(
                    ModelRole::Restorer,
                    None,
                    Some(&mimic_protect),
                )
            } else {
                None
            };
            let restorer_ref = &self.restorer;
            let r_str = params.restoration_strength;
            let restorer_fn = rest_sess.as_ref().map(|rs| {
                move |crop: &ImageBgr, _skin: Option<&MaskF32>| -> Result<ImageBgr> {
                    restorer_ref.restore_crop(rs, crop, r_str, 0.5)
                }
            });

            self.swapper.composite_portrait_mimic(
                frame,
                &gen_512,
                gen_head_mask.as_ref(),
                gen_face_mask.as_ref(),
                gen_skin_mask.as_ref(),
                gen_hair_mask.as_ref(),
                &tgt_ffhq,
                &m_tgt_ffhq,
                tgt_skin_mask.as_ref(),
                tgt_cloth_hat.as_ref(),
                tgt_cloth_only.as_ref(),
                tgt_raw_head.as_ref(),
                params,
                restorer_fn,
                live_fast,
                if use_temporal { a.face.track_id } else { None },
            )?;
            swapped_count += 1;
        }

        Ok(Some(swapped_count))
    }

    /// Process a single `ImageBgr` frame in-place (`PortraitMimic`, `FullSwap`, or `Natural`)
    /// + beauty + `.cube` LUT grading, returning `FrameProcessStats`.
    pub fn process_frame(
        &mut self,
        frame: &mut ImageBgr,
        ctx: &FrameProcessContext<'_>,
    ) -> Result<FrameProcessStats> {
        let t_start = Instant::now();
        self.frame_seq += 1;
        let timestamp_s = self.frame_seq as f64 * (1.0 / 30.0);

        let mut scene_cut = false;
        if ctx.use_temporal {
            scene_cut = self.scene_cut.check_and_update(frame);
            if scene_cut {
                self.reset_temporal();
                self.frame_seq = 1;
                let _ = self.scene_cut.check_and_update(frame);
            }
        }

        let profile = self.vram_manager.profile();
        let using_gpu = self.vram_manager.primary_execution_provider() != "CPUExecutionProvider";
        let detect_every_n = if ctx.live_fast {
            profile.effective_detect_every_n(using_gpu).max(1)
        } else {
            1
        };

        let prof_stages = crate::profiling::stage_profiling_enabled();
        let t_det0 = Instant::now();
        let raw_faces = if ctx.use_temporal
            && !scene_cut
            && detect_every_n > 1
            && (self.frame_seq % detect_every_n as u64) != 1
            && !self.tracker.last_faces().is_empty()
        {
            self.tracker.last_faces().to_vec()
        } else {
            let opts = DetectOptions {
                score_thresh: ctx.params.face_detection_threshold,
                multi_scale: !ctx.live_fast,
                retry_rotated: !ctx.live_fast && !ctx.use_temporal,
                refine_crops: !ctx.live_fast,
                ..DetectOptions::default()
            };
            let hints = if ctx.use_temporal {
                let h = self.tracker.roi_hints();
                if h.is_empty() { None } else { Some(h) }
            } else {
                None
            };
            self.detect_with_fallback(frame, &opts, hints.as_deref())?
        };

        let t_det_ms = t_det0.elapsed().as_secs_f64() * 1000.0;
        let mut stages = crate::schemas::StageTimings {
            detect_ms: t_det_ms,
            ..Default::default()
        };
        let faces = if ctx.use_temporal {
            self.tracker.update(
                &raw_faces,
                ctx.params.face_tracking_smoothing,
                ctx.params.hold_lost_face,
                Some(timestamp_s),
            )
        } else {
            raw_faces
        };

        let t_assign0 = Instant::now();
        let assignments = self.resolve_assignments(frame, &faces, ctx)?;
        stages.assign_ms = t_assign0.elapsed().as_secs_f64() * 1000.0;
        let mut faces_swapped = 0usize;
        let mut target_kps68_map: Vec<Option<Vec<[f32; 2]>>> = vec![None; assignments.len()];

        if !assignments.is_empty() && ctx.params.swap_strength > 0.001 {
            let mut used_mimic = false;
            if ctx.params.swap_mode == SwapMode::PortraitMimic {
                if let Some(cnt) = self.try_portrait_mimic(
                    frame,
                    &assignments,
                    ctx.params,
                    ctx.use_temporal,
                    ctx.live_fast,
                    timestamp_s,
                )? {
                    faces_swapped = cnt;
                    used_mimic = true;
                }
            }

            if !used_mimic {
                if profile.vram_cap_mb < 4096 {
                    self.unload_roles(&[
                        ModelRole::PortraitFeature,
                        ModelRole::PortraitMotion,
                        ModelRole::PortraitGenerator,
                        ModelRole::PortraitStitcher,
                        ModelRole::PortraitEye,
                        ModelRole::PortraitLip,
                    ]);
                }

                let mut det_excl = HashSet::from([ModelRole::Detector]);
                let swap_sess = self.vram_manager.ensure_role_loaded(
                    ModelRole::Swapper,
                    ctx.params.swapper_model_id.as_deref(),
                    false,
                    Some(&det_excl),
                )?;

                let use_restorer = ctx.params.restoration_enabled
                    && profile.restorer_allowed
                    && ctx.params.restoration_strength > 0.001
                    && !(ctx.live_fast
                        && (ctx.params.swap_mode == SwapMode::Natural
                            || profile.vram_cap_mb < 4096));
                if !use_restorer {
                    self.unload_roles(&[ModelRole::Restorer]);
                } else {
                    // Drop idle recognizer before GFPGAN so 4 GB VRAM stays thrash-free
                    self.unload_roles(&[ModelRole::Recognizer]);
                }

                det_excl.insert(ModelRole::Swapper);
                let bisenet_sess = if matches!(
                    ctx.params.mask_mode,
                    MaskMode::Auto | MaskMode::Fused | MaskMode::Bisenet
                ) {
                    self.vram_manager.ensure_optional_role(
                        ModelRole::Parser,
                        None,
                        Some(&det_excl),
                    )
                } else {
                    None
                };

                let skip_xseg =
                    ctx.live_fast && ctx.params.mask_mode == MaskMode::Auto && bisenet_sess.is_some();
                let mut xseg_excl = det_excl.clone();
                xseg_excl.insert(ModelRole::Parser);
                let xseg_sess = if ctx.params.occlusion_enabled
                    && matches!(
                        ctx.params.mask_mode,
                        MaskMode::Auto | MaskMode::Fused | MaskMode::Xseg
                    )
                    && !skip_xseg
                {
                    self.vram_manager.ensure_optional_role(
                        ModelRole::Occlusion,
                        None,
                        Some(&xseg_excl),
                    )
                } else {
                    None
                };

                let is_full_swap = ctx.params.swap_mode == SwapMode::FullSwap;
                let want_shape = is_full_swap && ctx.params.face_structure_strength > 0.01;
                let want_hair =
                    is_full_swap && ctx.params.include_hair && bisenet_sess.is_some();
                let eff_temporal = if ctx.use_temporal {
                    ctx.params.face_tracking_smoothing
                } else {
                    0.0
                };

                let t_lm0 = Instant::now();
                // Landmarks: fast `fan_68_5` on video/live, `2dfan4` on still photos
                if want_shape || want_hair {
                    let land_sess =
                        self.ensure_landmarker_session(ctx.live_fast || ctx.use_temporal, &det_excl);
                    for (idx, a) in assignments.iter().enumerate() {
                        if let Some(ref k68) = a.face.kps68 {
                            target_kps68_map[idx] = Some(k68.clone());
                        } else {
                            let k68 = self.landmarker.predict_68(
                                land_sess.as_deref(),
                                frame,
                                &a.face,
                                eff_temporal,
                                ctx.use_temporal,
                                Some(timestamp_s),
                            )?;
                            target_kps68_map[idx] = Some(k68);
                        }
                    }
                }
                let t_lm_ms = t_lm0.elapsed().as_secs_f64() * 1000.0;

                // Step 1: Single-Pass BiSeNet in `FFHQ_512` space BEFORE face swap (runs at most ONCE per face)
                let t_bise0 = Instant::now();
                let mut ffhq_data: Vec<Option<(ImageBgr, Affine2x3, BisenetRegions)>> =
                    Vec::with_capacity(assignments.len());
                if let Some(ref bs) = bisenet_sess {
                    for a in &assignments {
                        let (tgt_ffhq, m_tgt_ffhq) = align_face(
                            frame,
                            &a.face.kps5,
                            512,
                            AlignTemplate::Ffhq512,
                            a.face.kps_scores,
                        );
                        let raw_reg = self.masker.predict_bisenet_regions(bs, &tgt_ffhq)?;
                        let smoothed_reg = self.masker.smooth_bisenet_regions(
                            &raw_reg,
                            if ctx.use_temporal { a.face.track_id } else { None },
                            eff_temporal,
                        );
                        ffhq_data.push(Some((tgt_ffhq, m_tgt_ffhq, smoothed_reg)));
                    }
                } else {
                    ffhq_data.resize(assignments.len(), None);
                }
                let t_bise_ms = t_bise0.elapsed().as_secs_f64() * 1000.0;

                // Step 2: Prepare source assets & 68-pt structure warp parameters
                let (swap_size, _, _, _) = self.swapper.infer_swap_spec(&swap_sess);
                let mut source_assets_vec = Vec::with_capacity(assignments.len());
                let mut aligned_arc_pairs = Vec::with_capacity(assignments.len());
                let mut embs = Vec::with_capacity(assignments.len());

                let mut src_prot = det_excl.clone();
                src_prot.insert(ModelRole::Parser);
                for a in &assignments {
                    let (aligned_t, affine_t) = align_face(
                        frame,
                        &a.face.kps5,
                        swap_size,
                        AlignTemplate::Arcface,
                        a.face.kps_scores,
                    );
                    aligned_arc_pairs.push((aligned_t, affine_t));
                    embs.push(a.embedding.clone());

                    let s_assets = if want_shape || want_hair {
                        self.ensure_source_ffhq_assets(
                            a.source_id.as_deref(),
                            a.source_face_index,
                            false,
                            want_hair,
                            want_shape || want_hair,
                            ctx.live_fast || ctx.use_temporal,
                            &src_prot,
                        )?
                    } else {
                        None
                    };
                    source_assets_vec.push(s_assets);
                }

                // Step 3: Batch swapper inference (extracting output + verified hyperswap mask) + composite
                let t_sw0 = Instant::now();
                let crops_only: Vec<ImageBgr> =
                    aligned_arc_pairs.iter().map(|(c, _)| c.clone()).collect();
                let swap_results =
                    self.swapper
                        .swap_aligned_crops_batch(&swap_sess, &crops_only, &embs)?;
                let t_sw_ms = t_sw0.elapsed().as_secs_f64() * 1000.0;

                let mut swap_params = ctx.params.clone();
                if is_full_swap && swap_params.mouth_preserve > 0.001 {
                    swap_params.mouth_preserve *=
                        1.0 - ctx.params.expression_mimic_strength.clamp(0.0, 1.0);
                }

                if use_restorer && !ctx.use_temporal && profile.vram_cap_mb < 4096 {
                    // Release idle recognizer and heavyweight still-photo landmarker (2dfan4)
                    // once landmarks are computed so GFPGAN stays within 4 GB VRAM budgets.
                    self.unload_roles(&[ModelRole::Recognizer, ModelRole::Landmarker]);
                }

                let mut rest_prot = det_excl.clone();
                rest_prot.insert(ModelRole::Parser);
                rest_prot.insert(ModelRole::Occlusion);
                let rest_sess = if use_restorer {
                    self.vram_manager.ensure_optional_role(
                        ModelRole::Restorer,
                        None,
                        Some(&rest_prot),
                    )
                } else {
                    None
                };

                let t_comp0 = Instant::now();
                let mut xseg_arcface_list: Vec<Option<MaskF32>> =
                    Vec::with_capacity(assignments.len());

                for idx in 0..assignments.len() {
                    let a = &assignments[idx];
                    let (ref swapped_crop, ref hs_mask) = swap_results[idx];
                    let (ref aligned_target, ref affine_m) = aligned_arc_pairs[idx];

                    let structure_pts = if want_shape {
                        if let (Some(tk68_frame), Some(s_ass)) =
                            (&target_kps68_map[idx], &source_assets_vec[idx])
                        {
                            if let Some(ref sk68_ffhq) = s_ass.kps68_ffhq {
                                let kps5_s_ffhq = s_ass.affine_512.transform_points(&s_ass.kps5_orig);
                                let mut k5s = [[0.0f32; 2]; 5];
                                k5s.copy_from_slice(&kps5_s_ffhq[..5]);
                                let (_, m_s2c) = align_face(
                                    &ImageBgr::zeros(1, 1),
                                    &k5s,
                                    swap_size,
                                    AlignTemplate::Arcface,
                                    None,
                                );
                                let tk_crop = affine_m.transform_points(tk68_frame);
                                let sk_crop = m_s2c.transform_points(sk68_ffhq);
                                Some((tk_crop, sk_crop))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let struct_args = structure_pts.as_ref().map(|(tk, sk)| {
                        (
                            tk.as_slice(),
                            sk.as_slice(),
                            ctx.params.face_structure_strength,
                        )
                    });

                    let bise_pair = ffhq_data[idx]
                        .as_ref()
                        .map(|(_, m_ffhq, reg)| (reg, m_ffhq));

                    let tid_opt = if ctx.use_temporal { a.face.track_id } else { None };
                    let restorer_ref = &mut self.restorer;
                    let r_str = ctx.params.restoration_strength;
                    let restorer_cb = rest_sess.as_ref().map(|rs| {
                        move |crop: &ImageBgr, skin: Option<&MaskF32>| -> Result<ImageBgr> {
                            let restored = restorer_ref.restore_crop(rs, crop, r_str, 0.5)?;
                            Ok(restorer_ref.stabilize_skin_temporal(
                                &restored,
                                skin,
                                tid_opt,
                                eff_temporal,
                            ))
                        }
                    });

                    let refresh_xseg = !ctx.live_fast || (self.frame_seq % 3 == 1);
                    let (_, xseg_arc) = self.swapper.composite_swapped_face(
                        frame,
                        swapped_crop,
                        hs_mask.as_ref(),
                        aligned_target,
                        affine_m,
                        &a.face,
                        &swap_params,
                        Some(&mut self.masker),
                        xseg_sess.as_deref(),
                        bise_pair,
                        None,
                        restorer_cb,
                        struct_args,
                        tid_opt,
                        eff_temporal,
                        ctx.live_fast,
                        refresh_xseg,
                    )?;
                    xseg_arcface_list.push(xseg_arc);
                    faces_swapped += 1;
                }

                let t_comp_ms = t_comp0.elapsed().as_secs_f64() * 1000.0;
                let t_hair0 = Instant::now();
                // Step 4: Unified continuous hairline & pose-aware TPS hair composite
                if want_hair {
                    for idx in 0..assignments.len() {
                        let Some(ref s_ass) = source_assets_vec[idx] else {
                            continue;
                        };
                        let Some(ref src_hair) = s_ass.hair_mask else {
                            continue;
                        };
                        if src_hair.data.iter().copied().fold(0.0f32, f32::max) <= 0.05 {
                            continue;
                        }
                        let Some((ref tgt_ffhq, ref m_tgt_ffhq, ref tgt_reg)) = ffhq_data[idx]
                        else {
                            continue;
                        };
                        let tgt_kps68_ffhq = target_kps68_map[idx]
                            .as_ref()
                            .map(|k| m_tgt_ffhq.transform_points(k));

                        let tgt_occ_512 = xseg_arcface_list[idx].as_ref().and_then(|xa| {
                            let (_, ref m_arc) = aligned_arc_pairs[idx];
                            project_xseg_to_ffhq_occlusion(
                                xa,
                                m_arc,
                                m_tgt_ffhq,
                                Some(&tgt_reg.swap_mask),
                                tgt_kps68_ffhq.as_deref(),
                            )
                        });

                        let tid_opt = if ctx.use_temporal {
                            assignments[idx].face.track_id
                        } else {
                            None
                        };

                        self.swapper.composite_hair_and_ears(
                            frame,
                            &s_ass.crop_512,
                            src_hair,
                            tgt_ffhq,
                            m_tgt_ffhq,
                            Some(&tgt_reg.cloth_hat_mask),
                            Some(&tgt_reg.cloth_only_mask),
                            Some(&tgt_reg.swap_mask),
                            Some(&tgt_reg.hair_ear_mask),
                            s_ass.head_mask.as_ref(),
                            s_ass.kps68_ffhq.as_deref(),
                            tgt_kps68_ffhq.as_deref(),
                            tgt_reg.skin_mask.as_ref(),
                            Some(&tgt_reg.raw_head_union_mask),
                            tgt_occ_512.as_ref(),
                            ctx.params.hair_blend_strength,
                            ctx.params.color_transfer_mode,
                            ctx.params.blend_mode,
                            tid_opt,
                            eff_temporal,
                            true,
                        );
                    }
                }
                let t_hair_ms = t_hair0.elapsed().as_secs_f64() * 1000.0;
                stages.landmarks_ms = t_lm_ms;
                stages.parse_ms = t_bise_ms;
                stages.swap_ms = t_sw_ms;
                stages.composite_ms = t_comp_ms;
                stages.hair_ms = t_hair_ms;
                if prof_stages {
                    eprintln!(
                        "  [stages] det={t_det_ms:.1}ms lm={t_lm_ms:.1}ms bise={t_bise_ms:.1}ms swap={t_sw_ms:.1}ms comp={t_comp_ms:.1}ms hair={t_hair_ms:.1}ms"
                    );
                }
            }
        }

        // Beauty postprocess + 3D .cube LUT grading
        let t_post0 = Instant::now();
        let need_68_beauty = ctx.params.beauty_thin_face > 0.001
            || ctx.params.beauty_big_eye > 0.001
            || ctx.params.beauty_whiten > 0.001
            || ctx.params.beauty_lip_tint > 0.001
            || ctx.params.beauty_blusher > 0.001;

        let beauty_faces: Vec<DetectedFace> = if !assignments.is_empty() {
            assignments.iter().map(|a| a.face.clone()).collect()
        } else {
            faces.clone()
        };
        let mut beauty_kps68: Vec<Vec<[f32; 2]>> = Vec::new();
        if need_68_beauty && !beauty_faces.is_empty() {
            let mut excl = HashSet::from([ModelRole::Detector, ModelRole::Swapper]);
            excl.insert(ModelRole::Restorer);
            let land_sess =
                self.ensure_landmarker_session(ctx.live_fast || ctx.use_temporal, &excl);
            for (idx, f) in beauty_faces.iter().enumerate() {
                if let Some(ref k68) = f.kps68 {
                    beauty_kps68.push(k68.clone());
                } else if !assignments.is_empty() && idx < target_kps68_map.len() {
                    if let Some(ref k68) = target_kps68_map[idx] {
                        beauty_kps68.push(k68.clone());
                        continue;
                    }
                    beauty_kps68.push(self.landmarker.predict_68(
                        land_sess.as_deref(),
                        frame,
                        f,
                        ctx.params.face_tracking_smoothing,
                        ctx.use_temporal,
                        Some(timestamp_s),
                    )?);
                } else {
                    beauty_kps68.push(self.landmarker.predict_68(
                        land_sess.as_deref(),
                        frame,
                        f,
                        ctx.params.face_tracking_smoothing,
                        ctx.use_temporal,
                        Some(timestamp_s),
                    )?);
                }
            }
        }

        let beauty_boxes: Vec<[f32; 4]> = beauty_faces.iter().map(|f| f.bbox).collect();
        let bp = BeautyParams {
            smooth: ctx.params.beauty_smooth,
            brighten: ctx.params.beauty_brighten,
            whiten: ctx.params.beauty_whiten,
            thin_face: ctx.params.beauty_thin_face,
            big_eye: ctx.params.beauty_big_eye,
            lip_tint: ctx.params.beauty_lip_tint,
            lip_color: ctx.params.beauty_lip_color.clone(),
            blusher: ctx.params.beauty_blusher,
            sharpness: ctx.params.beauty_sharpness,
        };
        apply_beauty_postprocess(frame, &bp, &beauty_boxes, &beauty_kps68);

        if ctx.params.lut_intensity > 0.001 {
            if let Some(lut_id) = resolve_effective_lut(ctx.params) {
                let lut_path = self.config.luts_dir.join(format!("{lut_id}.cube"));
                if lut_path.is_file() {
                    if let Ok(lut) = self.lut_cache.get(&lut_path) {
                        lut.apply_bgr_fast(frame, ctx.params.lut_intensity);
                    }
                }
            }
        }

        stages.post_ms = t_post0.elapsed().as_secs_f64() * 1000.0;
        let elapsed_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let vram_used_mb = get_vram_used_mb(0);

        Ok(FrameProcessStats {
            faces_detected: faces.len(),
            faces_swapped,
            elapsed_ms,
            vram_used_mb,
            scene_cut,
            stages,
        })
    }
}
