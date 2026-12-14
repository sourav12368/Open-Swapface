use std::path::PathBuf;
use thiserror::Error;

/// Unified error type for `swapface-core`.
#[derive(Debug, Error)]
pub enum SwapError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("ONNX Runtime error: {0}")]
    Ort(ort::Error),

    #[error("ONNX protobuf parse error: {0}")]
    OnnxProto(String),

    #[error("Configuration error: {0}")]
    Config(String),

    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Model verification failed: {0}")]
    ModelVerification(String),

    #[error("VRAM budget exceeded: {0}")]
    VramBudgetExceeded(String),

    #[error("Runtime DLL load error at {path:?}: {reason}")]
    RuntimeLoad { path: PathBuf, reason: String },

    #[error("Image processing error: {0}")]
    ImageProc(String),

    #[error("LUT parse/apply error: {0}")]
    Lut(String),

    #[error("Inference error: {0}")]
    Inference(String),

    #[error("Telemetry error: {0}")]
    Telemetry(String),

    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

impl<R> From<ort::Error<R>> for SwapError {
    fn from(err: ort::Error<R>) -> Self {
        Self::Ort(ort::Error::new(err.to_string()))
    }
}

pub type Result<T> = std::result::Result<T, SwapError>;
