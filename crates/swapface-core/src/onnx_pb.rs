use std::collections::HashSet;
use std::fs;
use std::path::Path;

use half::f16;
use ndarray::Array2;

use crate::error::{Result, SwapError};

/// ONNX TensorProto.DataType constants.
pub const ONNX_DTYPE_UNDEFINED: i32 = 0;
pub const ONNX_DTYPE_FLOAT: i32 = 1;
pub const ONNX_DTYPE_UINT8: i32 = 2;
pub const ONNX_DTYPE_INT8: i32 = 3;
pub const ONNX_DTYPE_UINT16: i32 = 4;
pub const ONNX_DTYPE_INT16: i32 = 5;
pub const ONNX_DTYPE_INT32: i32 = 6;
pub const ONNX_DTYPE_INT64: i32 = 7;
pub const ONNX_DTYPE_BOOL: i32 = 9;
pub const ONNX_DTYPE_FLOAT16: i32 = 10;
pub const ONNX_DTYPE_DOUBLE: i32 = 11;
pub const ONNX_DTYPE_BFLOAT16: i32 = 16;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OnnxDim {
    Value(i64),
    Param(String),
    Dynamic,
}

#[derive(Clone, Debug)]
pub struct OnnxValueInfo {
    pub name: String,
    pub elem_type: i32,
    pub dims: Vec<OnnxDim>,
}

impl OnnxValueInfo {
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn concrete_dims(&self) -> Vec<Option<i64>> {
        self.dims
            .iter()
            .map(|d| match d {
                OnnxDim::Value(v) => Some(*v),
                _ => None,
            })
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct OnnxInitializerMeta {
    pub name: String,
    pub data_type: i32,
    pub dims: Vec<i64>,
}

#[derive(Clone, Debug)]
pub struct OnnxModelSummary {
    pub ir_version: i64,
    pub graph_name: String,
    pub inputs: Vec<OnnxValueInfo>,
    pub outputs: Vec<OnnxValueInfo>,
    pub initializers: Vec<OnnxInitializerMeta>,
    pub fp16_initializer_count: usize,
    pub fp32_initializer_count: usize,
}

impl OnnxModelSummary {
    /// Detect model weight precision (`"fp16"`, `"mixed"`, or `"fp32"`).
    pub fn detect_precision(&self, default_prec: &str) -> String {
        let has_fp16_in = self
            .inputs
            .iter()
            .take(4)
            .any(|i| i.elem_type == ONNX_DTYPE_FLOAT16);
        if has_fp16_in && self.fp32_initializer_count == 0 {
            return "fp16".to_string();
        }
        let total = self.fp16_initializer_count + self.fp32_initializer_count;
        if total > 0 {
            let ratio = self.fp16_initializer_count as f64 / total as f64;
            if ratio >= 0.80 {
                return "fp16".to_string();
            }
            if self.fp16_initializer_count > 0 {
                return "mixed".to_string();
            }
        }
        match default_prec {
            "fp16" | "mixed" | "fp32" => default_prec.to_string(),
            _ => "fp32".to_string(),
        }
    }
}

struct ProtoReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ProtoReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.buf.len()
    }

    fn read_varint(&mut self) -> Result<u64> {
        let mut val: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..10 {
            if self.pos >= self.buf.len() {
                return Err(SwapError::OnnxProto("unexpected EOF in varint".into()));
            }
            let b = self.buf[self.pos];
            self.pos += 1;
            val |= ((b & 0x7f) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(val);
            }
            shift += 7;
        }
        Err(SwapError::OnnxProto("varint overflow".into()))
    }

    fn read_tag(&mut self) -> Result<Option<(u32, u8)>> {
        if self.is_eof() {
            return Ok(None);
        }
        let key = self.read_varint()?;
        let field_number = (key >> 3) as u32;
        let wire_type = (key & 0x07) as u8;
        if field_number == 0 {
            return Err(SwapError::OnnxProto("invalid protobuf field number 0".into()));
        }
        Ok(Some((field_number, wire_type)))
    }

    fn read_bytes(&mut self) -> Result<&'a [u8]> {
        let len = self.read_varint()? as usize;
        if self.pos.saturating_add(len) > self.buf.len() {
            return Err(SwapError::OnnxProto(
                "length-delimited field exceeds buffer".into(),
            ));
        }
        let slice = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(slice)
    }

    fn read_string(&mut self) -> Result<String> {
        let bytes = self.read_bytes()?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_fixed32(&mut self) -> Result<[u8; 4]> {
        if self.pos.saturating_add(4) > self.buf.len() {
            return Err(SwapError::OnnxProto("unexpected EOF in fixed32".into()));
        }
        let out = [
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ];
        self.pos += 4;
        Ok(out)
    }

    fn skip_field(&mut self, wire_type: u8) -> Result<()> {
        match wire_type {
            0 => {
                let _ = self.read_varint()?;
            }
            1 => {
                if self.pos.saturating_add(8) > self.buf.len() {
                    return Err(SwapError::OnnxProto("unexpected EOF in fixed64".into()));
                }
                self.pos += 8;
            }
            2 => {
                let len = self.read_varint()? as usize;
                if self.pos.saturating_add(len) > self.buf.len() {
                    return Err(SwapError::OnnxProto("unexpected EOF skipping bytes".into()));
                }
                self.pos += len;
            }
            5 => {
                if self.pos.saturating_add(4) > self.buf.len() {
                    return Err(SwapError::OnnxProto("unexpected EOF skipping fixed32".into()));
                }
                self.pos += 4;
            }
            3 | 4 => {
                return Err(SwapError::OnnxProto(
                    "deprecated group wire type unsupported".into(),
                ));
            }
            other => {
                return Err(SwapError::OnnxProto(format!(
                    "unknown protobuf wire type {other}"
                )));
            }
        }
        Ok(())
    }
}

fn parse_tensor_shape(buf: &[u8]) -> Result<Vec<OnnxDim>> {
    let mut r = ProtoReader::new(buf);
    let mut dims = Vec::new();
    while let Some((field, wt)) = r.read_tag()? {
        match (field, wt) {
            (1, 2) => {
                let dim_bytes = r.read_bytes()?;
                let mut dr = ProtoReader::new(dim_bytes);
                let mut dim = OnnxDim::Dynamic;
                while let Some((df, dwt)) = dr.read_tag()? {
                    match (df, dwt) {
                        (1, 0) => dim = OnnxDim::Value(dr.read_varint()? as i64),
                        (2, 2) => {
                            let s = dr.read_string()?;
                            if !s.is_empty() {
                                dim = OnnxDim::Param(s);
                            }
                        }
                        _ => dr.skip_field(dwt)?,
                    }
                }
                dims.push(dim);
            }
            _ => r.skip_field(wt)?,
        }
    }
    Ok(dims)
}

fn parse_type_proto(buf: &[u8]) -> Result<(i32, Vec<OnnxDim>)> {
    let mut r = ProtoReader::new(buf);
    let mut elem_type = ONNX_DTYPE_UNDEFINED;
    let mut dims = Vec::new();
    while let Some((field, wt)) = r.read_tag()? {
        match (field, wt) {
            (1, 2) => {
                let tensor_type_bytes = r.read_bytes()?;
                let mut tr = ProtoReader::new(tensor_type_bytes);
                while let Some((tf, twt)) = tr.read_tag()? {
                    match (tf, twt) {
                        (1, 0) => elem_type = tr.read_varint()? as i32,
                        (2, 2) => dims = parse_tensor_shape(tr.read_bytes()?)?,
                        _ => tr.skip_field(twt)?,
                    }
                }
            }
            _ => r.skip_field(wt)?,
        }
    }
    Ok((elem_type, dims))
}

fn parse_value_info(buf: &[u8]) -> Result<OnnxValueInfo> {
    let mut r = ProtoReader::new(buf);
    let mut name = String::new();
    let mut elem_type = ONNX_DTYPE_UNDEFINED;
    let mut dims = Vec::new();
    while let Some((field, wt)) = r.read_tag()? {
        match (field, wt) {
            (1, 2) => name = r.read_string()?,
            (2, 2) => {
                let (et, d) = parse_type_proto(r.read_bytes()?)?;
                elem_type = et;
                dims = d;
            }
            _ => r.skip_field(wt)?,
        }
    }
    Ok(OnnxValueInfo {
        name,
        elem_type,
        dims,
    })
}

fn parse_node_inputs(buf: &[u8], used_inputs: &mut HashSet<String>) -> Result<()> {
    let mut r = ProtoReader::new(buf);
    while let Some((field, wt)) = r.read_tag()? {
        match (field, wt) {
            (1, 2) => {
                let inp = r.read_string()?;
                if !inp.is_empty() {
                    used_inputs.insert(inp);
                }
            }
            _ => r.skip_field(wt)?,
        }
    }
    Ok(())
}

#[derive(Default)]
struct RawTensorProto<'a> {
    name: String,
    data_type: i32,
    dims: Vec<i64>,
    raw_data: Option<&'a [u8]>,
    float_data: Vec<f32>,
    int32_data: Vec<i32>,
}

fn parse_tensor_proto<'a>(buf: &'a [u8], decode_payload: bool) -> Result<RawTensorProto<'a>> {
    let mut r = ProtoReader::new(buf);
    let mut t = RawTensorProto::default();
    while let Some((field, wt)) = r.read_tag()? {
        match (field, wt) {
            (1, 0) => t.dims.push(r.read_varint()? as i64),
            (1, 2) => {
                let packed = r.read_bytes()?;
                let mut pr = ProtoReader::new(packed);
                while !pr.is_eof() {
                    t.dims.push(pr.read_varint()? as i64);
                }
            }
            (2, 0) => t.data_type = r.read_varint()? as i32,
            (8, 2) => t.name = r.read_string()?,
            (4, 5) if decode_payload => {
                let b = r.read_fixed32()?;
                t.float_data.push(f32::from_le_bytes(b));
            }
            (4, 2) if decode_payload => {
                let packed = r.read_bytes()?;
                if packed.len() % 4 != 0 {
                    return Err(SwapError::OnnxProto("packed float_data not multiple of 4".into()));
                }
                t.float_data.reserve(packed.len() / 4);
                for chunk in packed.chunks_exact(4) {
                    t.float_data
                        .push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            (5, 0) if decode_payload => {
                t.int32_data.push(r.read_varint()? as i32);
            }
            (5, 2) if decode_payload => {
                let packed = r.read_bytes()?;
                let mut pr = ProtoReader::new(packed);
                while !pr.is_eof() {
                    t.int32_data.push(pr.read_varint()? as i32);
                }
            }
            (9, 2) if decode_payload => {
                t.raw_data = Some(r.read_bytes()?);
            }
            _ => r.skip_field(wt)?,
        }
    }
    Ok(t)
}

fn decode_tensor_f32(t: &RawTensorProto<'_>) -> Result<Vec<f32>> {
    let expected_len: usize = t
        .dims
        .iter()
        .try_fold(1usize, |acc, &d| {
            if d < 0 {
                None
            } else {
                acc.checked_mul(d as usize)
            }
        })
        .ok_or_else(|| SwapError::OnnxProto("invalid negative or overflowing tensor dims".into()))?;

    match t.data_type {
        ONNX_DTYPE_FLOAT => {
            if let Some(raw) = t.raw_data {
                if raw.len() != expected_len * 4 {
                    return Err(SwapError::OnnxProto(format!(
                        "FLOAT raw_data length {} != expected {}",
                        raw.len(),
                        expected_len * 4
                    )));
                }
                let mut out = Vec::with_capacity(expected_len);
                for chunk in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(out)
            } else if !t.float_data.is_empty() {
                if t.float_data.len() != expected_len {
                    return Err(SwapError::OnnxProto(format!(
                        "FLOAT float_data length {} != expected {}",
                        t.float_data.len(),
                        expected_len
                    )));
                }
                Ok(t.float_data.clone())
            } else {
                Err(SwapError::OnnxProto(format!(
                    "FLOAT tensor '{}' has neither raw_data nor float_data",
                    t.name
                )))
            }
        }
        ONNX_DTYPE_FLOAT16 => {
            if let Some(raw) = t.raw_data {
                if raw.len() != expected_len * 2 {
                    return Err(SwapError::OnnxProto(format!(
                        "FLOAT16 raw_data length {} != expected {}",
                        raw.len(),
                        expected_len * 2
                    )));
                }
                let mut out = Vec::with_capacity(expected_len);
                for chunk in raw.chunks_exact(2) {
                    out.push(f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
                }
                Ok(out)
            } else if !t.float_data.is_empty() {
                if t.float_data.len() != expected_len {
                    return Err(SwapError::OnnxProto(format!(
                        "FLOAT16 float_data length {} != expected {}",
                        t.float_data.len(),
                        expected_len
                    )));
                }
                Ok(t.float_data.clone())
            } else if !t.int32_data.is_empty() {
                if t.int32_data.len() != expected_len {
                    return Err(SwapError::OnnxProto(format!(
                        "FLOAT16 int32_data length {} != expected {}",
                        t.int32_data.len(),
                        expected_len
                    )));
                }
                Ok(t.int32_data
                    .iter()
                    .map(|&v| f16::from_bits((v as u32 & 0xffff) as u16).to_f32())
                    .collect())
            } else {
                Err(SwapError::OnnxProto(format!(
                    "FLOAT16 tensor '{}' has no raw_data, float_data, or int32_data",
                    t.name
                )))
            }
        }
        other => Err(SwapError::OnnxProto(format!(
            "unsupported tensor data_type {other} for f32 decode (expected FLOAT=1 or FLOAT16=10)"
        ))),
    }
}

/// Inspect an ONNX model's protobuf bytes and return inputs, outputs, and initializer metadata.
/// Inputs that also appear as initializers are filtered out (matching standard ONNX / Python behavior).
pub fn inspect_onnx_bytes(bytes: &[u8]) -> Result<OnnxModelSummary> {
    let mut r = ProtoReader::new(bytes);
    let mut ir_version = 0i64;
    let mut graph_bytes: Option<&[u8]> = None;

    while let Some((field, wt)) = r.read_tag()? {
        match (field, wt) {
            (1, 0) => ir_version = r.read_varint()? as i64,
            (7, 2) => graph_bytes = Some(r.read_bytes()?),
            _ => r.skip_field(wt)?,
        }
    }

    let graph_slice =
        graph_bytes.ok_or_else(|| SwapError::OnnxProto("ModelProto missing GraphProto".into()))?;
    let mut gr = ProtoReader::new(graph_slice);
    let mut graph_name = String::new();
    let mut raw_inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut initializers = Vec::new();
    let mut init_names = HashSet::new();
    let mut fp16_initializer_count = 0usize;
    let mut fp32_initializer_count = 0usize;

    while let Some((field, wt)) = gr.read_tag()? {
        match (field, wt) {
            (2, 2) => graph_name = gr.read_string()?,
            (5, 2) => {
                let t = parse_tensor_proto(gr.read_bytes()?, false)?;
                if t.data_type == ONNX_DTYPE_FLOAT16 {
                    fp16_initializer_count += 1;
                } else if t.data_type == ONNX_DTYPE_FLOAT {
                    fp32_initializer_count += 1;
                }
                init_names.insert(t.name.clone());
                initializers.push(OnnxInitializerMeta {
                    name: t.name,
                    data_type: t.data_type,
                    dims: t.dims,
                });
            }
            (11, 2) => raw_inputs.push(parse_value_info(gr.read_bytes()?)?),
            (12, 2) => outputs.push(parse_value_info(gr.read_bytes()?)?),
            _ => gr.skip_field(wt)?,
        }
    }

    let inputs = raw_inputs
        .into_iter()
        .filter(|inp| !init_names.contains(&inp.name))
        .collect();

    Ok(OnnxModelSummary {
        ir_version,
        graph_name,
        inputs,
        outputs,
        initializers,
        fp16_initializer_count,
        fp32_initializer_count,
    })
}

/// Inspect an ONNX model file on disk without `protoc`.
pub fn inspect_onnx_file(path: &Path) -> Result<OnnxModelSummary> {
    let bytes = fs::read(path)?;
    inspect_onnx_bytes(&bytes)
}

/// Extract a named or standalone `(512, 512)` `emap` float32 matrix from ONNX initializers
/// (e.g. `inswapper_128_fp16.onnx`). Supports both `raw_data` and `float_data` for FLOAT & FLOAT16.
pub fn extract_emap_from_bytes(bytes: &[u8]) -> Result<Option<Array2<f32>>> {
    let mut r = ProtoReader::new(bytes);
    let mut graph_bytes: Option<&[u8]> = None;

    while let Some((field, wt)) = r.read_tag()? {
        match (field, wt) {
            (7, 2) => graph_bytes = Some(r.read_bytes()?),
            _ => r.skip_field(wt)?,
        }
    }

    let graph_slice =
        graph_bytes.ok_or_else(|| SwapError::OnnxProto("ModelProto missing GraphProto".into()))?;
    let mut gr = ProtoReader::new(graph_slice);
    let mut used_inputs = HashSet::new();
    let mut candidate_slices: Vec<&[u8]> = Vec::new();

    while let Some((field, wt)) = gr.read_tag()? {
        match (field, wt) {
            (1, 2) => parse_node_inputs(gr.read_bytes()?, &mut used_inputs)?,
            (5, 2) => {
                let slice = gr.read_bytes()?;
                // Quick metadata-only parse to avoid decoding unrelated tensors.
                let meta = parse_tensor_proto(slice, false)?;
                if meta.dims.as_slice() == [512, 512] {
                    candidate_slices.push(slice);
                }
            }
            _ => gr.skip_field(wt)?,
        }
    }

    for slice in candidate_slices.into_iter().rev() {
        let full = parse_tensor_proto(slice, true)?;
        if full.name == "emap" || !used_inputs.contains(&full.name) {
            let data = decode_tensor_f32(&full)?;
            let arr = Array2::from_shape_vec((512, 512), data)
                .map_err(|e| SwapError::OnnxProto(format!("emap shape error: {e}")))?;
            return Ok(Some(arr));
        }
    }

    Ok(None)
}

/// Extract `(512, 512)` `emap` matrix from an ONNX file on disk.
pub fn extract_emap_from_file(path: &Path) -> Result<Option<Array2<f32>>> {
    let bytes = fs::read(path)?;
    extract_emap_from_bytes(&bytes)
}

/// Decode a specific named initializer tensor as `(dims, Vec<f32>)` from ONNX bytes (useful for unit tests).
pub fn extract_initializer_f32(bytes: &[u8], target_name: &str) -> Result<Option<(Vec<i64>, Vec<f32>)>> {
    let mut r = ProtoReader::new(bytes);
    let mut graph_bytes: Option<&[u8]> = None;
    while let Some((field, wt)) = r.read_tag()? {
        match (field, wt) {
            (7, 2) => graph_bytes = Some(r.read_bytes()?),
            _ => r.skip_field(wt)?,
        }
    }
    let graph_slice =
        graph_bytes.ok_or_else(|| SwapError::OnnxProto("ModelProto missing GraphProto".into()))?;
    let mut gr = ProtoReader::new(graph_slice);
    while let Some((field, wt)) = gr.read_tag()? {
        match (field, wt) {
            (5, 2) => {
                let slice = gr.read_bytes()?;
                let meta = parse_tensor_proto(slice, false)?;
                if meta.name == target_name {
                    let full = parse_tensor_proto(slice, true)?;
                    let data = decode_tensor_f32(&full)?;
                    return Ok(Some((full.dims, data)));
                }
            }
            _ => gr.skip_field(wt)?,
        }
    }
    Ok(None)
}
