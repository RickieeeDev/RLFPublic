//! Binary save/load for `Mlp`.
//!
//! Layout (little endian): magic "RLFMLP01", u32 layer-dim count, u32 dims..., hidden act (u8 code,
//! f32 param), output act (u8 code, f32 param), u64 param count, f32 params..., u64 FNV-1a checksum
//! of all preceding bytes.

use crate::{Activation, Mlp};
use std::io::{Error, ErrorKind, Result};
use std::path::Path;

const MAGIC: &[u8; 8] = b"RLFMLP01";

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub fn to_bytes(mlp: &Mlp) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + mlp.num_params() * 4);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(mlp.dims().len() as u32).to_le_bytes());
    for &d in mlp.dims() {
        out.extend_from_slice(&(d as u32).to_le_bytes());
    }
    for act in [mlp.hidden_act, mlp.output_act] {
        let (code, param) = act.to_code();
        out.push(code);
        out.extend_from_slice(&param.to_le_bytes());
    }
    out.extend_from_slice(&(mlp.num_params() as u64).to_le_bytes());
    for &p in mlp.params() {
        out.extend_from_slice(&p.to_le_bytes());
    }
    let sum = fnv1a(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    out
}

fn bad(msg: &str) -> Error {
    Error::new(ErrorKind::InvalidData, msg.to_string())
}

pub fn from_bytes(bytes: &[u8]) -> Result<Mlp> {
    if bytes.len() < MAGIC.len() + 8 || &bytes[..8] != MAGIC {
        return Err(bad("not an RLF MLP file"));
    }
    let (body, sum) = bytes.split_at(bytes.len() - 8);
    if fnv1a(body) != u64::from_le_bytes(sum.try_into().unwrap()) {
        return Err(bad("checksum mismatch"));
    }
    let mut pos = 8;
    let mut take = |n: usize| -> Result<&[u8]> {
        let s = body.get(pos..pos + n).ok_or_else(|| bad("truncated"))?;
        pos += n;
        Ok(s)
    };
    let u32_at = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap());
    let n_dims = u32_at(take(4)?) as usize;
    if !(2..=64).contains(&n_dims) {
        return Err(bad("invalid layer count"));
    }
    let mut dims = Vec::with_capacity(n_dims);
    for _ in 0..n_dims {
        dims.push(u32_at(take(4)?) as usize);
    }
    let mut acts = [Activation::Identity; 2];
    for a in &mut acts {
        let code = take(1)?[0];
        let param = f32::from_le_bytes(take(4)?.try_into().unwrap());
        *a = Activation::from_code(code, param).ok_or_else(|| bad("unknown activation"))?;
    }
    if dims.contains(&0) {
        return Err(bad("zero-sized layer"));
    }
    let mut mlp = Mlp::new(&dims, acts[0], acts[1]);
    let n_params = u64::from_le_bytes(take(8)?.try_into().unwrap()) as usize;
    if n_params != mlp.num_params() {
        return Err(bad("parameter count does not match dims"));
    }
    let raw = take(n_params * 4)?;
    for (p, c) in mlp.params_mut().iter_mut().zip(raw.chunks_exact(4)) {
        *p = f32::from_le_bytes(c.try_into().unwrap());
    }
    Ok(mlp)
}

pub fn save(mlp: &Mlp, path: impl AsRef<Path>) -> Result<()> {
    // Write then rename, so a crash mid-save never leaves a half-written checkpoint
    let path = path.as_ref();
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, to_bytes(mlp))?;
    std::fs::rename(tmp, path)
}

pub fn load(path: impl AsRef<Path>) -> Result<Mlp> {
    from_bytes(&std::fs::read(path)?)
}
