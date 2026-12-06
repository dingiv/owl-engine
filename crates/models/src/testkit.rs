//! 测试套件(仅测试构建;`#[cfg(test)]`)。
//!
//! 就近测试的公共件:层文件内 `#[cfg(test)] mod tests` 直接
//! `use crate::testkit::*`。四组能力:
//!
//! - **声明收割**:`f32b` / `f32_of` / `harvest`(任一 face 求值 + dtoh);
//! - **HF 进程协议**:`st_write` / `st_read` / `hf_python` /
//!   `parity_enabled` / `skip_note`(python 与层同目录就近:`src/layers/<layer>.py`);
//! - **GPU 门控**:`gpu_enabled` / `gpu_client`(OWL_TEST_DEVICE 约定);
//! - **数值对拍**:`assert_close`(allclose 带坐标报错)。

use std::path::{Path, PathBuf};
use std::process::Command;

use crate::contract::DeviceClient;
use crate::TensorOps;

pub type Src = std::collections::HashMap<String, Vec<f32>>;

pub fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

pub fn tmp_path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "owl_testkit_{name}_{}.safetensors",
        std::process::id()
    ))
}

pub fn f32b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub fn f32_of(buf: &[u8]) -> Vec<f32> {
    buf.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// 声明求值 + dtoh 收割(测试/对拍公共路径)。
/// ⚠️ **重放语义**(interpreter-tap.md §一):每次调用独立 eval_ops 整链
/// 重算 —— 纯函数小对拍用;**带状态层(GDN conv/delta 写状态)禁用**
/// (每观测一次多执行一遍,观测污染被观测系统)。带状态观测走
/// `interpreters::eval_ops_tap` + [`crate::interpreters::StatsTap`] 单遍曲线。
/// 收割器的口径门(2026-10-17 立):**函数名 = 声明的断言**。
///
/// 历史教训(立案 §P/R,2026-10-16 烧掉一整轮):`harvest_f16` 被拿去收割
/// **BF16** 张量 ⇒ bf16 位型按 f16 读(同符号/同指数域,仅尾数截断)⇒ 得到
/// "随量级漂移的 ~2× 假幅度错"(cos≈0.85、比值 0.48~0.85、单块 16.6×),
/// 被误判成"尺度按错格式读"——一路追到 marlin 装载/声明链,全是伪影。
/// 终判(2026-10-17 探针):设备侧 fc 逐 tap **cos=1.0000 / |d|/|h|=1.000**、
/// norm 逐点相等;病在**收割口径与 host 参照**两处。
/// 故:声明的 dtype 与所选收割器不符一律**响亮拒**,不许静默按另一种解码。
fn assert_declared(t: &TensorOps, want: crate::contract::Dtype, fname: &str) {
    assert_eq!(
        t.dtype, want,
        "{fname}: 张量声明 {:?} ≠ {want:?} —— 收割器按名取 dtype,口径必须与声明一致\
         (选对应收割器;历史 §P 假幅度错即此坑)",
        t.dtype
    );
}

/// 声明求值 + dtoh 收割(测试/对拍公共路径)。
/// ⚠️ **重放语义**(interpreter-tap.md §一):每次调用独立 eval_ops 整链
/// 重算 —— 纯函数小对拍用;**带状态层(GDN conv/delta 写状态)禁用**
/// (每观测一次多执行一遍,观测污染被观测系统)。带状态观测走
/// `interpreters::eval_ops_tap` + [`crate::interpreters::StatsTap`] 单遍曲线。
pub async fn harvest<D: DeviceClient>(face: &mut D, t: &TensorOps) -> Vec<f32> {
    assert_declared(t, crate::contract::Dtype::F32, "harvest");
    let n: usize = t.shape().iter().product();
    let bytes = crate::interpreters::eval_ops(t.step(), face)
        .await
        .expect("eval");
    let mut buf = vec![0u8; n * 4];
    face.dtoh(&bytes, &mut buf).await.expect("dtoh");
    f32_of(&buf)
}

/// f16 声明收割(F5 整模切换;eval + dtoh 2B/elem + half→f32 解码)。
/// 重放语义同 [`harvest`](观测污染警示同样适用:带状态层禁用)。
pub async fn harvest_f16<D: DeviceClient>(face: &mut D, t: &TensorOps) -> Vec<f32> {
    assert_declared(t, crate::contract::Dtype::F16, "harvest_f16");
    let n: usize = t.shape().iter().product();
    let bytes = crate::interpreters::eval_ops(t.step(), face)
        .await
        .expect("eval");
    let mut buf = vec![0u8; n * 2];
    face.dtoh(&bytes, &mut buf).await.expect("dtoh");
    buf.chunks_exact(2)
        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

/// bf16 声明收割(E5-DF3 同日十四;DFlash2 草稿 BF16 面对拍)。
/// 重放语义同 [`harvest`]。
pub async fn harvest_bf16<D: DeviceClient>(face: &mut D, t: &TensorOps) -> Vec<f32> {
    assert_declared(t, crate::contract::Dtype::BF16, "harvest_bf16");
    let n: usize = t.shape().iter().product();
    let bytes = crate::interpreters::eval_ops(t.step(), face)
        .await
        .expect("eval");
    let mut buf = vec![0u8; n * 2];
    face.dtoh(&bytes, &mut buf).await.expect("dtoh");
    buf.chunks_exact(2)
        .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

/// f32 张量集 → safetensors 文件(HF baseline 交换)
pub fn st_write(path: &Path, tensors: &[(&str, &[f32], Vec<usize>)]) {
    use safetensors::tensor::TensorView;
    // 两段式:字节先驻留,再建借用视图(View 借数据,不能指向临时)
    let owned: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(name, v, shape)| {
            (
                name.to_string(),
                shape.clone(),
                v.iter().flat_map(|f| f.to_le_bytes()).collect(),
            )
        })
        .collect();
    let data: Vec<(String, TensorView)> = owned
        .iter()
        .map(|(name, shape, bytes)| {
            (
                name.clone(),
                TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)
                    .expect("TensorView 构造"),
            )
        })
        .collect();
    safetensors::serialize_to_file(data, None, path).expect("safetensors 写入");
}

/// safetensors 文件 → 具名 f32 张量
pub fn st_read(path: &Path, name: &str) -> Vec<f32> {
    let buf = owl_shared::file_loader::read(path).expect("safetensors 读入");
    let st = safetensors::SafeTensors::deserialize(&buf).expect("safetensors 解析");
    let t = st.tensor(name).expect("张量名");
    assert_eq!(t.dtype(), safetensors::Dtype::F32, "{name} 应为 F32");
    f32_of(t.data())
}

/// fork 层旁的 python 金标准脚本(`src/layers/<layer>.py`,与 .rs 就近;
/// uv 项目根 = crate 根);返回 stdout(manifest json)
pub fn hf_python(script: &str, args: &[&str]) -> String {
    let script_path = manifest_dir().join("src/layers").join(script);
    let out = Command::new("uv")
        .arg("run")
        .arg("python")
        .arg(script_path)
        .args(args)
        .current_dir(manifest_dir())
        .output()
        .expect("spawn uv(python env 未就绪?先在 crates/models 下 `uv sync`)");
    if !out.status.success() {
        panic!(
            "python 脚本失败({script}):\n--- stdout ---\n{}\n--- stderr ---\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// HF parity 门控(OWL_HF_PARITY=1;平时 cargo test 零 python 依赖)
pub fn parity_enabled() -> bool {
    owl_shared::env_reader::str("OWL_HF_PARITY")
        .map(|v| v == "1")
        .unwrap_or(false)
}

pub fn skip_note() {
    // 唯一出口 = testkit::report(skip 前缀单点;与 #[owl_test(hf_parity)] 同文案)
    owl_shared::testkit::report::skip(owl_shared::testkit::HF_PARITY_SKIP);
}

/// GPU 后端门控(`OWL_TEST_DEVICE` 已设且为 **BDF**;与 owl-cuda 同一约定)。
/// CUDA 序号形态在解析层被拒(`resolve_ordinal_by_bdf`)。
pub fn gpu_enabled() -> bool {
    owl_shared::device::test_device_bdf().is_some()
}

/// GPU face(owl-cuda actor;门控已过才调用)
pub async fn gpu_client() -> owl_cuda::GpuClient {
    // 发射账(`cuda.trace_ring`)在设备路径上**无 env 读取**(显式依赖律)⇒ 测试侧
    // 读一次 env 显式传入:`OWL_TRACE_RING=<N>` 开(进程内全局环,测试可直接
    // 用 `owl_cuda::trace::recent(...)` 读回 —— 含块 id 与设备地址)。
    let trace_ring = owl_shared::env_reader::parse_or("OWL_TRACE_RING", 0usize);
    // 逐核归因（`OWL_GPU_PROF=1`；测试侧显式传入，设备路径零 env 读取）。
    let gpu_prof = owl_shared::env_reader::flag("OWL_GPU_PROF");
    let diag = owl_cuda::DiagOpts {
        trace_ring,
        gpu_prof,
        ..Default::default()
    };
    owl_cuda::GpuClient::spawn_with(
        owl_cuda::DeviceSelector::Ordinal(owl_cuda::test_device_ordinal()),
        diag,
        false,
        owl_shared::log::LogSink::none(),
    )
    .expect("gpu server boot(OWL_TEST_DEVICE 指向空闲卡)")
}

/// allclose 对拍(带坐标报错)
pub fn assert_close(got: &[f32], want: &[f32], atol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: 长度不符");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= atol,
            "[{tag}][{i}] {g} vs {w}(atol {atol})"
        );
    }
}
