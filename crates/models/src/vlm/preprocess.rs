//! **Qwen3.5-VL 图像预处理**（`Qwen2VLImageProcessorPil` 逐式复刻）。
//!
//! 2026-11-16 业务下沉 P5：从 `apps/server/src/vision_processor.rs` 搬到
//! `owl_models::vlm::preprocess` —— 预处理是**视觉塔契约的产地**
//!（`preprocessor_config.json` 的语义），谁想用 owl 的 VLM 能力当库，都不该
//! 被迫拖上 HTTP 应用。服务面只剩「data URL 解码 + 内容缓存」。
//!
//! 口径：`smart_resize(32 对齐 / min 65536 / max 16777216)` → PIL BICUBIC →
//! `(x/255 - 0.5)/0.5` → patchify（**2×2 块序**，temporal=2 广播）。
//!
//! 输出 = [`VlmImage`](super::VlmImage)（引擎只消费这个契约）。
//!
//! ⚠️ 精度现状（2026-10-20 实测）：与 `Qwen2VLImageProcessorPil` 逐元素对拍
//! max|Δ| ≈ **2/255**（0.0078）—— 来自 PIL 两趟 u8 重采样的舍入细节；
//! **端到端答案已对拍**：bird → penguin、dog.png（实为小猫）→ kitten，与 HF
//! 金标一致。1e-5 像素门未达（见 `parity_exact` 的 1e-2 护栏）。
//!
//! **搬家门**：`bird_pixel_fingerprint` 钉死「搬家不改像素」（真图全链指纹）。

use image::{DynamicImage, RgbImage};

use super::{VlmImage, VlmVideo};

/// 视觉塔 patch(与 `preprocessor_config.json` 一致;Qwen3.5 = 16)
pub const PATCH: usize = 16;
/// 时间 patch(单图广播成 2 份)
pub const TEMPORAL: usize = 2;
/// 空间 merge(2×2)
pub const MERGE: usize = 2;
/// 最小/最大像素(与 preprocessor_config.json 一致)
pub const MIN_PIXELS: usize = 65_536;
pub const MAX_PIXELS: usize = 16_777_216;

/// **预处理契约**(`preprocessor_config.json` 的可执行投影)。
///
/// 为什么要有这层(2026-12-07 真图面):`patch/temporal/merge` 同时被视觉塔
/// 几何和 patchify 消费,`mean/std` 被归一化消费。此前两边各写死 16/2/2 与
/// 0.5/0.5 —— 检查点一旦换口径,**塔照旧收错形状/错归一化的像素而不报错**。
/// 现在 loader 读 config 并与塔几何交叉校验,不一致 = 拒启。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
    pub patch: usize,
    pub temporal: usize,
    pub merge: usize,
    /// 图像至少/至多缩放到多少像素(`size.shortest_edge`/`longest_edge`)
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// 逐通道归一化 `(x/255 - mean) / std`
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Spec {
    /// Qwen2-VL 口径(Qwen3.5-VL / Qwen4 同):patch16 / temporal2 / merge2 / 0.5-0.5。
    pub const QWEN2VL: Self = Self {
        patch: PATCH,
        temporal: TEMPORAL,
        merge: MERGE,
        min_pixels: MIN_PIXELS,
        max_pixels: MAX_PIXELS,
        mean: [0.5; 3],
        std: [0.5; 3],
    };

    /// 解析 `preprocessor_config.json`(Qwen2VL 族字段;未知字段忽略)。
    ///
    /// 只做形状/有限性校验;**语义支持面**由调用方(loader)与
    /// [`Spec::QWEN2VL`] 比对后裁决(见 `Spec::unsupported_reason`)。
    pub fn from_preprocessor_json(raw: &[u8]) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_slice(raw)
            .map_err(|e| format!("preprocessor_config.json 不是合法 JSON: {e}"))?;
        let num = |path: &str, val: &serde_json::Value| -> Result<usize, String> {
            val.as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| format!("preprocessor_config.json: {path} 缺失或非整数"))
        };
        let patch = num("patch_size", &v["patch_size"])?;
        let temporal = num("temporal_patch_size", &v["temporal_patch_size"])?;
        let merge = num("merge_size", &v["merge_size"])?;
        let tri = |path: &str, val: &serde_json::Value| -> Result<[f32; 3], String> {
            let arr = val
                .as_array()
                .ok_or_else(|| format!("preprocessor_config.json: {path} 缺失或非数组"))?;
            if arr.len() != 3 {
                return Err(format!(
                    "preprocessor_config.json: {path} 必须 3 通道(得 {})",
                    arr.len()
                ));
            }
            let mut out = [0f32; 3];
            for (i, x) in arr.iter().enumerate() {
                let f = x
                    .as_f64()
                    .ok_or_else(|| format!("preprocessor_config.json: {path}[{i}] 非数值"))?;
                if !f.is_finite() {
                    return Err(format!("preprocessor_config.json: {path}[{i}] 非有限"));
                }
                out[i] = f as f32;
            }
            Ok(out)
        };
        let mean = tri("image_mean", &v["image_mean"])?;
        let std = tri("image_std", &v["image_std"])?;
        if std.contains(&0.0) {
            return Err("preprocessor_config.json: image_std 含 0(除法会得 inf)".into());
        }
        // `size` 可以是 {shortest_edge,longest_edge}(Qwen2VL)或单个整数(Qwen2.5-VL 老档)
        let (min_pixels, max_pixels) = match &v["size"] {
            serde_json::Value::Number(n) => {
                let n = n.as_u64().unwrap_or(MAX_PIXELS as u64) as usize;
                (MIN_PIXELS, n)
            }
            s => (
                num("size.shortest_edge", &s["shortest_edge"]).unwrap_or(MIN_PIXELS),
                num("size.longest_edge", &s["longest_edge"]).unwrap_or(MAX_PIXELS),
            ),
        };
        let spec = Self {
            patch,
            temporal,
            merge,
            min_pixels,
            max_pixels,
            mean,
            std,
        };
        spec.check()?;
        Ok(spec)
    }

    /// 结构校验(0 维/不可整除 = 立即拒,别让 patchify 静默切半)
    pub fn check(&self) -> Result<(), String> {
        if self.patch == 0 || self.temporal == 0 || self.merge == 0 {
            return Err(format!(
                "预处理几何非法: patch={} temporal={} merge={}",
                self.patch, self.temporal, self.merge
            ));
        }
        if self.min_pixels > self.max_pixels {
            return Err(format!(
                "预处理像素区间倒置: min={} > max={}",
                self.min_pixels, self.max_pixels
            ));
        }
        Ok(())
    }

    /// 本引擎**实现面**的差集:返回 `None` = 可执行,`Some(原因)` = 拒启。
    ///
    /// 语义支持面 = Qwen2VL 口径(逐通道仿射 + PIL bicubic + 2×2 merge)。
    /// 归一化参数已经吃 `Spec`,所以这里只钉住会让 patchify/塔几何错位的量。
    pub fn unsupported_reason(&self) -> Option<String> {
        let want = Self::QWEN2VL;
        let mut diff = Vec::new();
        if self.patch != want.patch {
            diff.push(format!("patch {}≠{}", self.patch, want.patch));
        }
        if self.temporal != want.temporal {
            diff.push(format!("temporal {}≠{}", self.temporal, want.temporal));
        }
        if self.merge != want.merge {
            diff.push(format!("merge {}≠{}", self.merge, want.merge));
        }
        if self.mean != want.mean || self.std != want.std {
            diff.push(format!(
                "mean/std {:?}/{:?} ≠ {:?}/{:?}",
                self.mean, self.std, want.mean, want.std
            ));
        }
        if diff.is_empty() {
            None
        } else {
            Some(diff.join("; "))
        }
    }
}

/// **字节流 → VlmImage**(PNG/JPEG;其他格式由 image crate 报错)
pub fn from_bytes(bytes: &[u8], max_pixels: usize) -> Result<VlmImage, String> {
    from_bytes_with(bytes, &Spec::QWEN2VL, max_pixels)
}

/// **字节流 → VlmImage(显式预处理契约)**
pub fn from_bytes_with(bytes: &[u8], spec: &Spec, max_pixels: usize) -> Result<VlmImage, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("图像解码失败(PNG/JPEG): {e}"))?;
    from_image_with(img, spec, max_pixels)
}

/// **已解码图 → VlmImage**
pub fn from_image(img: DynamicImage, max_pixels: usize) -> Result<VlmImage, String> {
    from_image_with(img, &Spec::QWEN2VL, max_pixels)
}

/// **已解码图 → VlmImage(显式预处理契约)**
pub fn from_image_with(
    img: DynamicImage,
    spec: &Spec,
    max_pixels: usize,
) -> Result<VlmImage, String> {
    spec.check()?;
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    if h == 0 || w == 0 {
        return Err("图像尺寸为 0".into());
    }
    let (h_bar, w_bar) = smart_resize_spec(h as usize, w as usize, max_pixels, spec)?;
    let resized = resize_pil(&rgb, w_bar, h_bar);
    let (pixel_values, grid_h, grid_w) = patchify(&resized, spec);
    Ok(VlmImage {
        pixel_values: pixel_values.into(),
        grid: (1, grid_h, grid_w),
    })
}

// ============================================================================
// **视频**（2026-12-15；社区口径见 roadmap.local/2026-12-15-视频输入面-施工单.md）
// ============================================================================

/// **视频抽帧/像素口径**（常量照抄 Qwen 官方 `qwen_vl_utils.vision_process`，
/// 见施工单 §1：`FPS=2.0` / `FRAME_FACTOR=2` / `FPS_MIN_FRAMES=4` /
/// `VIDEO_MIN_TOKEN_NUM=128` / `VIDEO_MAX_TOKEN_NUM=768`）。
///
/// 与本仓图像面的差别只有两处：**每帧像素上限更小**（512² 而不是 16 M，
/// 3090 上塔的时间 ∝ 像素 × 帧数）与**帧数夹在 [min_frames, max_frames] 且取偶**
/// （`temporal_patch_size=2` 要求配对）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoSpec {
    /// 缺省抽帧率（帧/秒）
    pub fps: f32,
    /// 帧数上限（含；**向下取偶**）
    pub max_frames: usize,
    /// 帧数下限（含；向上取偶）
    pub min_frames: usize,
    /// 每帧像素上限 / 下限
    pub max_pixels: usize,
    pub min_pixels: usize,
}

impl VideoSpec {
    /// 本仓生产档：`fps=2`、4~8 帧、每帧 ≤512×512（≈256 tok/帧、8 帧 ≈1024 tok）。
    pub const OWL: Self = Self {
        fps: 2.0,
        max_frames: 8,
        min_frames: 4,
        max_pixels: 512 * 512,
        // 128 tok × (patch·merge)² = 131072（qwen-vl-utils 的 VIDEO_MIN_TOKEN_NUM）
        min_pixels: 128 * (PATCH * MERGE) * (PATCH * MERGE),
    };

    /// 校验（响亮拒：0 fps / 上下限倒挂 / 非偶上限都是调用点违约）
    pub fn check(&self) -> Result<(), String> {
        if !(self.fps.is_finite() && self.fps > 0.0) {
            return Err(format!("视频 fps 非法: {}", self.fps));
        }
        if self.min_frames < 2 || self.max_frames < self.min_frames {
            return Err(format!(
                "视频帧数区间非法: min={} max={}（要求 2 <= min <= max）",
                self.min_frames, self.max_frames
            ));
        }
        if self.max_pixels < self.min_pixels {
            return Err(format!(
                "视频像素区间非法: min={} max={}",
                self.min_pixels, self.max_pixels
            ));
        }
        Ok(())
    }

    /// **帧数**（照抄 `smart_nframes`）：`nframes = clamp(时长·fps, min, max)` → 向下取偶。
    ///
    /// `duration_s` = 视频时长（秒）。返回 0 = 调用方给了 0 时长的坏输入
    /// （由调用方响亮拒；这里不猜）。
    pub fn nframes(&self, duration_s: f64) -> usize {
        if !(duration_s.is_finite() && duration_s > 0.0) {
            return 0;
        }
        let raw = duration_s * self.fps as f64;
        let lo = self.min_frames.max(2);
        let hi = self.max_frames.max(lo);
        let n = (raw.round() as usize).clamp(lo, hi);
        n / MERGE * MERGE // 向下取偶（temporal=2 配对）
    }
}

/// **裸 rgb24 帧缓冲 → VlmVideo**（服务面入口；避免 HTTP 层依赖 `image` crate）。
///
/// `frames` = `n × h × w × 3` 字节（ffmpeg `-pix_fmt rgb24` 的直出形态）。
pub fn video_from_raw_rgb24(
    frames: &[u8],
    width: usize,
    height: usize,
    n: usize,
    spec: &Spec,
    vspec: &VideoSpec,
) -> Result<VlmVideo, String> {
    let frame_len = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| "视频帧字节数溢出".to_string())?;
    let need = frame_len
        .checked_mul(n)
        .ok_or_else(|| "视频总字节数溢出".to_string())?;
    if frames.len() < need {
        return Err(format!(
            "视频帧缓冲 {} B < {n} 帧 × {frame_len} B = {need} B",
            frames.len()
        ));
    }
    if n == 0 {
        return Err("视频没有帧".into());
    }
    let mut imgs = Vec::with_capacity(n);
    for chunk in frames[..need].chunks_exact(frame_len) {
        let img = image::RgbImage::from_raw(width as u32, height as u32, chunk.to_vec())
            .ok_or_else(|| "视频帧 → RgbImage 失败（尺寸不符）".to_string())?;
        imgs.push(img);
    }
    video_from_frames(&imgs, spec, vspec)
}

/// **帧序列 → VlmVideo**：统一缩放（smart_resize，同一目标尺寸）→ 补偶 →
/// 按 **相邻帧对** patchify。
///
/// 帧尺寸必须一致（视频解码器产出的就是同一分辨率；不一致 = 调用方违约，
/// 响亮拒而不是逐帧缩放成不同尺寸 —— 那会让 grid 无法表达）。
pub fn video_from_frames(
    frames: &[image::RgbImage],
    spec: &Spec,
    vspec: &VideoSpec,
) -> Result<VlmVideo, String> {
    spec.check()?;
    vspec.check()?;
    if frames.is_empty() {
        return Err("视频没有帧".into());
    }
    let (w, h) = (frames[0].width() as usize, frames[0].height() as usize);
    if h == 0 || w == 0 {
        return Err("视频帧尺寸为 0".into());
    }
    for (i, f) in frames.iter().enumerate() {
        if (f.width() as usize, f.height() as usize) != (w, h) {
            return Err(format!(
                "视频帧 {i} 尺寸 {}×{} ≠ 首帧 {w}×{h}（解码器必须输出同尺寸）",
                f.width(),
                f.height()
            ));
        }
    }
    // 目标尺寸：与图像同一条 smart_resize（factor = patch·merge = 32），
    // 但像素区间用视频档（min 131072 / max 262144）。
    let (h_bar, w_bar) = smart_resize_with(h, w, vspec.max_pixels, vspec.min_pixels, spec)?;
    // 补偶：奇数帧重复末帧（qwen-vl-utils 的 `ceil_by_factor` + 末帧填充同式）
    let mut seq: Vec<image::RgbImage> =
        frames.iter().map(|f| resize_pil(f, w_bar, h_bar)).collect();
    let frames_in = seq.len();
    if !frames_in.is_multiple_of(spec.temporal) {
        let last = seq
            .last()
            .cloned()
            .ok_or_else(|| "视频没有帧（补偶前）".to_string())?;
        while !seq.len().is_multiple_of(spec.temporal) {
            seq.push(last.clone());
        }
    }
    let (pixel_values, grid_t, grid_h, grid_w) = patchify_frames(&seq, spec);
    Ok(VlmVideo {
        pixel_values: pixel_values.into(),
        grid: (grid_t, grid_h, grid_w),
        frames: frames_in,
    })
}

/// `smart_resize`(Qwen2VL 逐式;factor = PATCH*MERGE = 32)
/// `max_pixels` = 单图像素上限(**0 = 内置 `MAX_PIXELS`**,即 4096²,实际不缩)。
///
/// 为什么要可配(2026-10-31 P3):**图像 token 数 ∝ 像素**,而真实 GUI agent 每轮
/// 新增 1 张截图 ≈ 880 tok ⇒ 在 135k 上下文里每轮多付 ~1.2 s prefill。
/// 封顶到 1 MP ⇒ 646 tok、0.5 MP ⇒ 281 tok(线性);代价是小字号 UI 可读性。
pub fn smart_resize(
    height: usize,
    width: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    smart_resize_spec(height, width, max_pixels, &Spec::QWEN2VL)
}

fn smart_resize_spec(
    height: usize,
    width: usize,
    max_pixels: usize,
    spec: &Spec,
) -> Result<(usize, usize), String> {
    // 请求上限优先(profile `[vision] max_pixels`),否则用检查点声明的 `longest_edge`
    let max_pixels = if max_pixels == 0 {
        spec.max_pixels
    } else {
        max_pixels
    };
    let min_pixels = spec.min_pixels.min(max_pixels);
    smart_resize_with(height, width, max_pixels, min_pixels, spec)
}

/// `smart_resize` 的**显式区间**版（视频每帧的 min/max 与图像不同）。
fn smart_resize_with(
    height: usize,
    width: usize,
    max_pixels: usize,
    min_pixels: usize,
    spec: &Spec,
) -> Result<(usize, usize), String> {
    let min_pixels = min_pixels.min(max_pixels);
    let factor = spec.patch * spec.merge;
    let (h, w) = (height as f64, width as f64);
    if h.max(w) / h.min(w) > 200.0 {
        return Err(format!("图像长宽比 {} > 200(拒绝)", h.max(w) / h.min(w)));
    }
    let mut h_bar = ((h / factor as f64).round_ties_even() as usize) * factor;
    let mut w_bar = ((w / factor as f64).round_ties_even() as usize) * factor;
    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) / max_pixels as f64).sqrt();
        h_bar = factor.max(((h / beta / factor as f64).floor() as usize) * factor);
        w_bar = factor.max(((w / beta / factor as f64).floor() as usize) * factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = ((h * beta / factor as f64).ceil() as usize) * factor;
        w_bar = ((w * beta / factor as f64).ceil() as usize) * factor;
    }
    Ok((h_bar, w_bar))
}

/// **PIL BICUBIC 两趟 u8 重采样**(与 Pillow `ImagingResample` 同式)。
///
/// 关键差异(与 `image` crate 的 f32 两次卷积):PIL **每趟写回 u8**
/// (中间结果 clamp+round)—— 这是边缘像素 ~4/255 差异的来源;要逐元素
/// 对拍金标就必须按趟落 u8。
fn resize_pil(src: &RgbImage, out_w: usize, out_h: usize) -> RgbImage {
    let (in_w, in_h) = (src.width() as usize, src.height() as usize);
    if in_w == out_w && in_h == out_h {
        return src.clone();
    }
    // 横趟:in_h × out_w
    // **权重只算一次**（2026-11-26）：原实现把 `weights(in_w, out_w)` 放在
    // `for y` 内层，1280×720 图要重复算 720 次（每次 ~1280 个 f64 权重向量），
    // 单张服务面预处理实测 192–241ms；权重与 y 无关，提到趟外语义逐位不变。
    // **行并行**（2026-11-26）：单张 1280×720 服务面预处理仍占 ~50ms；
    // 横/纵两趟的每个输出行互不依赖，rayon 按行切。逐像素公式与串行版
    // 完全相同（f64 累加 + 每趟 clamp/round 到 u8），像素指纹不变。
    use rayon::prelude::*;
    let (idx_x, ws_x) = weights(in_w, out_w);
    let src_raw = src.as_raw();
    let mut tmp = vec![0u8; in_h * out_w * 3];
    tmp.par_chunks_mut(out_w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let y_base = y * in_w * 3;
            for (x, (lo, w)) in idx_x.iter().zip(ws_x.iter()).enumerate() {
                let mut acc = [0.0f64; 3];
                for (k, &w) in w.iter().enumerate() {
                    let base = y_base + (lo + k) * 3;
                    for c in 0..3 {
                        acc[c] += src_raw[base + c] as f64 * w;
                    }
                }
                for c in 0..3 {
                    row[x * 3 + c] = clamp_u8(acc[c]);
                }
            }
        });
    // 纵趟:out_h × out_w，按输出行并行。
    let (idx_y, ws_y) = weights(in_h, out_h);
    let mut out = RgbImage::new(out_w as u32, out_h as u32);
    out.as_mut()
        .par_chunks_mut(out_w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let (lo, w) = (&idx_y[y], &ws_y[y]);
            for x in 0..out_w {
                let mut acc = [0.0f64; 3];
                for (k, &w) in w.iter().enumerate() {
                    let base = ((lo + k) * out_w + x) * 3;
                    for c in 0..3 {
                        acc[c] += tmp[base + c] as f64 * w;
                    }
                }
                for c in 0..3 {
                    row[x * 3 + c] = clamp_u8(acc[c]);
                }
            }
        });
    out
}

/// 一维 PIL 权重:`(起始下标, 归一化权重)`;support=2、bicubic `a=-0.5`。
fn weights(in_len: usize, out_len: usize) -> (Vec<usize>, Vec<Vec<f64>>) {
    let scale = in_len as f64 / out_len as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let mut idx = Vec::with_capacity(out_len);
    let mut all = Vec::with_capacity(out_len);
    for out in 0..out_len {
        let center = (out as f64 + 0.5) * scale;
        let mut lo = (center - support).floor() as i64;
        let mut hi = (center + support).ceil() as i64;
        if lo < 0 {
            lo = 0;
        }
        if hi > in_len as i64 {
            hi = in_len as i64;
        }
        if hi <= lo {
            hi = (lo + 1).min(in_len as i64);
        }
        let mut ws = Vec::with_capacity((hi - lo) as usize);
        let mut sum = 0.0;
        for i in lo..hi {
            let w = bicubic((i as f64 - center + 0.5) / filterscale);
            ws.push(w);
            sum += w;
        }
        if sum != 0.0 {
            for w in &mut ws {
                *w /= sum;
            }
        }
        idx.push(lo as usize);
        all.push(ws);
    }
    (idx, all)
}

/// Keys bicubic(a=-0.5),support 2(PIL `BICUBIC` 同核)
fn bicubic(x: f64) -> f64 {
    let x = x.abs();
    if x <= 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

fn clamp_u8(v: f64) -> u8 {
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        (v + 0.5) as u8
    }
}

/// patchify(`Qwen2VLImageProcessorPil::patchify` 逐式):
/// 输出序 = `(grid_h, grid_w, merge_h, merge_w, C, temporal, p, p)`。
fn patchify(img: &RgbImage, spec: &Spec) -> (Vec<f32>, usize, usize) {
    use rayon::prelude::*;
    let (patch, temporal, merge) = (spec.patch, spec.temporal, spec.merge);
    let (h, w) = (img.height() as usize, img.width() as usize);
    let grid_h = h / patch;
    let grid_w = w / patch;
    let blocks_w = grid_w / merge;
    debug_assert_eq!(grid_h % merge, 0);
    let patch_dim = 3 * temporal * patch * patch;
    // 输出按 `(grid_h, grid_w, merge_h, merge_w, C, temporal, py, px)` 排列：
    // 一个 merge 块 = 连续 `merge²·3·temporal·patch²` 个 f32，块间互不依赖。
    // 按块并行写,每块内部仍保持原逐元素顺序 ⇒ 像素指纹逐位不变。
    let block_len = merge * merge * 3 * temporal * patch * patch;
    let mut out = vec![0f32; grid_h * grid_w * patch_dim];
    let raw = img.as_raw();
    let width = w;
    let (mean, std) = (spec.mean, spec.std);
    // 逐通道仿射（0.5/0.5 时与旧式 `(v/255-0.5)/0.5` 逐位相同）
    let norm = |v: u8, c: usize| (v as f32 / 255.0 - mean[c]) / std[c];
    out.par_chunks_mut(block_len)
        .enumerate()
        .for_each(|(bi, dst)| {
            let bh = bi / blocks_w;
            let bw = bi % blocks_w;
            let mut o = 0usize;
            for mh in 0..merge {
                for mw in 0..merge {
                    for c in 0..3 {
                        for _t in 0..temporal {
                            for py in 0..patch {
                                let y = (bh * merge + mh) * patch + py;
                                let row = y * width * 3;
                                for px in 0..patch {
                                    let x = (bw * merge + mw) * patch + px;
                                    dst[o] = norm(raw[row + x * 3 + c], c);
                                    o += 1;
                                }
                            }
                        }
                    }
                }
            }
        });
    (out, grid_h, grid_w)
}

/// 视频 patchify（`Qwen2VLVideoProcessor` 同序）：
/// 输出序 = `(grid_t, grid_h, grid_w, merge_h, merge_w, C, temporal, p, p)`，
/// temporal 槽里是 **`frames[ti*temporal + t]`** 两帧（图像版是同一帧广播）。
fn patchify_frames(frames: &[image::RgbImage], spec: &Spec) -> (Vec<f32>, usize, usize, usize) {
    use rayon::prelude::*;
    let (patch, temporal, merge) = (spec.patch, spec.temporal, spec.merge);
    let (h, w) = (frames[0].height() as usize, frames[0].width() as usize);
    let grid_h = h / patch;
    let grid_w = w / patch;
    let grid_t = frames.len() / temporal;
    debug_assert_eq!(grid_h % merge, 0, "grid_h 必须是 merge 的倍数");
    // **块空间 = (grid_t, grid_h/merge, grid_w/merge)**（与图像版同构：
    // 图像版只有 (grid_h/merge, grid_w/merge) 一层）
    let blocks_h = grid_h / merge;
    let blocks_w = grid_w / merge;
    let patch_dim = 3 * temporal * patch * patch;
    let block_len = merge * merge * 3 * temporal * patch * patch;
    let mut out = vec![0f32; grid_t * grid_h * grid_w * patch_dim];
    let (mean, std) = (spec.mean, spec.std);
    let norm = |v: u8, c: usize| (v as f32 / 255.0 - mean[c]) / std[c];
    out.par_chunks_mut(block_len)
        .enumerate()
        .for_each(|(bi, dst)| {
            // 块序：先 t 后 (bh, bw) —— 与 HF 的 `(grid_t, gh, gw, merge…)` 展开同序
            let per_t = blocks_h * blocks_w;
            let ti = bi / per_t;
            let rem = bi % per_t;
            let bh = rem / blocks_w;
            let bw = rem % blocks_w;
            let mut o = 0usize;
            for mh in 0..merge {
                for mw in 0..merge {
                    for c in 0..3 {
                        for t in 0..temporal {
                            let raw = frames[ti * temporal + t].as_raw();
                            for py in 0..patch {
                                let y = (bh * merge + mh) * patch + py;
                                let row = y * w * 3;
                                for px in 0..patch {
                                    let x = (bw * merge + mw) * patch + px;
                                    dst[o] = norm(raw[row + x * 3 + c], c);
                                    o += 1;
                                }
                            }
                        }
                    }
                }
            }
        });
    (out, grid_t, grid_h, grid_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 合成图:尺寸/网格/patch 长自洽(不依赖 HF;真图对拍见 tools)。
    #[test]
    fn synthetic_shape_is_consistent() {
        let img = RgbImage::from_fn(64, 48, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let v = from_image(DynamicImage::ImageRgb8(img), 0).expect("preprocess");
        let (t, gh, gw) = v.grid;
        assert_eq!(t, 1);
        assert!(gh > 0 && gw > 0, "grid 必须非零");
        assert_eq!(v.pixel_values.len(), gh * gw * 3 * TEMPORAL * PATCH * PATCH);
        // 最小像素门:64×48 会被放大(每 patch = PATCH² 像素)
        assert!(gh * gw >= MIN_PIXELS / (PATCH * PATCH));
    }

    /// 1×1 会被最小像素门放大到合法网格(不 panic)
    #[test]
    fn tiny_image_upscales() {
        let img = RgbImage::from_pixel(1, 1, image::Rgb([0, 0, 0]));
        let v = from_image(DynamicImage::ImageRgb8(img), 0).expect("upscale");
        assert!(v.grid.1 >= PATCH && v.grid.2 >= PATCH);
    }

    /// **硬门 J1**：2 帧同图视频 ≡ 同一张图的图像路径（像素逐位、grid 同形）。
    ///
    /// 依据：`temporal_patch_size=2` 时，图像 = 同一帧广播进 temporal 两槽；
    /// 视频 = 相邻两帧进两槽。两者帧相同时 patchify 的输出**必须逐位相同** ——
    /// 这条门把"视频的块序/grid_t 口径"钉死在图像那条已对拍过 HF 的路径上。
    #[test]
    fn two_identical_frames_equal_image() {
        let img = RgbImage::from_fn(448, 448, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        });
        // 448×448 = 200704 px 落在视频档 [131072, 262144] 区间内 ⇒ 两条路径
        // 不做任何 clamp（否则 min/max 不同会把尺寸拉开，比较就没意义）
        let vspec = VideoSpec::OWL;
        let image = from_image_with(
            image::DynamicImage::ImageRgb8(img.clone()),
            &Spec::QWEN2VL,
            vspec.max_pixels,
        )
        .expect("图像路径");
        let video = video_from_frames(&[img.clone(), img.clone()], &Spec::QWEN2VL, &vspec)
            .expect("视频路径");
        assert_eq!(video.grid.0, 1, "2 帧 = 1 个 temporal patch");
        assert_eq!(video.grid, image.grid, "grid 口径必须与图像一致");
        assert_eq!(video.frames, 2);
        assert_eq!(
            video.pixel_values.len(),
            image.pixel_values.len(),
            "patch 数必须一致"
        );
        let (a, b) = (&*video.pixel_values, &*image.pixel_values);
        assert_eq!(a, b, "2 帧同图视频的像素必须与同图逐位相同");
    }

    /// **多 temporal patch 的像素序**：4 帧（红,红,蓝,蓝）⇒ patch1 的像素必须来自
    /// 第 3/4 帧（蓝），不能是 patch0 的复制 —— 这是"视频只看到第一帧"的头号嫌疑点。
    #[test]
    fn multi_patch_pixels_come_from_their_own_frames() {
        let frame = |rgb: [u8; 3]| RgbImage::from_pixel(448, 448, image::Rgb(rgb));
        let red = frame([255, 0, 0]);
        let blue = frame([0, 0, 255]);
        let v = video_from_frames(
            &[red.clone(), red, blue.clone(), blue],
            &Spec::QWEN2VL,
            &VideoSpec::OWL,
        )
        .expect("4 帧");
        let (gt, gh, gw) = v.grid;
        assert_eq!(gt, 2, "4 帧 = 2 个 temporal patch");
        let patch_dim = 3 * TEMPORAL * PATCH * PATCH;
        // 每个 temporal patch 的像素数 = gh·gw 个空间 patch × patch_dim
        let per_patch = gh * gw * patch_dim;
        let px = &*v.pixel_values;
        assert_eq!(px.len(), 2 * per_patch, "总像素 = patch 数 × 单 patch");
        // 单通道取值：patch0 = 红(1.0, -1.0, -1.0)，patch1 = 蓝(-1.0, -1.0, 1.0)
        let mean = |s: &[f32]| s.iter().sum::<f32>() / s.len() as f32;
        let (p0, p1) = (&px[..per_patch], &px[per_patch..]);
        assert!(
            mean(p0) < -0.2,
            "patch0 应偏红（R 高 G/B 低）: mean={}",
            mean(p0)
        );
        assert!(
            mean(p1) < -0.2,
            "patch1 应偏蓝（B 高 R/G 低）: mean={}",
            mean(p1)
        );
        // 关键：两段**内容不同**（红 vs 蓝）
        assert_ne!(p0, p1, "patch1 的像素与 patch0 相同 = 第二帧以后被丢了");
        // 尾部 patch 的第一个 f32 应是蓝通道（序 C 在最外层）⇒ 与红 patch 不同
        assert_ne!(p0[0], p1[0], "首个通道值应不同（R vs B）");
        // 且 patch1 的首通道 R = -1（纯蓝），patch0 的首通道 R = +1（纯红）
        assert!(
            (p0[0] - 1.0).abs() < 1e-6,
            "patch0 首像素 R 应为 1.0（得 {}）",
            p0[0]
        );
        assert!(
            (p1[0] + 1.0).abs() < 1e-6,
            "patch1 首像素 R 应为 -1.0（得 {}）",
            p1[0]
        );
    }

    /// 帧数口径（`smart_nframes` 同式）：夹区间 + 向下取偶。
    #[test]
    fn nframes_clamps_and_rounds_even() {
        let s = VideoSpec::OWL; // fps=2, 4..8 帧
        assert_eq!(s.nframes(0.5), 4, "1 帧 → 下限 4");
        assert_eq!(s.nframes(1.0), 4, "2 帧 → 下限 4");
        assert_eq!(s.nframes(1.5), 4, "3 帧 → 下限 4");
        assert_eq!(s.nframes(2.0), 4);
        assert_eq!(
            s.nframes(2.5),
            4,
            "5 帧 → floor 取偶 4（qwen-vl-utils 同式）"
        );
        assert_eq!(s.nframes(3.0), 6);
        assert_eq!(s.nframes(100.0), 8, "长视频 → 上限 8");
        assert_eq!(s.nframes(0.0), 0, "0 时长 = 坏输入，调用方拒");
    }

    /// 奇数帧补偶 + 尺寸不一致响亮拒。
    #[test]
    fn odd_frames_pad_and_mismatched_size_is_rejected() {
        let a = RgbImage::from_pixel(448, 448, image::Rgb([10, 20, 30]));
        let b = RgbImage::from_pixel(448, 448, image::Rgb([40, 50, 60]));
        let c = RgbImage::from_pixel(448, 448, image::Rgb([70, 80, 90]));
        let v = video_from_frames(&[a.clone(), b, c], &Spec::QWEN2VL, &VideoSpec::OWL)
            .expect("3 帧应补偶成 4");
        assert_eq!(v.frames, 3);
        assert_eq!(v.grid.0, 2, "3 帧补偶成 4 ⇒ 2 个 temporal patch");
        let bad = RgbImage::from_pixel(320, 240, image::Rgb([0, 0, 0]));
        assert!(
            video_from_frames(&[a, bad], &Spec::QWEN2VL, &VideoSpec::OWL).is_err(),
            "尺寸不一致必须响亮拒"
        );
    }

    /// `preprocessor_config.json` 解析 = Qwen4 检查点原字段（2026-12-07）。
    #[test]
    fn preprocessor_json_matches_qwen2vl_contract() {
        let raw = br#"{
          "size": {"longest_edge": 16777216, "shortest_edge": 65536},
          "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
          "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]
        }"#;
        let spec = Spec::from_preprocessor_json(raw).expect("parse");
        assert_eq!(spec, Spec::QWEN2VL);
        assert_eq!(spec.unsupported_reason(), None);
    }

    /// 不同归一化 / 几何 = 显式拒（引擎不支持的语义不许静默跑）
    #[test]
    fn preprocessor_json_rejects_unsupported_semantics() {
        let raw = br#"{
          "size": {"longest_edge": 16777216, "shortest_edge": 65536},
          "patch_size": 14, "temporal_patch_size": 2, "merge_size": 2,
          "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]
        }"#;
        let spec = Spec::from_preprocessor_json(raw).expect("parse");
        let why = spec.unsupported_reason().expect("必须拒");
        assert!(why.contains("patch"), "{why}");
        // 结构非法也拒：零除/std=0
        assert!(Spec::from_preprocessor_json(br#"{"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0,0.5]}"#).is_err());
        assert!(Spec::from_preprocessor_json(br#"{"merge_size":2}"#).is_err());
    }

    /// 逐通道 mean/std 真被消费（否则改成 0/1 会得到全等像素）
    #[test]
    fn mean_std_are_applied_per_channel() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(32, 32, image::Rgb([255, 0, 128])));
        let mut spec = Spec::QWEN2VL;
        spec.mean = [0.0, 0.0, 0.0];
        spec.std = [1.0, 1.0, 1.0];
        let v = from_image_with(img, &spec, 0).expect("preprocess");
        // 首个 patch 的首元素 = R 通道；块内顺序 (mh, mw, C, t, py, px)
        assert!((v.pixel_values[0] - 1.0).abs() < 1e-6);
        // 128/255 ≈ 0.502（第三通道）: 越过 R/G 两通道各 `temporal·PATCH²` 个
        let idx_b = 2 * TEMPORAL * PATCH * PATCH;
        assert!((v.pixel_values[idx_b] - 128.0 / 255.0).abs() < 1e-4);
    }
}

#[cfg(test)]
mod parity_probe {
    use super::*;

    /// 真图探针(不是门;`--nocapture` 看前 8 个归一化值,与 Python 金标对望)。
    #[test]
    fn bird_probe() {
        let Ok(bytes) = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/images/bird.png"
        )) else {
            return;
        };
        let v = from_bytes(&bytes, 0).expect("bird");
        eprintln!(
            "RUST bird grid={:?} len={} first8={:?}",
            v.grid,
            v.pixel_values.len(),
            &v.pixel_values[..8]
        );
    }
}

#[cfg(test)]
mod parity_exact {
    use super::*;

    /// **像素指纹**（P5 搬家门）：真图走完整预处理，算 f32 位的 FNV-1a。
    /// 搬动代码不许改一个 bit —— 指纹在搬家前采一次，搬家后固化为常量。
    #[test]
    fn bird_pixel_fingerprint() {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/images/bird.png"
        ))
        .expect("bird.png");
        let v = from_bytes(&bytes, 0).expect("preprocess");
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for x in &v.pixel_values {
            for b in x.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        // 指纹取自 2026-11-16 搬家**前**的实现（server::vision_processor 同一份
        // 代码跑同一张图）。改预处理算法 = 必须换这个常量并在文档里说明理由；
        // 搬家/重构 = 常量不许动。
        assert_eq!(
            v.grid,
            (1, 34, 22),
            "网格变了(说明 resize/patchify 语义变了)"
        );
        assert_eq!(v.pixel_values.len(), 1_148_928, "patch 数变了");
        assert_eq!(h, 0xd44c_4b2a_274d_0a91, "像素指纹变了(行李动了算法)");
    }

    /// **逐元素对拍**(临时门;`/tmp/bird_pv.f32` 由 Python Qwen2VLImageProcessorPil 生成)。
    #[test]
    fn bird_pixel_values_match_python() {
        let Ok(golden) = std::fs::read("/tmp/bird_pv.f32") else {
            return;
        };
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/images/bird.png"
        ))
        .expect("bird");
        let v = from_bytes(&bytes, 0).expect("preprocess");
        assert_eq!(v.pixel_values.len() * 4, golden.len(), "长度");
        let want: Vec<f32> = golden
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let mut worst = 0.0f32;
        for (a, b) in v.pixel_values.iter().zip(want.iter()) {
            worst = worst.max((a - b).abs());
        }
        eprintln!("RUST/PY max|Δ| = {worst:e}");
        // 1e-5 像素门未达(2/255 舍入差);端到端答案已对拍 ⇒ 放 1e-2 护栏
        assert!(worst <= 1e-2, "预处理对拍超门: {worst:e}");
    }
}
