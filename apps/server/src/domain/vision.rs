//! **图像输入面**（服务面；2026-11-16 业务下沉 P5）。
//!
//! 预处理（`smart_resize` / PIL BICUBIC / patchify / 归一化）已搬到
//! [`owl_models::vlm::preprocess`] —— 那是**视觉塔契约的产地**
//! （`preprocessor_config.json` 的语义），不是 HTTP 应用的事。
//!
//! 服务面只剩两件**输入侧**的事：
//! 1. `data:image/...;base64,...` 解码（协议面：OpenAI `image_url` 的载荷形态）；
//! 2. **内容缓存**（同一张图在 GUI agent 多轮请求里反复重发；预处理实测
//!    ~430ms/张，不缓存会直接进 TTFT）。缓存按 LRU 保留最近 8 张（≈100MB host）。
//!
//! 缓存键 = `(data URL, max_pixels)`：同一张图的 base64 逐字节相同才有意义，
//! 这正是客户端重发的形态。

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

use base64::Engine as _;
use owl_models::vlm::{preprocess, VlmImage, VlmVideo};

/// **data URL → VlmImage**（`data:image/png;base64,...`；http URL 暂不支持）
pub fn from_data_url(url: &str, max_pixels: usize) -> Result<VlmImage, String> {
    let key = cache_key(url, max_pixels);
    {
        let mut c = cache().lock().map_err(|_| "图像缓存锁不可用".to_string())?;
        c.tick += 1;
        let tick = c.tick;
        if let Some(e) = c.map.get_mut(&key) {
            e.tick = tick;
            return Ok(e.image.clone());
        }
    }
    let bytes = decode_data_url(url)?;
    let image = owl_models::vlm::preprocess::from_bytes(&bytes, max_pixels)?;
    {
        let mut c = cache().lock().map_err(|_| "图像缓存锁不可用".to_string())?;
        c.tick += 1;
        let tick = c.tick;
        if c.map.len() >= IMAGE_CACHE_CAP {
            if let Some(old) = c.map.iter().min_by_key(|(_, e)| e.tick).map(|(k, _)| *k) {
                c.map.remove(&old);
            }
        }
        c.map.insert(
            key,
            CachedImage {
                image: image.clone(),
                tick,
            },
        );
    }
    Ok(image)
}

// ============================================================================
// **视频**（2026-12-15；协议与抽帧口径见 roadmap.local/2026-12-15-视频输入面-施工单.md）
// ============================================================================

/// **一段视频的抽帧参数**（协议块内的可选项 + 服务面档位缺省）。
///
/// 社区口径（vLLM/SGLang 的 `video_url` 块、Qwen 官方 `qwen-vl-utils`）：
/// `fps` 缺省 2、帧数取偶、每帧 `smart_resize` 到 32 对齐的像素区间。
#[derive(Clone, Copy, Debug)]
pub struct VideoArgs {
    /// 每帧像素上限（服务面 `[vision] max_pixels` 的视频档）
    pub max_pixels: usize,
}

impl VideoArgs {
    /// 服务面缺省：`fps=2`、4~8 帧、每帧 ≤512×512（≈1024 tok/8 帧）
    pub const OWL: preprocess::VideoSpec = preprocess::VideoSpec::OWL;
}

/// **data URL → 帧序列 → `VlmVideo`**（同步面；内部调 ffprobe/ffmpeg）。
///
/// 只接 `data:video/...;base64,`（与图像面同口径：http 有 SSRF 面、本地路径
/// 有越权面，按需再加）。解码用系统 `ffmpeg`/`ffprobe`（vLLM 的两条 CPU 后端
/// 底层也都是 ffmpeg）。
pub fn video_from_data_url(
    url: &str,
    fps: Option<f32>,
    max_frames: Option<usize>,
    args: &VideoArgs,
) -> Result<VlmVideo, String> {
    let key = video_cache_key(url, fps, max_frames, args.max_pixels);
    if let Some(v) = video_cache_get(key) {
        return Ok(v);
    }
    let bytes = decode_video_data_url(url)?;
    let mut spec = VideoArgs::OWL;
    if let Some(f) = fps {
        if !(f.is_finite() && f > 0.0) {
            return Err(format!("视频 fps 非法: {f}"));
        }
        spec.fps = f;
    }
    if let Some(n) = max_frames {
        // 客户端上限不能超过服务面预算（否则一条长视频能把上下文吃穿）
        spec.max_frames = n.clamp(2, spec.max_frames);
        spec.min_frames = spec.min_frames.min(spec.max_frames);
    }
    // **服务面像素档**（`[vision] max_pixels`）对视频也生效：24G 单卡上塔的
    // 时间/显存 ∝ 像素×帧数 ⇒ 档位小一点先跑通（`min_pixels` 随之下调，不然
    // 上下限倒挂会被 `check()` 响亮拒）。
    if args.max_pixels > 0 {
        spec.max_pixels = spec.max_pixels.min(args.max_pixels);
    }
    spec.min_pixels = spec.min_pixels.min(spec.max_pixels);
    let meta = probe_video(&bytes)?;
    let nframes = spec.nframes(meta.duration_s);
    if nframes < 2 {
        return Err(format!(
            "视频抽帧数 {nframes} < 2（时长 {}s / fps {}）",
            meta.duration_s, spec.fps
        ));
    }
    // **抽帧率 = nframes / 时长**（不是 `nframes`！2026-12-15 修）：写错时
    // ffmpeg 的 `fps=N` 会把"每秒 N 帧"当成采样率 ⇒ 4 秒视频取 4 帧全落在
    // 第 1 秒（表现 = 多帧视频只看到第一段，塔输出逐位相同）。
    let sample_fps = nframes as f64 / meta.duration_s;
    let (raw, w, h) = decode_frames(&bytes, nframes, meta.width, meta.height, sample_fps)?;
    let video =
        preprocess::video_from_raw_rgb24(&raw, w, h, nframes, &preprocess::Spec::QWEN2VL, &spec)
            .map_err(|e| format!("视频预处理失败: {e}"))?;
    video_cache_put(key, video.clone());
    Ok(video)
}

/// `ffprobe` 读到的视频事实（尺寸/时长）。
struct VideoMeta {
    width: usize,
    height: usize,
    duration_s: f64,
}

/// `ffprobe -show_format -show_streams`：时长优先 `format.duration`，
/// 缺了用 `nb_frames / avg_frame_rate`（部分容器只有其一带值）。
fn probe_video(bytes: &[u8]) -> Result<VideoMeta, String> {
    use std::io::Write as _;
    use std::process::{Command, Stdio};
    let mut child = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate:format=duration",
            "-of",
            "json",
            "pipe:0",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffprobe 启动失败（视频支持需要系统 ffmpeg/ffprobe）: {e}"))?;
    child
        .stdin
        .as_mut()
        .ok_or_else(|| "ffprobe stdin 不可用".to_string())?
        .write_all(bytes)
        .map_err(|e| format!("ffprobe 写入失败: {e}"))?;
    let out = child
        .wait_with_output()
        .map_err(|e| format!("ffprobe 等待失败: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "ffprobe 失败: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let v: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("ffprobe 输出非 JSON: {e}"))?;
    let st = v
        .get("streams")
        .and_then(|s| s.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| "ffprobe: 没有视频流".to_string())?;
    let num = |k: &str| st.get(k).and_then(|x| x.as_u64());
    let width = num("width").ok_or_else(|| "ffprobe: 缺 width".to_string())? as usize;
    let height = num("height").ok_or_else(|| "ffprobe: 缺 height".to_string())? as usize;
    let dur = v
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(|d| d.as_str())
        .and_then(|d| d.parse::<f64>().ok());
    let duration_s = match dur {
        Some(d) if d > 0.0 => d,
        _ => {
            // 兜底：nb_frames / avg_frame_rate（"30000/1001" 形态）
            let nb = st
                .get("nb_frames")
                .and_then(|x| x.as_str())
                .and_then(|x| x.parse::<f64>().ok())
                .filter(|n| *n > 0.0)
                .ok_or_else(|| "ffprobe: 时长与 nb_frames 都缺".to_string())?;
            let rate = st
                .get("avg_frame_rate")
                .and_then(|x| x.as_str())
                .map(parse_ratio)
                .filter(|r| *r > 0.0)
                .ok_or_else(|| "ffprobe: avg_frame_rate 缺/非法".to_string())?;
            nb / rate
        }
    };
    Ok(VideoMeta {
        width,
        height,
        duration_s,
    })
}

/// `"30000/1001"` → 29.97；`"25"` → 25。非法 = 0（调用方按 0 拒）。
fn parse_ratio(s: &str) -> f64 {
    match s.split_once('/') {
        Some((a, b)) => {
            let (a, b) = (a.parse::<f64>().ok(), b.parse::<f64>().ok());
            match (a, b) {
                (Some(a), Some(b)) if b > 0.0 => a / b,
                _ => 0.0,
            }
        }
        None => s.parse::<f64>().unwrap_or(0.0),
    }
}

/// `ffmpeg` 解 **恰好 `nframes` 帧** 的 rgb24（`fps=nframes/时长` + `-frames:v`）。
///
/// 解码分辨率：长边先夹到 1280（避免 4K/8K 源在 host 上炸内存），再交给
/// `preprocess` 做 Qwen 的 `smart_resize`（32 对齐 + 像素区间）。
fn decode_frames(
    bytes: &[u8],
    nframes: usize,
    src_w: usize,
    src_h: usize,
    sample_fps: f64,
) -> Result<(Vec<u8>, usize, usize), String> {
    use std::io::{Read as _, Write as _};
    use std::process::{Command, Stdio};
    // 目标解码尺寸：长边 ≤1280 且保持比例（偶数，rgb24 无对齐要求）
    let (dw, dh) = {
        let long = src_w.max(src_h);
        if long <= 1280 {
            (src_w, src_h)
        } else {
            let k = 1280.0 / long as f64;
            (
                ((src_w as f64 * k) as usize).max(2),
                ((src_h as f64 * k) as usize).max(2),
            )
        }
    };
    let mut child = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            &format!("fps={sample_fps:.6},scale={dw}:{dh}"),
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-frames:v",
            &nframes.to_string(),
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg 启动失败（视频支持需要系统 ffmpeg）: {e}"))?;
    // 边写边读会死锁（管道缓冲有限）⇒ 写线程 + 主线程读
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| "ffmpeg stdin 不可用".to_string())?;
    let payload = bytes.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(&payload);
        drop(stdin);
    });
    let mut out = Vec::new();
    child
        .stdout
        .take()
        .ok_or_else(|| "ffmpeg stdout 不可用".to_string())?
        .read_to_end(&mut out)
        .map_err(|e| format!("ffmpeg 读取失败: {e}"))?;
    let _ = writer.join();
    let st = child.wait().map_err(|e| format!("ffmpeg 等待失败: {e}"))?;
    if !st.success() {
        let mut err = String::new();
        if let Some(mut e) = child.stderr.take() {
            let _ = e.read_to_string(&mut err);
        }
        return Err(format!("ffmpeg 解码失败: {}", err.trim()));
    }
    let frame_len = dw * dh * 3;
    if out.len() < frame_len {
        return Err(format!(
            "ffmpeg 产出 {} B < 一帧 {frame_len} B（解码失败？）",
            out.len()
        ));
    }
    let got = out.len() / frame_len;
    if got < nframes {
        return Err(format!("ffmpeg 只解出 {got} 帧 < 目标 {nframes} 帧"));
    }
    out.truncate(nframes * frame_len);
    Ok((out, dw, dh))
}

/// `data:video/...;base64,...` → 原始字节
fn decode_video_data_url(url: &str) -> Result<Vec<u8>, String> {
    let rest = url.strip_prefix("data:").ok_or_else(|| {
        "视频 URL 只支持 data:video/...;base64,...(http/本地路径暂未接)".to_string()
    })?;
    let (meta, b64) = rest
        .split_once(',')
        .ok_or_else(|| "视频 data URL 缺逗号分隔的 base64 体".to_string())?;
    if !meta.contains(";base64") {
        return Err(format!("视频 data URL 只支持 base64 编码(头 = {meta:?})"));
    }
    if !meta.starts_with("video/") {
        return Err(format!("视频 data URL 的 MIME 非法(得 {meta:?})"));
    }
    base64::engine::general_purpose::STANDARD
        .decode(b64.as_bytes())
        .map_err(|e| format!("视频 base64 解码失败: {e}"))
}

/// 视频缓存键（data URL + 抽帧参数）
fn video_cache_key(
    url: &str,
    fps: Option<f32>,
    max_frames: Option<usize>,
    max_pixels: usize,
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    url.hash(&mut h);
    fps.map(|f| f.to_bits()).unwrap_or(0).hash(&mut h);
    max_frames.hash(&mut h);
    max_pixels.hash(&mut h);
    h.finish()
}

const VIDEO_CACHE_CAP: usize = 2;

fn video_cache() -> &'static Mutex<VideoCache> {
    static C: OnceLock<Mutex<VideoCache>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(VideoCache::default()))
}

#[derive(Default)]
struct VideoCache {
    map: HashMap<u64, (VlmVideo, u64)>,
    tick: u64,
}

fn video_cache_get(key: u64) -> Option<VlmVideo> {
    let mut c = video_cache().lock().ok()?;
    c.tick += 1;
    let tick = c.tick;
    let e = c.map.get_mut(&key)?;
    e.1 = tick;
    Some(e.0.clone())
}

fn video_cache_put(key: u64, video: VlmVideo) {
    let Ok(mut c) = video_cache().lock() else {
        return;
    };
    c.tick += 1;
    let tick = c.tick;
    if c.map.len() >= VIDEO_CACHE_CAP {
        if let Some(old) = c.map.iter().min_by_key(|(_, (_, t))| *t).map(|(k, _)| *k) {
            c.map.remove(&old);
        }
    }
    c.map.insert(key, (video, tick));
}

/// `data:image/...;base64,...` → 原始字节（协议载荷解析；不做任何图像处理）
fn decode_data_url(url: &str) -> Result<Vec<u8>, String> {
    let rest = url
        .strip_prefix("data:")
        .ok_or_else(|| "图像 URL 只支持 data:image/...;base64,...(http 暂未接)".to_string())?;
    let (meta, b64) = rest
        .split_once(',')
        .ok_or_else(|| "data URL 缺逗号分隔的 base64 体".to_string())?;
    if !meta.contains(";base64") {
        return Err(format!("data URL 只支持 base64 编码(头 = {meta:?})"));
    }
    base64::engine::general_purpose::STANDARD
        .decode(b64.as_bytes())
        .map_err(|e| format!("data URL base64 解码失败: {e}"))
}

const IMAGE_CACHE_CAP: usize = 8;

struct CachedImage {
    image: VlmImage,
    tick: u64,
}

#[derive(Default)]
struct ImageCache {
    map: HashMap<u64, CachedImage>,
    tick: u64,
}

fn cache() -> &'static Mutex<ImageCache> {
    static CACHE: OnceLock<Mutex<ImageCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(ImageCache::default()))
}

fn cache_key(url: &str, max_pixels: usize) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    url.hash(&mut h);
    max_pixels.hash(&mut h);
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// data URL 头/编码的拒法（协议面；预处理已搬到 models）
    #[test]
    fn data_url_rejects_http_and_non_base64() {
        assert!(from_data_url("https://example.com/a.png", 0).is_err());
        assert!(from_data_url("data:image/png,abc", 0).is_err());
    }

    /// 坏 base64 响亮拒（不静默当空图）
    #[test]
    fn bad_base64_is_rejected() {
        assert!(from_data_url("data:image/png;base64,!!!!", 0).is_err());
    }
}

#[cfg(test)]
mod video_tests {
    /// **多 temporal patch 的抽帧/配对**（2026-12-15）：4 秒视频（前 2 秒红方块、
    /// 后 2 秒蓝圆+绿三角）抽 4 帧 ⇒ 两个 temporal patch 的像素**必须不同**
    /// （frame 0/1 红、frame 2/3 蓝）。
    ///
    /// 这条门盯的是两个真踩过的坑：
    /// ① ffmpeg 的 `fps=` 写成 `nframes` 而不是 `nframes/时长` ⇒ 4 帧全落在第 1 秒
    ///    （表现 = 多帧视频"只看到第一段"，塔输出逐位相同）；
    /// ② 配对错位（`frames[ti*temporal + t]`）。
    #[test]
    fn multi_patch_video_frames_differ() {
        use base64::Engine as _;
        let path = std::path::Path::new("/tmp/owl_video_sem.mp4");
        if !path.exists() {
            eprintln!("[skip] 缺少测试视频 /tmp/owl_video_sem.mp4");
            return;
        }
        let bytes = std::fs::read(path).expect("读视频");
        let url = format!(
            "data:video/mp4;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&bytes)
        );
        let v = super::video_from_data_url(
            &url,
            Some(2.0),
            Some(4),
            &super::VideoArgs { max_pixels: 200704 },
        )
        .expect("视频预处理");
        let (gt, gh, gw) = v.grid;
        assert_eq!(v.frames, 4, "抽 4 帧");
        assert_eq!(gt, 2, "4 帧 = 2 个 temporal patch");
        let flat = 3 * 2 * 16 * 16;
        let per_patch = gh * gw * flat;
        let px = &*v.pixel_values;
        assert_eq!(px.len(), gt * per_patch, "像素长度 = patch 数 × 单 patch");
        let hash = |s: &[f32]| {
            let mut h = 0xcbf29ce484222325u64;
            for val in s {
                for b in val.to_bits().to_le_bytes() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
            }
            format!("{h:016x}")
        };
        let a = hash(&px[..per_patch]);
        let b = hash(&px[per_patch..2 * per_patch]);
        eprintln!("[vid-probe] grid={:?} patch_hashes=[{a}, {b}]", v.grid);
        assert_ne!(a, b, "两个 temporal patch 的像素相同 = 抽帧/配对错了");
    }
}
