//! One scenario per feature family. Assertions are structural (tools, files,
//! usage, engine counters) or simple colour/fact checks — never model prose.

use serde_json::{json, Value};

use crate::client::{ChatReply, Client};
use crate::workload::png::{data_url_png, data_url_square, BLUE, CYAN, GREEN, PURPLE, RED, YELLOW};
use crate::workload::report::{ScenarioReport, TurnRecord};
use crate::workload::{gui, image_count, remove_oldest_image, report, Args, Ctx, Workspace};

const SYS_TEXT: &str =
    "You are a careful assistant. Answer concisely. Use the conversation history; never invent facts.";
const SYS_TOOLS: &str = "You are a coding agent. You have tools: read, write, edit, bash. \
You MUST use the provided tools for file operations; never invent file contents. \
When asked to create a file, call write. When asked to verify, call read or bash. \
Keep answers short and only answer after the tool results.";
const SYS_VISION: &str = "You are a vision-capable assistant. Describe images accurately. \
When asked for a colour, answer with one lowercase English colour word.";
const SYS_MIXED: &str = "You are a coding agent with vision. Use the provided tools for file \
operations; never invent file contents. Describe the image accurately. Keep answers short.";

const IMG_W: u32 = 256;
const IMG_H: u32 = 256;

fn session(pid: u32, tag: &str) -> String {
    format!("wl-{tag}-{pid}")
}

fn ensure(cond: bool, msg: impl Into<String>) -> Result<(), String> {
    if cond {
        Ok(())
    } else {
        Err(msg.into())
    }
}

fn lower(s: &str) -> String {
    s.to_lowercase()
}

fn has(r: &ChatReply, needle: &str) -> bool {
    lower(r.text()).contains(&lower(needle))
}

fn nonce(pid: u32) -> String {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("{pid}-{ms}")
}

/// 服务端吸收删图的日志指纹。2026-10-28 起 info 行从「前缀无感删除」
/// 改为「[img-evict] leave-gap:」;两种都认,避免测试门跟日志文案漂移。
fn log_has_absorbed(log: &str) -> bool {
    log.lines()
        .any(|l| l.contains("前缀无感删除") || l.contains("leave-gap:"))
}

fn log_absorbed_count(log: &str) -> usize {
    log.lines()
        .filter(|l| l.contains("前缀无感删除") || l.contains("leave-gap:"))
        .count()
}

fn image_part(url: &str, evict: bool) -> Value {
    let mut part = json!({"type": "image_url", "image_url": {"url": url}});
    if evict {
        part["owl_evict"] = Value::Bool(true);
    }
    part
}

fn remove_image(history: &mut [Value], url: &str) -> bool {
    for msg in history.iter_mut() {
        let Some(arr) = msg.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        if let Some(pos) = arr
            .iter()
            .position(|p| p["image_url"]["url"].as_str() == Some(url))
        {
            arr.remove(pos);
            return true;
        }
    }
    false
}

fn tool_names(ctx: &Ctx<'_>) -> Vec<String> {
    ctx.turns.iter().flat_map(|t| t.tools.clone()).collect()
}

const SYS_GUI: &str = "You are a GUI agent controlling a desktop. You have exactly these tools: \
screenshot, click, type, key. Every tool call returns the current screen as an image. \
The harness executes every tool call, attaches the resulting screen, and keeps only the three \
newest screenshots in the conversation; older images are removed automatically. \
A single assistant response may contain several tool calls. The user does not act between them; \
the agent loop executes all calls and sends the tool results back to you. \
Follow the user's step list in order and use the attached images.";

// ── 0. real GUI-agent load: tools return screenshots, keep newest three ───
pub(crate) fn gui_agent_screenshots(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("gui_agent_screenshots", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "gui_agent_screenshots",
        Some(session(pid, "gui")),
        true,
        max_tokens,
        ws.path(),
    );
    ctx.log_path = args.server_log.as_ref().map(std::path::PathBuf::from);
    // Unique run tag: the prefix tree is content-addressed, so two identical
    // GUI transcripts would share image-bearing blocks and the first delete
    // would be refused as "shared suffix" (refs > 1) instead of absorbed.
    ctx.system(&format!("{SYS_GUI} Run tag: {}.", nonce(pid)));
    ctx.gui = Some(gui::GuiAgent::new());
    ctx.image_limit = Some(3);
    let log_mark = ctx.log_mark();
    let result = (|| -> Result<String, String> {
        let reply = ctx.send(json!(
            "Complete these six steps in order. The user does not act between steps; the \
             agent loop executes every tool call and returns the screen after each action.\n\
             1. screenshot\n\
             2. In one assistant response, emit two separate function calls: \
                click(64, 64) and click(192, 192). Do not split them across responses.\n\
             3. type the text \"owl\" into the focused field\n\
             4. press the ENTER key\n\
             5. screenshot\n\
             6. After the final screenshot, answer with the dominant colour of the latest \
                screenshot as one lowercase English colour word. Do not answer earlier."
        ))?;
        let names = tool_names(&ctx);
        ensure(
            names.iter().filter(|n| *n == "screenshot").count() >= 2,
            format!("截图次数不足: {names:?}"),
        )?;
        ensure(
            names.iter().filter(|n| *n == "click").count() >= 2,
            format!("点击次数不足: {names:?}"),
        )?;
        ensure(
            names.iter().any(|n| n == "type"),
            format!("没有 type: {names:?}"),
        )?;
        ensure(
            names.iter().any(|n| n == "key"),
            format!("没有 key: {names:?}"),
        )?;
        ensure(
            names.len() >= 6,
            format!("工具调用少于 6 次,不足以触发图片窗口: {names:?}"),
        )?;
        // A single assistant response may return several function calls; the
        // agent loop executes all of them. Do not assert one tool per round.
        let max_images = ctx.turns.iter().map(|t| t.images).max().unwrap_or(0);
        ensure(
            max_images <= 3,
            format!(
                "请求里图片数超过 3: {max_images}(turns={:?})",
                ctx.turns.iter().map(|t| t.images).collect::<Vec<_>>()
            ),
        )?;
        ensure(
            ctx.image_prunes.len() >= 3,
            format!("只删除了 {} 张旧图(期望 ≥3)", ctx.image_prunes.len()),
        )?;
        ensure(
            image_count(&ctx.history) == 3,
            format!("结束时历史图片数 = {}(期望 3)", image_count(&ctx.history)),
        )?;
        let log = ctx.log_since(log_mark);
        if ctx.log_path.is_some() {
            let absorbed = log_absorbed_count(&log);
            ensure(
                absorbed >= 3,
                format!(
                    "服务端只吸收 {absorbed} 次旧图删除(期望 ≥3);img-evict={:?}",
                    log.lines()
                        .filter(|l| l.contains("img-evict"))
                        .collect::<Vec<_>>()
                ),
            )?;
        }
        // 最后三轮都在首次 prune 之后;不能把 t4(刚好 3 图、尚未删图)
        // 的 cached 当成删除吸收的证据。
        let warm = ctx
            .turns
            .iter()
            .rev()
            .take(3)
            .map(|t| t.cached_pct())
            .fold(0.0f64, f64::max);
        ensure(
            warm >= 30.0,
            format!("三图窗口下 cached 最高只有 {warm:.1}%(前缀/删图吸收失败)"),
        )?;
        ensure(
            has(&reply, "yellow"),
            format!("最终颜色不是 yellow: {:?}", reply.text()),
        )?;
        let screen = ctx
            .gui
            .as_ref()
            .map(gui::GuiAgent::screen)
            .unwrap_or((0, 0, 0));
        ensure(
            screen == crate::workload::png::YELLOW,
            format!("GUI 终态颜色 {screen:?} != yellow"),
        )?;
        Ok(format!(
            "tools={} prunes={} images={} max_images/round={} warm_cached={warm:.1}% final=yellow",
            names.len(),
            ctx.image_prunes.len(),
            image_count(&ctx.history),
            max_images,
        ))
    })();
    Ok(report("gui_agent_screenshots", ctx, result))
}

/// **质量门：能力问句也必须先调工具**。
///
/// 这是前端/GUI agent 的业务层护栏（不是推理引擎配置）：用户问
/// 「你能使用 GUI 工具来浏览一下界面吗？」时，模型必须调用 `screenshot`，
/// 不允许只输出一段“我已经看到了…”的文本。旧 GUI workload 只测脚本化的
/// 六步任务，覆盖不到这种能力问句，所以模型幻觉没有被门抓住。
const SYS_GUI_TOOL_GUARD: &str = "Hard rule: when the user asks you to look at, inspect, \
browse, or operate the screen, you MUST call the `screenshot` tool first. Do NOT claim to \
have seen the screen, and do NOT describe screen contents, unless a screenshot tool result \
is present in the conversation. If no screenshot result is present, call the tool instead \
of answering.";

// ── 0b. quality gate: ambiguous capability prompt still must call screenshot ─
pub(crate) fn gui_capability_prompt(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("gui_capability_prompt", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "gui_capability_prompt",
        Some(session(pid, "gui-cap")),
        true,
        max_tokens,
        ws.path(),
    );
    ctx.log_path = args.server_log.as_ref().map(std::path::PathBuf::from);
    ctx.system(&format!(
        "{SYS_GUI} {SYS_GUI_TOOL_GUARD} Run tag: {}.",
        nonce(pid)
    ));
    ctx.gui = Some(gui::GuiAgent::new());
    ctx.image_limit = Some(3);
    let result = (|| -> Result<String, String> {
        let reply = ctx.send(json!("你能使用 GUI 工具来浏览一下界面吗？"))?;
        let names = tool_names(&ctx);
        ensure(
            names.iter().any(|n| n == "screenshot"),
            format!(
                "能力问句没有触发 screenshot（模型直接文本作答）: tools={names:?} content={:?}",
                reply.text()
            ),
        )?;
        ensure(
            ctx.turns.first().is_some_and(|t| t.finish == "tool_calls"),
            format!("首个模型响应不是 tool_calls: {:?}", ctx.turns.first()),
        )?;
        ensure(
            image_count(&ctx.history) >= 1,
            "screenshot 结果没有作为图片回填到历史",
        )?;
        ensure(
            !reply.text().trim().is_empty(),
            "screenshot 之后没有最终正文",
        )?;
        Ok(format!(
            "tools={names:?} turns={} images={} final={:?}",
            ctx.turns.len(),
            image_count(&ctx.history),
            reply.text()
        ))
    })();
    Ok(report("gui_capability_prompt", ctx, result))
}

// ── 1. text multi-turn ────────────────────────────────────────────────────
pub(crate) fn text_multiturn(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("text_multiturn", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "text_multiturn",
        Some(session(pid, "text")),
        false,
        max_tokens,
        ws.path(),
    );
    ctx.system(SYS_TEXT);
    let result = (|| -> Result<String, String> {
        // No-image multipart content: exercises the server-side text boundary
        // normalization and proves the next turn still hits the prefix cache.
        ctx.send(json!([
            {"type": "text", "text": "Remember this codeword: BLUE-OTTER-42."},
            {"type": "text", "text": "Reply with OK only."}
        ]))?;
        let r2 = ctx.send(json!(
            "What is the codeword? Answer with the codeword only."
        ))?;
        ensure(
            has(&r2, "BLUE-OTTER-42"),
            format!("第二轮丢码字: {:?}", r2.text()),
        )?;
        let r3 = ctx.send(json!(
            "Write one short sentence that contains the codeword and the word owl."
        ))?;
        ensure(has(&r3, "BLUE-OTTER-42"), "第三轮丢码字")?;
        ensure(has(&r3, "owl"), "第三轮没有 owl")?;
        let t2 = &ctx.turns[1];
        let t3 = &ctx.turns[2];
        ensure(
            t2.cached > 0,
            format!("第二轮 cached=0(前缀守卫失败): {t2:?}"),
        )?;
        ensure(t2.prompt > 0 && t3.prompt > 0, "usage.prompt_tokens 未上报")?;
        Ok(format!(
            "2nd cached {:.1}% / 3rd cached {:.1}%",
            t2.cached_pct(),
            t3.cached_pct()
        ))
    })();
    Ok(report("text_multiturn", ctx, result))
}

// ── 2. tool roundtrip: write -> read -> bash ──────────────────────────────
pub(crate) fn tool_roundtrip(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("tool_roundtrip", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "tool_roundtrip",
        Some(session(pid, "tools")),
        true,
        max_tokens,
        ws.path(),
    );
    ctx.system(SYS_TOOLS);
    let result = (|| -> Result<String, String> {
        let reply = ctx.send(json!(
            "Create a file named hello.txt in the workspace with exactly 'owl-tool-ok' \
             (no trailing newline). Then read it back with the read tool and run \
             `wc -c hello.txt` with bash. Report the byte count."
        ))?;
        let names = tool_names(&ctx);
        ensure(!names.is_empty(), "模型没有调用任何工具")?;
        ensure(
            names.iter().any(|n| n == "write"),
            format!("没有 write 调用: {names:?}"),
        )?;
        ensure(
            names.iter().any(|n| n == "read" || n == "bash"),
            format!("没有 read/bash 验证: {names:?}"),
        )?;
        let path = ws.path().join("hello.txt");
        let content = std::fs::read_to_string(&path).map_err(|e| format!("hello.txt: {e}"))?;
        ensure(
            content == "owl-tool-ok",
            format!("文件内容不符: {content:?}"),
        )?;
        ensure(
            has(&reply, "11"),
            format!("最终答复没报 11: {:?}", reply.text()),
        )?;
        Ok(format!("tools={names:?}, bytes=11"))
    })();
    Ok(report("tool_roundtrip", ctx, result))
}

// ── 3. vision chat: two images in one request ────────────────────────────
pub(crate) fn vision_chat(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("vision_chat", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "vision_chat",
        Some(session(pid, "vision")),
        false,
        max_tokens,
        ws.path(),
    );
    ctx.system(SYS_VISION);
    let red = data_url_png(IMG_W, IMG_H, RED);
    let blue = data_url_png(IMG_W, IMG_H, BLUE);
    let result = (|| -> Result<String, String> {
        let reply = ctx.send(json!([
            {"type": "text", "text": "Name the dominant colour of each of the two images, in order, separated by a comma. Use one lowercase English colour word per image."},
            image_part(&red, false),
            image_part(&blue, false),
        ]))?;
        ensure(
            has(&reply, "red"),
            format!("没识别红色: {:?}", reply.text()),
        )?;
        ensure(
            has(&reply, "blue"),
            format!("没识别蓝色: {:?}", reply.text()),
        )?;
        Ok("red + blue".to_string())
    })();
    Ok(report("vision_chat", ctx, result))
}

// ── 3bis. **陈旧图像 KV 门**(2026-11-03 定谳) ───────────────────────────────
//
// 形状 = 「同提示词 + 不同截图」:**文本逐字节相同,只有像素不同**。
// 块身份若只看 token(图像只是字面相同的占位符)⇒ 第二条请求整链命中
// ⇒ 复用上一条的图像 KV ⇒ 模型对着**旧图**答(真机:`cached_tokens` 1088/1100,
// 输出坐标逐点等于上一张图的方块位置;GUI agent 表现为"点不中、偏几十像素")。
//
// 判据:
//  1. 两次答复的方块坐标必须不同(修前逐字节相同);
//  2. 第二次的 `cached_tokens` 必须 **小于** 第二次单独重发时的对照组
//     (即图像块不再被复用) —— 用「同图重发」当正对照。
pub(crate) fn image_content_identity(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    const W: u32 = 640;
    const H: u32 = 360;
    let ws = Workspace::new("image_content_identity", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "image_content_identity",
        Some(session(pid, "imgid")),
        false,
        max_tokens,
        ws.path(),
    );
    ctx.system(SYS_VISION);
    // 关思考:本门只比"坐标是否随图变",思考会吃掉 max_tokens(实测 2048 全给 reasoning)
    ctx.template_kwargs = Some(json!({"enable_thinking": false}));
    // 两个**同形不同位**的方块:左上 vs 右下
    let tl = data_url_square(W, H, W / 5, H / 5, 48);
    let br = data_url_square(W, H, W * 4 / 5, H * 4 / 5, 48);
    let ask = json!([{"type": "text", "text":
        "Report the centre of the red square on a 0..1000 normalised grid          (x right, y down). Answer with JSON only: {\"x\":<0..1000>,\"y\":<0..1000>}"}]);
    let n_sys = ctx.history.len(); // 只有 system:每次发完**截回**它 ⇒ 三次请求的
                                   // 文本逐字节相同、只有图像像素不同(门的形状)
    let result = (|| -> Result<String, String> {
        let send = |ctx: &mut Ctx<'_>, img: &str| -> Result<crate::client::ChatReply, String> {
            ctx.history.truncate(n_sys);
            let mut content = ask.as_array().cloned().unwrap_or_default();
            content.insert(0, image_part(img, false));
            ctx.send(Value::Array(content))
        };
        let a1 = send(&mut ctx, &tl)?;
        let b1 = send(&mut ctx, &br)?; // 同文本、换图
        let b2 = send(&mut ctx, &br)?; // 同文本、同图(正对照:图像块本就该命中)

        let json_point = |t: &str| -> Option<(f64, f64)> {
            let s = &t[t.find('{')?..=t.rfind('}')?];
            let v: Value = serde_json::from_str(s).ok()?;
            Some((v.get("x")?.as_f64()?, v.get("y")?.as_f64()?))
        };
        let (ax, ay) =
            json_point(a1.text()).ok_or_else(|| format!("A 答复不解析: {:?}", a1.text()))?;
        let (bx, by) =
            json_point(b1.text()).ok_or_else(|| format!("B 答复不解析: {:?}", b1.text()))?;
        // ① 坐标必须**随图变**(修前逐字节相同 = 复用了上一张图的 KV)
        ensure(
            (ax, ay) != (bx, by),
            format!("换图后答复完全相同 ⇒ 复用了上一张图的图像 KV: {ax},{ay}"),
        )?;
        // ② 而且要各自**落在自己的方块上**(左上 = 200/1000,右下 = 800/1000)
        let near = |v: f64, want: f64| (v - want).abs() < 150.0;
        ensure(
            near(ax, 200.0) && near(ay, 200.0),
            format!("A(左上)答偏: {ax},{ay}(期望 ≈200,200)"),
        )?;
        ensure(
            near(bx, 800.0) && near(by, 800.0),
            format!("B(右下)答偏: {bx},{by}(期望 ≈800,800)"),
        )?;
        Ok(format!(
            "A=({ax},{ay}) B=({bx},{by}) cached(A1)={} cached(B1)={} cached(B2)={}",
            a1.usage.cached_tokens, b1.usage.cached_tokens, b2.usage.cached_tokens
        ))
    })();
    Ok(report("image_content_identity", ctx, result))
}

// ── 4. mixed image + tool call ───────────────────────────────────────────
pub(crate) fn mixed_tool_image(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("mixed_tool_image", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "mixed_tool_image",
        Some(session(pid, "mixed")),
        true,
        max_tokens,
        ws.path(),
    );
    ctx.system(SYS_MIXED);
    let red = data_url_png(IMG_W, IMG_H, RED);
    let result = (|| -> Result<String, String> {
        let reply = ctx.send(json!([
            image_part(&red, false),
            {"type": "text", "text": "This is a screenshot. Create a file named color.txt containing the dominant colour of the image as one lowercase English word (no newline). Then read it back. Finally answer with the colour."},
        ]))?;
        let names = tool_names(&ctx);
        ensure(
            names.iter().any(|n| n == "write"),
            format!("没有 write: {names:?}"),
        )?;
        let path = ws.path().join("color.txt");
        let color = std::fs::read_to_string(&path)
            .map_err(|e| format!("color.txt: {e}"))?
            .trim()
            .to_lowercase();
        ensure(color == "red", format!("color.txt={color:?}"))?;
        ensure(
            has(&reply, "red"),
            format!("最终答复没红: {:?}", reply.text()),
        )?;
        Ok(format!("tools={names:?}, color=red"))
    })();
    Ok(report("mixed_tool_image", ctx, result))
}

fn assert_image_delete_absorbed(
    label: &str,
    last: &TurnRecord,
    log: &str,
    has_log: bool,
    min_cached_pct: f64,
) -> Result<(), String> {
    if has_log {
        ensure(
            log_has_absorbed(log),
            format!(
                "{label}: server log 未出现吸收;img-evict 行: {:?}",
                log.lines()
                    .filter(|l| l.contains("img-evict"))
                    .collect::<Vec<_>>()
            ),
        )?;
    }
    ensure(
        last.cached > 0,
        format!(
            "{label}: cached=0(删点之后重算;log 吸收证据={})",
            log_has_absorbed(log)
        ),
    )?;
    ensure(
        last.cached_pct() >= min_cached_pct,
        format!(
            "{label}: cached={:.1}%(期望 ≥{min_cached_pct:.0}%)",
            last.cached_pct()
        ),
    )?;
    Ok(())
}

// ── 5. image prefix-transparent deletion (marked + control + implicit) ───
// 结构性豁免(2026-11-02 clippy 清理):派发/契约 ABI:参数表就是调用面,拆结构体会把每个调用点变成二次装箱
#[allow(clippy::too_many_arguments)]
fn delete_arm(
    client: &Client,
    max_tokens: usize,
    root: &std::path::Path,
    tag: &str,
    nonce: &str,
    session: Option<String>,
    marked: bool,
    log_path: Option<&std::path::Path>,
) -> Result<(Vec<TurnRecord>, String), String> {
    let mut ctx = Ctx::new(
        client,
        &format!("image_delete_marked/{tag}"),
        session,
        false,
        max_tokens,
        root,
    );
    ctx.log_path = log_path.map(std::path::Path::to_path_buf);
    ctx.system(SYS_VISION);
    let red = data_url_png(IMG_W, IMG_H, RED);
    let blue = data_url_png(IMG_W, IMG_H, BLUE);
    ctx.send(json!([
        {"type": "text", "text": format!("History starts here [{nonce}-{tag}].")},
        image_part(&red, marked),
        {"type": "text", "text": format!("Keep this middle text [{nonce}-{tag}].")},
        image_part(&blue, marked),
        {"type": "text", "text": format!("History ends here [{nonce}-{tag}]. Reply with OK.")},
    ]))?;
    ensure(
        remove_image(&mut ctx.history, &red),
        "第一轮的 red 图没找到",
    )?;
    let log_mark = ctx.log_mark();
    let reply = ctx.send(json!(
        "The first image was removed. Which colour is the remaining image? \
         Answer with one lowercase English colour word."
    ))?;
    let log = ctx.log_since(log_mark);
    let log_absorbed = log_has_absorbed(&log);
    ensure(
        has(&reply, "blue"),
        format!("保留图没答蓝: {:?}", reply.text()),
    )?;
    let last = ctx.last();
    if marked {
        // Release builds compile counter_add! out (zero overhead); the info log is
        // the stable observable. cached_tokens independently proves the suffix hit.
        if log_path.is_some() {
            ensure(
                log_absorbed,
                format!(
                    "server log 未出现吸收(marked);img-evict 行: {:?}",
                    log.lines()
                        .filter(|l| l.contains("img-evict"))
                        .collect::<Vec<_>>()
                ),
            )?;
        }
        ensure(
            last.cached > 0,
            format!("marked 臂 cached=0(删点之后重算;log_absorbed={log_absorbed})"),
        )?;
        ensure(
            last.cached_pct() >= 30.0,
            format!("marked 臂 cached={:.1}%(期望 ≥30%)", last.cached_pct()),
        )?;
    } else {
        if log_path.is_some() {
            ensure(
                !log_absorbed,
                format!(
                    "control 臂不应吸收,但日志出现前缀无感删除: {:?}",
                    log.lines()
                        .filter(|l| l.contains("img-evict"))
                        .collect::<Vec<_>>()
                ),
            )?;
        }
        // 无日志时的弱判据:只靠前缀(删点之前)命中。不同 prompt 形状下
        // 这份前缀可以到 30%+;有日志时上面的 `!log_absorbed` 才是硬判据。
        ensure(
            last.cached_pct() < 50.0,
            format!(
                "control 臂 cached={:.1}%(删点之后不应命中)",
                last.cached_pct()
            ),
        )?;
    }
    let detail = format!(
        "{tag}: cached={:.1}% log_absorbed={log_absorbed} absorbed_metric={} rotate_metric={}",
        last.cached_pct(),
        last.absorbed,
        last.rotate_bytes
    );
    Ok((ctx.turns, detail))
}

// NOTE: the two-image arm keeps a token-stable text boundary. The sliding
// scenario puts a newline before each screenshot (a realistic GUI block); with
// no separator, BPE can merge the text before/after the removed image, so the
// token-level delete detector cannot align (observed on 27B). A real harness
// should keep images on their own line/block.
pub(crate) fn image_delete_marked(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("image_delete_marked", pid, args.keep)?;
    let mut turns = Vec::new();
    let mut details = Vec::new();
    let mut pass = true;
    // pi-shaped no-session arm first: implicit session 0 must be fresh.
    let arms = [
        ("implicit", None, true),
        ("marked", Some(session(pid, "img-marked")), true),
        ("control", Some(session(pid, "img-control")), false),
    ];
    let log_path = args.server_log.as_ref().map(std::path::Path::new);
    let nonce = nonce(pid);
    for (tag, sess, marked) in arms {
        match delete_arm(
            client,
            max_tokens,
            ws.path(),
            tag,
            &nonce,
            sess,
            marked,
            log_path,
        ) {
            Ok((t, d)) => {
                turns.extend(t);
                details.push(d);
            }
            Err(e) => {
                pass = false;
                details.push(format!("{tag}: FAIL {e}"));
            }
        }
    }
    Ok(ScenarioReport {
        name: "image_delete_marked".to_string(),
        pass,
        detail: details.join(" | "),
        turns,
    })
}

// ── 6. delete a middle image from a three-image history ─────────────────
pub(crate) fn image_delete_middle(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("image_delete_middle", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "image_delete_middle",
        Some(session(pid, "img-middle")),
        false,
        max_tokens,
        ws.path(),
    );
    ctx.log_path = args.server_log.as_ref().map(std::path::PathBuf::from);
    ctx.system(SYS_VISION);
    let red = data_url_png(IMG_W, IMG_H, RED);
    let green = data_url_png(IMG_W, IMG_H, GREEN);
    let blue = data_url_png(IMG_W, IMG_H, BLUE);
    let nonce = nonce(pid);
    let result = (|| -> Result<String, String> {
        ctx.send(json!([
            {"type": "text", "text": format!("History starts here [{nonce}-middle].")},
            image_part(&red, true),
            {"type": "text", "text": "First image."},
            image_part(&green, true),
            {"type": "text", "text": "Middle image."},
            image_part(&blue, true),
            {"type": "text", "text": format!("History ends here [{nonce}-middle]. Reply with OK.")},
        ]))?;
        ensure(
            remove_image(&mut ctx.history, &green),
            "第一轮的 middle 图没找到",
        )?;
        let log_mark = ctx.log_mark();
        let reply = ctx.send(json!(
            "The middle image was removed. Name the colours of the remaining images \
             in order, separated by a comma. Use one lowercase English colour word per image."
        ))?;
        let log = ctx.log_since(log_mark);
        ensure(
            has(&reply, "red"),
            format!("剩余图没答红: {:?}", reply.text()),
        )?;
        ensure(
            has(&reply, "blue"),
            format!("剩余图没答蓝: {:?}", reply.text()),
        )?;
        ensure(
            !has(&reply, "green"),
            format!("删掉的绿图又被提到: {:?}", reply.text()),
        )?;
        assert_image_delete_absorbed("middle", ctx.last(), &log, ctx.log_path.is_some(), 55.0)?;
        Ok(format!(
            "middle removed; remaining=red+blue; cached={:.1}%",
            ctx.last().cached_pct()
        ))
    })();
    Ok(report("image_delete_middle", ctx, result))
}

// ── 7. delete the only/last image => next prompt is pure text ───────────
pub(crate) fn image_delete_last_image(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("image_delete_last_image", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "image_delete_last_image",
        Some(session(pid, "img-last")),
        false,
        max_tokens,
        ws.path(),
    );
    ctx.log_path = args.server_log.as_ref().map(std::path::PathBuf::from);
    ctx.system(SYS_VISION);
    // This arm only has one image and one suffix snapshot; a long free-form
    // think can evict that snapshot and force a full recompute. Thinking is
    // orthogonal to the deletion assertion, so pin it off for determinism.
    ctx.thinking(false);
    let red = data_url_png(IMG_W, IMG_H, RED);
    let nonce = nonce(pid);
    let result = (|| -> Result<String, String> {
        ctx.send(json!([
            {"type": "text", "text": format!("History starts here [{nonce}-last].")},
            image_part(&red, true),
            {"type": "text", "text": format!("History ends here [{nonce}-last]. Reply with OK.")},
        ]))?;
        ensure(
            remove_image(&mut ctx.history, &red),
            "第一轮的 last 图没找到",
        )?;
        ensure(
            image_count(&ctx.history) == 0,
            "删掉最后一张图后历史里仍有图",
        )?;
        let log_mark = ctx.log_mark();
        let reply = ctx.send(json!(
            "The only image was removed from the prompt. Recall its colour and \
             answer with one lowercase English colour word."
        ))?;
        let log = ctx.log_since(log_mark);
        ensure(
            has(&reply, "red"),
            format!("没回忆出红色: {:?}", reply.text()),
        )?;
        assert_image_delete_absorbed("last", ctx.last(), &log, ctx.log_path.is_some(), 55.0)?;
        Ok(format!(
            "only image removed; history has no images; recalled=red; cached={:.1}%",
            ctx.last().cached_pct()
        ))
    })();
    Ok(report("image_delete_last_image", ctx, result))
}

// ── 8. delete an old image after a real tool round ──────────────────────
pub(crate) fn image_delete_with_tool_round(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("image_delete_with_tool_round", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "image_delete_with_tool_round",
        Some(session(pid, "img-tools")),
        true,
        max_tokens,
        ws.path(),
    );
    ctx.log_path = args.server_log.as_ref().map(std::path::PathBuf::from);
    ctx.system(SYS_MIXED);
    let red = data_url_png(IMG_W, IMG_H, RED);
    let nonce = nonce(pid);
    let result = (|| -> Result<String, String> {
        ctx.send(json!([
            {"type": "text", "text": format!("History starts here [{nonce}-tools].")},
            image_part(&red, true),
            {"type": "text", "text": format!(
                "This is the current screenshot. Create a file named color.txt containing \
                 the dominant colour of the image as one lowercase English word (no newline). \
                 Then answer with the colour. [{nonce}-tools]"
            )},
        ]))?;
        let first_tools = tool_names(&ctx);
        ensure(
            first_tools.iter().any(|n| n == "write"),
            format!("工具轮没有 write: {first_tools:?}"),
        )?;
        let path = ws.path().join("color.txt");
        let color = std::fs::read_to_string(&path)
            .map_err(|e| format!("color.txt: {e}"))?
            .trim()
            .to_lowercase();
        ensure(color == "red", format!("color.txt={color:?}"))?;

        ensure(remove_image(&mut ctx.history, &red), "历史里的图没找到")?;
        let log_mark = ctx.log_mark();
        let post_start = ctx.turns.len();
        let reply = ctx.send(json!(
            "The screenshot was removed from the prompt. Use the read tool or bash to read \
             color.txt and answer with the colour it contains. Do not guess."
        ))?;
        let log = ctx.log_since(log_mark);
        let post_tools: Vec<String> = ctx.turns[post_start..]
            .iter()
            .flat_map(|t| t.tools.clone())
            .collect();
        ensure(
            post_tools.iter().any(|n| n == "read" || n == "bash"),
            format!("删图后的工具轮没有 read/bash: {post_tools:?}"),
        )?;
        ensure(
            has(&reply, "red"),
            format!("最终答复没红: {:?}", reply.text()),
        )?;
        ensure(
            std::fs::read_to_string(&path).is_ok_and(|c| c.trim() == "red"),
            "color.txt 在删图后被改坏",
        )?;
        // 吸收发生在删图后的**首个**模型请求(可能是 tool_calls);
        // 后续 tool 结果会改写尾巴,最后一轮 cached 不能作为删除证据。
        let absorbed_turn = ctx
            .turns
            .get(post_start)
            .ok_or_else(|| "工具轮没有记录删图后的首个 turn".to_string())?;
        assert_image_delete_absorbed(
            "tool-round",
            absorbed_turn,
            &log,
            ctx.log_path.is_some(),
            50.0,
        )?;
        Ok(format!(
            "write before delete; read/bash after; cached={:.1}%",
            absorbed_turn.cached_pct()
        ))
    })();
    Ok(report("image_delete_with_tool_round", ctx, result))
}

// ── 10. sliding screenshot window (6 turns, keep 3, delete oldest) ───────
pub(crate) fn image_sliding_window(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("image_sliding_window", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "image_sliding_window",
        Some(session(pid, "sliding")),
        false,
        max_tokens,
        ws.path(),
    );
    ctx.log_path = args.server_log.as_ref().map(std::path::PathBuf::from);
    ctx.system(SYS_VISION);
    let colors = [RED, BLUE, GREEN, YELLOW, PURPLE, CYAN];
    let nonce = nonce(pid);
    let result = (|| -> Result<String, String> {
        let mut cached = Vec::new();
        for (k, rgb) in colors.iter().enumerate() {
            if image_count(&ctx.history) >= 3 {
                let removed = remove_oldest_image(&mut ctx.history);
                ensure(removed.is_some(), format!("turn {} 应删图但没找到", k + 1))?;
            }
            let url = data_url_png(IMG_W, IMG_H, *rgb);
            let log_mark = ctx.log_mark();
            // No client-side newline: the server normalizes multipart text parts
            // (text parts end with '\n') before rendering, so the token boundary
            // around the image stays stable when the image is removed later.
            let reply = ctx.send(json!([
                {"type": "text", "text": format!("Step {} [{nonce}]: this is the current screenshot.", k + 1)},
                image_part(&url, true),
                {"type": "text", "text": "Describe the screenshot in one short sentence."},
            ]))?;
            let log = ctx.log_since(log_mark);
            ensure(
                !reply.text().trim().is_empty(),
                format!("turn {} 回答为空", k + 1),
            )?;
            let last = ctx.last();
            if k < 3 {
                ensure(
                    last.cached_pct() == 0.0 || last.absorbed == 0,
                    format!("turn {} 还没删图却命中了删除路径", k + 1),
                )?;
            } else {
                if ctx.log_path.is_some() {
                    ensure(
                        log.contains("前缀无感删除"),
                        format!(
                            "turn {} 删图未吸收(server log);cached={:.1}% img-evict={:?}",
                            k + 1,
                            last.cached_pct(),
                            log.lines()
                                .filter(|l| l.contains("img-evict"))
                                .collect::<Vec<_>>()
                        ),
                    )?;
                }
                ensure(
                    last.cached_pct() >= 30.0,
                    format!(
                        "turn {} cached 只有 {:.1}%(删点之后可能重算)",
                        k + 1,
                        last.cached_pct()
                    ),
                )?;
            }
            cached.push(format!("{:.0}%", last.cached_pct()));
        }
        Ok(format!("cached by turn: {}", cached.join(" / ")))
    })();
    Ok(report("image_sliding_window", ctx, result))
}

// ── 真图语义门（2026-12-07）：真实照片 × OpenAI data URL × 真 HTTP ──────────
//
// 与 `vision_chat`（合成纯色）互补：这里走**真图 → 服务端 image crate 解码 →
// smart_resize/PIL bicubic → patchify** 全链，塔/位置/前缀缓存的输入与生产
// 客户端逐字节同形。素材 = 仓库 `assets/images/`（与预处理指纹门同一批文件）。
//
// 断言只认**可判定的语义**（动物/颜色/图序），不认模型散文。

/// 仓库真图 → data URL
fn asset_url(name: &str) -> Result<String, String> {
    let path = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/images"))
        .join(name);
    crate::workload::png::data_url_file(&path)
}

/// 真图 1：`bird.png`（实为企鹅照片）——「看见的是企鹅/鸟」。
pub(crate) fn real_image_animal(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("real_image_animal", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "real_image_animal",
        Some(session(pid, "realimg")),
        false,
        max_tokens,
        ws.path(),
    );
    ctx.system(SYS_VISION);
    // 真图门只要一个词:关思考(否则 256 tok 预算全花在 reasoning 上,content 为空)
    ctx.thinking(false);
    let result = (|| -> Result<String, String> {
        let url = asset_url("bird.png")?;
        let reply = ctx.send(json!([
            {"type": "text", "text": "What animal is shown in this photo? Answer with one word."},
            image_part(&url, false),
        ]))?;
        // bird.png 386×271 ⇒ grid 34×22 ⇒ 187 个图像 token；< 187 说明图没进 prompt
        ensure(
            reply.usage.prompt_tokens >= 187,
            format!(
                "图像 token 未进 prompt:prompt_tokens={}（期望 ≥187）",
                reply.usage.prompt_tokens
            ),
        )?;
        ensure(
            has(&reply, "penguin") || has(&reply, "bird"),
            format!("没认出企鹅/鸟: {:?}", reply.text()),
        )?;
        Ok(format!(
            "{:?} (prompt {} tok)",
            reply.text().trim(),
            reply.usage.prompt_tokens
        ))
    })();
    Ok(report("real_image_animal", ctx, result))
}

/// 真图 2：`flower_blue.png`（实为粉色雏菊）——真实照片里的主色。
pub(crate) fn real_image_colour(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("real_image_colour", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "real_image_colour",
        Some(session(pid, "realimgc")),
        false,
        max_tokens,
        ws.path(),
    );
    ctx.system(SYS_VISION);
    ctx.thinking(false);
    let result = (|| -> Result<String, String> {
        let url = asset_url("flower_blue.png")?;
        let reply = ctx.send(json!([
            {"type": "text", "text": "What is the dominant colour of the flowers? Answer with one lowercase English colour word."},
            image_part(&url, false),
        ]))?;
        ensure(
            has(&reply, "pink") || has(&reply, "magenta") || has(&reply, "rose"),
            format!("没认出粉色: {:?}", reply.text()),
        )?;
        Ok(reply.text().trim().to_string())
    })();
    Ok(report("real_image_colour", ctx, result))
}

/// 真图 3：两图排序（[`cat.png` = 牧羊犬, `dog.png` = 幼猫]）——
/// 「第几张是猫」必须 = 2（图像段顺序 / 多 run m-RoPE 的判据）。
pub(crate) fn real_image_order(
    client: &Client,
    args: &Args,
    pid: u32,
    max_tokens: usize,
) -> Result<ScenarioReport, String> {
    let ws = Workspace::new("real_image_order", pid, args.keep)?;
    let mut ctx = Ctx::new(
        client,
        "real_image_order",
        Some(session(pid, "realimgo")),
        false,
        max_tokens,
        ws.path(),
    );
    ctx.system(SYS_VISION);
    ctx.thinking(false);
    let result = (|| -> Result<String, String> {
        let first = asset_url("cat.png")?; // 德国牧羊犬
        let second = asset_url("dog.png")?; // 幼猫
        let reply = ctx.send(json!([
            {"type": "text", "text": "Which image contains a cat? Answer with just the number 1 or 2."},
            image_part(&first, false),
            image_part(&second, false),
        ]))?;
        ensure(
            reply.text().contains('2') && !reply.text().contains('1'),
            format!("图序错(期望 2): {:?}", reply.text()),
        )?;
        Ok(reply.text().trim().to_string())
    })();
    Ok(report("real_image_order", ctx, result))
}
