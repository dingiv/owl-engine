//! **唯一派生器**:Intent + Site + 显式低层键 + CLI `--set` → 同一份
//! [`super::OwlConfig`](派生在反序列化之前,作用在 TOML 值上)。
//!
//! 顺序(有依赖,不可乱;设计卷 §6.2):
//! 1. `[site]` 映射(路径/卡/端口);
//! 2. `[intent]` → 派生低层键(模型/目标/上下文/并发/投机/KV/KVMem/图/复用);
//! 3. 显式低层键覆盖派生值(高级覆盖;provenance 记文件);
//! 4. `context = "max"` 用内存模型求解(显式 `max_context_length` 优先;池由引擎按剩余显存自动定);
//! 5. 反序列化 + `OwlConfig::validate`(同一套语义门)。
//!
//! **来源追踪**:每个叶子键记一条 [`Origin`](缺省/文件/站点/CLI/派生规则);
//! `--print-config` / `--explain` / `/debug/config` 都读它。派生**不是黑魔法**
//! —— rule 文本必须能解释"为什么是这个值"。

use std::collections::BTreeMap;

use serde::Serialize;
use toml::Value;

use super::intent::{
    self, ContextSpec, Goal, GraphIntent, Intent, KvIntent, KvmemIntent, ReuseIntent, SpecIntent,
};
use super::memory::{self, MemoryEstimate, MemoryInputs, STABILITY_MARGIN_BYTES};

/// 逐键来源表(键 = 点路径,如 `store.prefill_chunk`)
pub type Origins = BTreeMap<String, Origin>;

/// 一个低层键的来源
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum Origin {
    /// 代码缺省(未写、也未派生)
    Default,
    /// 配置文件显式写(路径 = 实际文件)
    File(String),
    /// `[site]` 表映射
    Site(String),
    /// CLI `--set` / 旗标
    Cli,
    /// 意图派生(rule = 依据)
    Derived(String),
}

impl Origin {
    pub fn describe(&self) -> String {
        match self {
            Self::Default => "default(代码缺省)".into(),
            Self::File(p) => format!("file:{p}"),
            Self::Site(p) => format!("site:{p}"),
            Self::Cli => "cli".into(),
            Self::Derived(r) => format!("derived:{r}"),
        }
    }
}

/// 解析元数据(`--check` / `--print-config` 的 explain 面)
#[derive(Clone, Debug, Serialize)]
pub struct IntentMeta {
    pub intent: Intent,
    /// 档路径(`-p`;None = 只有位置参数)
    pub profile: Option<String>,
    /// 派生规则(点路径 → 依据)
    pub rules: BTreeMap<String, String>,
    /// 非致命告警(自动降级/余量不足/显式覆盖被夹)
    pub warnings: Vec<String>,
}

/// 一次解析的产物
#[derive(Clone, Debug)]
pub struct ResolveMeta {
    pub intent: IntentMeta,
    pub estimate: Option<MemoryEstimate>,
}

/// 解析入口:**原地**改写 TOML 值(把 intent/site 展开成低层键)。
///
/// `origins` 由 loader 预先填好显式键(文件/CLI);本函数只补充派生键。
/// 无 `[intent]` 表 ⇒ 原样返回 `Ok(None)`(旧 flavor / testdata 零变化)。
pub fn apply(value: &mut Value, origins: &mut Origins) -> Result<Option<ResolveMeta>, String> {
    // ── ① [site]:路径/卡/端口(site 层永远覆盖前层;不参与 intent 派生)──
    apply_site(value, origins)?;

    // ── ② [intent]:没有就结束(旧档逐字节不变) ──
    let Some(intent_v) = value.as_table_mut().and_then(|t| t.remove("intent")) else {
        return Ok(None);
    };
    let intent: Intent = intent_v.try_into().map_err(|e: toml::de::Error| {
        format!(
            "[intent] 非法: {e}\n可用键:{:?}(设计卷 docs/arch/配置面-体验优化-设计与施工.md §5)",
            Intent::KEYS
        )
    })?;
    if intent.concurrency == 0 {
        return Err("[intent].concurrency = 0 非法:至少 1(1 = 单会话语义)".into());
    }

    // ── ③ 注册表与模型冲突门 ──
    let model = intent::model_profile(&intent.model)?;
    check_explicit_model(value, model)?;
    let tp = value
        .get("runtime")
        .and_then(|r| r.get("tp_ordinals"))
        .is_some();
    let hw = match intent.hardware.as_deref() {
        Some(k) => intent::hardware_profile(k)?,
        None => {
            let dev = value
                .get("runtime")
                .and_then(|r| r.get("device"))
                .cloned()
                .map(|v| v.try_into::<crate::device::DeviceSpec>())
                .transpose()
                .map_err(|e| format!("[runtime].device 非法: {e}"))?
                .unwrap_or_default();
            intent::infer_hardware(&dev).ok_or_else(|| {
                format!(
                    "[intent].hardware 未写且无法从 [runtime].device 推断 —— \
                     请写 hardware = \"{}\"(可用:{:?})",
                    intent::RTX_3090TI_24G.key,
                    intent::hardware_keys()
                )
            })?
        }
    };

    // ── ④ 派生低层键(依赖顺序:model → 目标 → 并发 → 投机/KV/KVMem → 图 → 复用)──
    let mut warnings: Vec<String> = Vec::new();
    let mut b = Builder::default();
    b.set(
        "model.format",
        Value::String(format_name(model.format).into()),
        "intent.model → 模型注册表",
    );
    b.set(
        "model.quant",
        Value::String(quant_name(model.quant).into()),
        "intent.model → 模型注册表",
    );
    b.set(
        "model.head_quant",
        Value::String(head_name(model.head_quant).into()),
        "intent.model → 模型注册表",
    );

    let reuse = intent.reuse.unwrap_or(match intent.goal {
        Goal::MaxContext => ReuseIntent::Off,
        Goal::MaxSpeed => ReuseIntent::Global,
        Goal::Balanced => ReuseIntent::Session,
        Goal::LowMemory => ReuseIntent::Global,
    });
    match intent.goal {
        Goal::MaxContext => {
            b.set(
                "runtime.prefill_chunk",
                512i64.into(),
                "goal=max-context:桶上界 1024",
            );
            b.set("store.vram_budget", 0.99f64.into(), "goal=max-context:贴顶");
            b.set(
                "store.vram_activation_reserve",
                714i64.into(),
                "goal=max-context:总预留(含图/warmup/碎片)",
            );
        }
        Goal::MaxSpeed => {
            b.set(
                "runtime.prefill_chunk",
                1024i64.into(),
                "goal=max-speed:大块摊薄固定税",
            );
            b.set("store.vram_budget", 0.99f64.into(), "goal=max-speed:贴顶");
            b.set(
                "store.vram_activation_reserve",
                970i64.into(),
                "goal=max-speed:总预留(含图/warmup/碎片)",
            );
        }
        Goal::Balanced => {
            b.set("runtime.prefill_chunk", 512i64.into(), "goal=balanced");
            b.set("store.vram_budget", 0.97f64.into(), "goal=balanced");
            b.set(
                "store.vram_activation_reserve",
                970i64.into(),
                "goal=balanced:总预留",
            );
        }
        Goal::LowMemory => {
            b.set(
                "runtime.prefill_chunk",
                512i64.into(),
                "goal=low-memory:小激活面",
            );
            b.set("store.vram_budget", 0.99f64.into(), "goal=low-memory");
            b.set(
                "store.vram_activation_reserve",
                970i64.into(),
                "goal=low-memory:总预留",
            );
        }
    }

    // 并发单键：max_concurrency 唯一真源；gdn_slots / max_batch 派生。
    let mut c = intent.concurrency;
    if intent.kvmem == KvmemIntent::Overcommit {
        // 超卖档批路与选择层视图不共戴（池小于上下文，页表按行铺）。
        if c > 1 {
            warnings.push("kvmem=overcommit 与合批不共戴 ⇒ max_concurrency 压到 1".into());
        }
        c = 1;
    }
    let _ = tp;
    if c > 8 {
        warnings.push(format!(
            "concurrency={c} > 8:max_batch 派生上限为 8(Concat 8 槽),其余活跃 turn 串行 decode"
        ));
    }
    if c > 1 {
        warnings.push(format!(
            "concurrency={c}:≥2 活跃 turn 走 v2 注意力批（TP2 也走真批 AR）；\
             非超卖档池按上下文×{c} 计"
        ));
    }
    // 并发唯一真源 = `runtime.max_concurrency`；gdn_slots / max_batch 在
    // OwlConfig::bind_derived 里派生。
    b.set(
        "runtime.max_concurrency",
        (c as i64).into(),
        "intent.concurrency → 并发唯一真源",
    );

    match intent.spec {
        SpecIntent::Off => {
            b.set("spec.depth", 0i64.into(), "intent.spec = off");
        }
        SpecIntent::Dflash => {
            b.set(
                "spec.depth",
                7i64.into(),
                "intent.spec = dflash → depth 7(生产形状)",
            );
            if value
                .get("model")
                .and_then(|m| m.get("dflash2_dir"))
                .is_none()
            {
                return Err(
                    "[intent].spec = \"dflash\" 需要草稿目录 —— 在站点档写 \
                     `[site].draft_dir = \"…/Qwen3.8-27B-DFlash2-W4A16\"`(或 [model].dflash2_dir)"
                        .into(),
                );
            }
        }
    }

    match intent.kv {
        KvIntent::Fp8 => {
            b.set(
                "store.kv.kv_dtype",
                "fp8".into(),
                "intent.kv = fp8(容量 ×2;FI 读核前提)",
            );
        }
        KvIntent::F16 => {
            b.set("store.kv.kv_dtype", "f16".into(), "intent.kv = f16");
        }
    }

    let mut overcommit = intent.kvmem == KvmemIntent::Overcommit;
    match intent.kvmem {
        KvmemIntent::Off => {
            for k in ["select_decode", "select_partial", "index", "coverage_probe"] {
                b.set(
                    &format!("kvmem.{k}"),
                    false.into(),
                    "intent.kvmem = off(一个键替四键)",
                );
            }
            b.set("kvmem.pool_overcommit", false.into(), "intent.kvmem = off");
            b.set(
                "store.ram_pool_size",
                0i64.into(),
                "kvmem=off:无宿主 KV 块账房",
            );
            b.set(
                "store.disk_pool_size",
                0i64.into(),
                "kvmem=off:无磁盘 KV 块账房",
            );
        }
        KvmemIntent::Overcommit => {
            for k in ["select_decode", "select_partial", "index"] {
                b.set(
                    &format!("kvmem.{k}"),
                    true.into(),
                    "intent.kvmem = overcommit(虚拟化两扇门 + 索引)",
                );
            }
            b.set(
                "kvmem.pool_overcommit",
                true.into(),
                "intent.kvmem = overcommit",
            );
            b.set(
                "kvmem.workspace_per_req",
                1024i64.into(),
                "kvmem=overcommit:每 turn 工作集",
            );
            b.set(
                "store.ram_pool_size",
                6144i64.into(),
                "kvmem=overcommit:宿主总池(KV+快照)",
            );
        }
    }

    // 图臂(自动降级必须打印原因)
    match intent.graphs {
        GraphIntent::Off => {
            b.set(
                "cuda.graph",
                false.into(),
                "intent.graphs = off(eager 直发)",
            );
            b.set(
                "cuda.graph",
                false.into(),
                "intent.graphs = off(eager 直发)",
            );
            b.set("kernel.fi_cuda_graph", false.into(), "intent.graphs = off");
            b.set("kernel.fi_plan", "host-sync".into(), "intent.graphs = off");
            b.set("kernel.decode_arm", "owlv2".into(), "intent.graphs = off");
            b.set("kernel.verify_arm", "owlv2".into(), "intent.graphs = off");
            false
        }
        GraphIntent::Auto => {
            let fallback = if overcommit {
                Some("kvmem=overcommit 的选择层视图与 FI 图/M1 页表不共戴")
            } else if tp {
                Some("TP 档的 FI 图未审")
            } else {
                None
            };
            match fallback {
                Some(reason) => {
                    warnings.push(format!(
                        "graphs=auto 已降级为 eager/piecewise:{reason}(仍保留 decode 普通图)"
                    ));
                    b.set(
                        "cuda.graph",
                        true.into(),
                        "graphs=auto(降级:保留普通 decode 图)",
                    );
                    b.set(
                        "cuda.graph",
                        true.into(),
                        "graphs=auto(降级:保留普通 decode 图)",
                    );
                    b.set("kernel.fi_cuda_graph", false.into(), "graphs=auto 降级");
                    b.set("kernel.fi_plan", "host-sync".into(), "graphs=auto 降级");
                    b.set("kernel.decode_arm", "owlv2".into(), "graphs=auto 降级");
                    b.set(
                        "kernel.verify_arm",
                        "owlv2".into(),
                        "graphs=auto 降级:verify 回 v2",
                    );
                    false
                }
                None => {
                    b.set("cuda.graph", true.into(), "graphs=auto");
                    b.set("cuda.graph", true.into(), "graphs=auto");
                    // **单键臂**(2026-10-21):"owlv2" = 分页 owl v2 主核;prefill 桶已退役
                    b.set(
                        "kernel.decode_arm",
                        "fi".into(),
                        "graphs=auto:decode FI 单图",
                    );
                    if intent.spec == SpecIntent::Dflash {
                        b.set(
                            "kernel.verify_arm",
                            "fi".into(),
                            "graphs=auto:verify 走 FI(有投机时)",
                        );
                    } else {
                        b.set(
                            "kernel.verify_arm",
                            "owlv2".into(),
                            "graphs=auto:无投机 ⇒ verify 臂不影响,留 v2",
                        );
                    }
                    b.set(
                        "kernel.fi_cuda_graph",
                        true.into(),
                        "graphs=auto:图档瓦(plan 形状恒定)",
                    );
                    b.set("kernel.fi_plan", "baked".into(), "graphs=auto:烘 plan 进图(上界 = max_context_length) + 表由窗外 flashinfer_fi_plan_sync 刷");
                    true
                }
            }
        }
    };

    // 复用(快照/前缀缓存);虚拟化档强制前缀缓存
    let reuse = if overcommit && reuse == ReuseIntent::Off {
        warnings
            .push("kvmem=overcommit 需要 prefix_cache=true —— reuse=off 已被提升为 session".into());
        ReuseIntent::Session
    } else {
        reuse
    };
    match reuse {
        ReuseIntent::Off => {
            b.set(
                "store.prefix_cache",
                false.into(),
                "reuse=off:单会话最大上下文档",
            );
            b.set(
                "store.gdn.snap_device_slots",
                0i64.into(),
                "reuse=off:无消费方",
            );
            b.set("store.ram_pool_size", 0i64.into(), "reuse=off");
        }
        ReuseIntent::Session => {
            b.set("store.prefix_cache", true.into(), "reuse=session");
            b.set(
                "store.gdn.snap_device_slots",
                1i64.into(),
                "reuse=session:1 条边界快照",
            );
            b.set(
                "store.ram_pool_size",
                1024i64.into(),
                "reuse=session:宿主总池",
            );
        }
        ReuseIntent::Global => {
            b.set("store.prefix_cache", true.into(), "reuse=global");
            b.set(
                "store.gdn.snap_device_slots",
                4i64.into(),
                "reuse=global:4 条快照(跨会话)",
            );
            b.set(
                "store.ram_pool_size",
                7168i64.into(),
                "reuse=global:宿主总池(KV+快照)",
            );
        }
    }
    // 超卖档强制前缀缓存(否则 select_* 永远不出洞 ⇒ 池装不下就 Exhausted)
    if overcommit {
        if !get_bool(value, "store.prefix_cache").unwrap_or(false) {
            b.set(
                "store.prefix_cache",
                true.into(),
                "kvmem=overcommit:虚拟化前提",
            );
        }
        if get_usize(value, "store.gdn.snap_device_slots").unwrap_or(0) == 0 {
            b.set(
                "store.gdn.snap_device_slots",
                1i64.into(),
                "kvmem=overcommit:前缀复用需要快照",
            );
        }
    }

    // ── ⑤ 显式低层键覆盖派生值(高级覆盖;provenance 仍是文件) ──
    let explicit = std::mem::replace(value, Value::Table(Default::default()));
    let mut out = b.v;
    super::merge(&mut out, explicit);
    for (path, rule) in b.rules {
        origins.entry(path).or_insert(Origin::Derived(rule));
    }
    // `overcommit` 以最终值为准(显式 [kvmem] 覆盖可改变它)
    overcommit = get_bool(&out, "kvmem.pool_overcommit").unwrap_or(overcommit);

    // ── ⑥ context 求解(显式 max_context_length 优先;池不含在配置里) ──

    // 尾块合并 = 引擎定值 0（2026-11-16：`runtime.prefill_tail_merge` 已删）
    let (act, act_note) =
        memory::activation_for(get_usize(&out, "runtime.prefill_chunk").unwrap_or(512), 0);
    let inp = MemoryInputs {
        total_bytes: hw.total_bytes,
        vram_budget: get_f64(&out, "store.vram_budget").unwrap_or(0.97),
        reserve_bytes: (get_usize(&out, "store.vram_activation_reserve").unwrap_or(714) as u64)
            << 20,
        model,
        spec_dflash: intent.spec == SpecIntent::Dflash,
        // 内存模型只关心"每元素几字节"——直接给字节数,不再用布尔表达格式。
        kv_bytes_per_elem: match get_str(&out, "store.kv.kv_dtype").unwrap_or("f16") {
            "fp8" | "int8" => 1,
            _ => 2,
        },
        gdn_slots: get_usize(&out, "runtime.max_concurrency").unwrap_or(1),
        snap_device_slots: get_usize(&out, "store.gdn.snap_device_slots").unwrap_or(4),
        sessions: c,
        tp_world: if tp { 2 } else { 1 },
        vision: get_bool(&out, "vision.enabled").unwrap_or(false),
        activation_bytes: act,
        activation_note: act_note,
        stability_margin_bytes: STABILITY_MARGIN_BYTES,
    };
    let explicit_ctx = origins.contains_key("runtime.max_context_length");
    let want_max = matches!(intent.context, ContextSpec::Max) && !explicit_ctx;
    // TP 的 weights/KV/GDN 按卡摊(27B TP2 权重是实测;视觉塔每 rank 全量)
    let (ctx, _solve_pool) = if want_max {
        let (ctx, pool, _cap) = memory::solve_max(&inp, model.geom.max_pos, overcommit)?;
        (ctx, pool)
    } else {
        // 显式 max_context_length(文件/--set)优先于 intent.context
        let n = if explicit_ctx {
            get_usize(&out, "runtime.max_context_length").unwrap_or(0)
        } else {
            match intent.context {
                ContextSpec::Tokens(n) => n,
                ContextSpec::Max => 0,
            }
        };
        if n == 0 {
            return Err("[intent].context 解析为 0 —— 写数字或 \"max\"".into());
        }
        let pool = if overcommit {
            let (_, p, _) = memory::solve_max(&inp, model.geom.max_pos, true)?;
            p
        } else {
            // 池是全局容量:每个会话都可能吃满上下文
            n.saturating_mul(c.max(1))
        };
        (n, pool)
    };
    // 逻辑池 = 上下文 × 并发(非超卖下限);**物理池**由引擎 `[vram-gov]`
    // 按"剩余显存 − reserve − fixed"自动定,不再进配置。
    let pool = ctx.saturating_mul(if overcommit { 1 } else { c.max(1) });
    if want_max && ctx < 8_192 {
        warnings.push(format!(
            "context=max 仅解出 {ctx} tok(<8192)—— 该硬件装 27B 的余量太小;\
             请换卡/换更小模型,或用 `[intent].kvmem=\"overcommit\"` 换长上下文"
        ));
    }
    let ctx_rule = format!(
        "context={}:total {:.2}G×{:.0}% − reserve {:.2}G − fixed {:.2}G − weights {:.2}G \
         = budget {:.2}G;− 激活 {} − 稳定裕度 {:.2}G ⇒ {} tok({} 取整)",
        if want_max {
            "\"max\""
        } else if explicit_ctx {
            "显式覆盖"
        } else {
            "intent.context"
        },
        hw.total_bytes as f64 / GB,
        inp.vram_budget * 100.0,
        inp.reserve_bytes as f64 / GB,
        (memory::budget_parts(&inp).0).total() as f64 / GB,
        memory::weights_bytes(&inp) as f64 / GB,
        memory::budget_parts(&inp).2 as f64 / GB,
        act_note,
        inp.stability_margin_bytes as f64 / GB,
        ctx,
        memory::CONTEXT_ROUND_TOKENS,
    );
    if !origins.contains_key("runtime.max_context_length") {
        set_path(
            &mut out,
            "runtime.max_context_length",
            Value::Integer(ctx as i64),
        );
        origins.insert(
            "runtime.max_context_length".into(),
            Origin::Derived(ctx_rule),
        );
    }
    if tp {
        warnings.push(
            "TP 档:内存按**单卡口径**估算(TP2 实测 weights/KV;视觉塔每 rank 全量)。\
             真机以 [vram-gov] 为准"
                .into(),
        );
    }
    let est = memory::estimate(&inp, ctx, pool, !overcommit)?;
    warnings.extend(est.notes.iter().cloned());
    let estimate = Some(est);

    *value = out;
    Ok(Some(ResolveMeta {
        intent: IntentMeta {
            intent,
            profile: None,
            rules: origins
                .iter()
                .filter_map(|(k, o)| match o {
                    Origin::Derived(r) => Some((k.clone(), r.clone())),
                    _ => None,
                })
                .collect(),
            warnings,
        },
        estimate,
    }))
}

const GB: f64 = 1073741824.0;

// ============================================================================
// 派生器内部
// ============================================================================

struct Builder {
    v: Value,
    rules: BTreeMap<String, String>,
}

impl Default for Builder {
    fn default() -> Self {
        Self {
            v: Value::Table(Default::default()),
            rules: BTreeMap::new(),
        }
    }
}

impl Builder {
    fn set(&mut self, path: &str, val: Value, rule: impl Into<String>) {
        set_path(&mut self.v, path, val);
        self.rules.insert(path.to_string(), rule.into());
    }
}

/// `[site]` → 低层键(site 层覆盖前层;未知键拒)
fn apply_site(value: &mut Value, origins: &mut Origins) -> Result<(), String> {
    let Some(site_v) = value.as_table_mut().and_then(|t| t.remove("site")) else {
        return Ok(());
    };
    let site = site_v
        .as_table()
        .ok_or_else(|| format!("[site] 必须是表,得到 {}", super::toml_type_name(&site_v)))?;
    for (k, v) in site {
        let path = match k.as_str() {
            "model_dir" => "model.path",
            "draft_dir" => "spec.draft_path",
            "bind" => "server.bind",
            // 卡位单串 → `[parallel] device = [..]`(site 层只给一项)
            "device" => "parallel.device",
            other => {
                return Err(format!(
                    "[site].{other} 未登记(可用:model_dir | draft_dir | bind | device)"
                ))
            }
        };
        // `[site] device` 接受单串或数组:配置面统一是 `[parallel] device = [..]`
        // (单串 = 一项,免去站点档记两种类型)。
        let v = if path == "parallel.device" {
            match v {
                toml::Value::String(s) => toml::Value::Array(vec![toml::Value::String(s.clone())]),
                other => other.clone(),
            }
        } else {
            v.clone()
        };
        set_path(value, path, v);
        origins.insert(path.into(), Origin::Site("[site]".into()));
    }
    Ok(())
}

/// 显式 `[model]` 三键必须与 intent.model **同值**(同值 = 无害的显式复述;
/// 不同值 = 两个真源,拒)
fn check_explicit_model(v: &Value, p: &intent::ModelProfile) -> Result<(), String> {
    let Some(m) = v.get("model").and_then(|x| x.as_table()) else {
        return Ok(());
    };
    for (key, want) in [
        ("format", format_name(p.format)),
        ("quant", quant_name(p.quant)),
        ("head_quant", head_name(p.head_quant)),
    ] {
        let Some(val) = m.get(key) else { continue };
        let got = val.as_str().ok_or_else(|| {
            format!(
                "[model].{key} 必须是字符串(得到 {})",
                super::toml_type_name(val)
            )
        })?;
        if got != want {
            return Err(format!(
                "[intent].model = {:?} 派生 [model].{key} = {want:?},但显式写的是 {got:?} \
                 —— 模型档只能有一个真源(要换模型请改 intent.model)",
                p.key
            ));
        }
    }
    Ok(())
}

fn format_name(f: super::ModelFormat) -> &'static str {
    match f {
        super::ModelFormat::Safetensors => "safetensors",
        super::ModelFormat::Awq => "awq",
        super::ModelFormat::Qwen4 => "qwen4",
        super::ModelFormat::Gguf => "gguf",
    }
}

fn quant_name(q: super::QuantScheme) -> &'static str {
    match q {
        super::QuantScheme::W4a16 => "w4a16",
        super::QuantScheme::Nvfp4 => "nvfp4",
        super::QuantScheme::W4a8 => "w4a8",
        super::QuantScheme::Fp8 => "fp8",
        super::QuantScheme::Q4k => "q4k",
        super::QuantScheme::Iq4 => "iq4",
        super::QuantScheme::Iq3 => "iq3",
    }
}

fn head_name(h: super::HeadQuant) -> &'static str {
    match h {
        super::HeadQuant::Off => "off",
        super::HeadQuant::RtnInt4G32 => "rtn-int4-g32",
        super::HeadQuant::RtnInt8Row => "rtn-int8-row",
    }
}

// ── TOML 路径读写(点路径;只在派生面用) ──

pub(crate) fn get<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    let mut cur = v;
    for seg in path.split('.') {
        cur = cur.get(seg)?;
    }
    Some(cur)
}

pub(crate) fn get_usize(v: &Value, path: &str) -> Option<usize> {
    get(v, path)
        .and_then(|x| x.as_integer())
        .and_then(|n| usize::try_from(n).ok())
}

pub(crate) fn get_bool(v: &Value, path: &str) -> Option<bool> {
    get(v, path).and_then(|x| x.as_bool())
}

/// 字符串叶子(枚举型键在**派生期**只读词形;合法性仍由反序列化期拒)。
pub(crate) fn get_str<'a>(v: &'a Value, path: &str) -> Option<&'a str> {
    get(v, path).and_then(|x| x.as_str())
}

pub(crate) fn get_f64(v: &Value, path: &str) -> Option<f64> {
    get(v, path).and_then(|x| match x {
        Value::Float(f) => Some(*f),
        Value::Integer(i) => Some(*i as f64),
        _ => None,
    })
}

pub(crate) fn set_path(v: &mut Value, path: &str, val: Value) {
    let mut cur = v;
    let mut segs = path.split('.').peekable();
    while let Some(seg) = segs.next() {
        if segs.peek().is_none() {
            cur.as_table_mut()
                .expect("配置根/中间节点必须是表(内部不变量)")
                .insert(seg.into(), val);
            return;
        }
        let table = cur
            .as_table_mut()
            .expect("配置根/中间节点必须是表(内部不变量)");
        cur = table
            .entry(seg)
            .or_insert_with(|| Value::Table(Default::default()));
    }
}

// ============================================================================
// 测试(纯函数;无 GPU)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve_str(s: &str) -> (Value, Origins) {
        let mut v: Value = toml::from_str(s).expect("toml");
        let mut origins = Origins::new();
        super::apply(&mut v, &mut origins).expect("resolve");
        (v, origins)
    }

    /// 27B/3090 意图档(旧 `profiles/qwen38_27b-3090.toml` 的 `[intent]` 块;
    /// 2026-10-21 档已转全量显式,意图面留在本测试里做**派生器对照锚**)。
    const INTENT_AWQ_3090_MAX: &str = r#"
[intent]
model       = "qwen3.8-27b-awq"
hardware    = "3090ti-24g"
goal        = "max-context"
context     = "max"
concurrency = 1
spec        = "off"
kv          = "fp8"
kvmem       = "off"
graphs      = "auto"
reuse       = "off"

# 测速/恒等门口径(与仓库档一致;高级覆盖:意图档也允许写任意低层键)
[sampling]
mode = "greedy"
"#;

    /// **P0 验收**:意图派生结果 = 该意图**应当**产出的逐键值(绝对锚)。
    ///
    /// 2026-10-24 改锚:本门原先拿仓库档 `profiles/qwen38_27b-3090.toml` 当对照物,
    /// 而档面收敛后现役档 = `spec on / reuse on / max_context_length 79872`,与本夹具
    /// (`spec=off / reuse=off / context=max`)有意不同 ⇒ 对照锚会随档位漂移而假失败。
    /// 派生器的正确性只能钉在它自己的输出上,不能挂在会动的靶子上。
    #[test]
    fn profile_matches_handwritten_flavor() {
        let (p, _po) = resolve_str(INTENT_AWQ_3090_MAX);
        let c: crate::config::OwlConfig = p.try_into().expect("intent 反序列化");

        // 模型面
        assert_eq!(c.model.format, crate::config::ModelFormat::Awq);
        assert_eq!(c.model.quant, crate::config::QuantScheme::W4a16);

        // 上下文/并发/预填充
        assert_eq!(
            c.runtime.max_context_length, 143_360,
            "context=max ⇒ 合并预留后的模型上限"
        );
        assert_eq!(c.store.gdn.gdn_slots, 1, "并发唯一真源 = gdn_slots");
        assert_eq!(c.runtime.max_batch, 1);
        assert_eq!(c.runtime.prefill_chunk, 512);

        // 复用关(reuse=off ⇒ 快照/宿主/前缀缓存全零)
        assert_eq!(c.store.gdn.snap_device_slots, 0, "reuse=off ⇒ 快照池关");
        assert_eq!(c.store.ram_pool_size, 0, "reuse=off ⇒ KV 宿主层关");
        assert!(!c.store.prefix_cache, "reuse=off ⇒ 前缀缓存关");
        assert_eq!(c.store.gdn.gdn_slots, 1);
        assert_eq!(c.store.kv.kv_dtype, super::super::KvDtype::Fp8, "kv=fp8");
        assert_eq!(c.store.vram_budget, 0.99);
        assert_eq!(c.store.vram_activation_reserve, 714);

        // 投机关(spec=off)
        assert_eq!(c.spec.depth, 0, "spec=off ⇒ 深度 0");
        assert!(!c.spec.lookup, "无草稿 ⇒ lookup 不得单开(否则装配期响亮拒)");

        // KVMem 关(kvmem=off)
        assert!(!c.kvmem.select_decode && !c.kvmem.select_partial);
        assert!(!c.kvmem.index && !c.kvmem.pool_overcommit);

        // 臂:decode=FI + 图,verify=OwlV2(派生器口径;与仓库档的 fi-graph 不同形)
        assert_eq!(c.kernel.decode_arm, crate::config::DecodeArm::Fi);
        assert_eq!(c.kernel.verify_arm, crate::config::VerifyArm::OwlV2);
        assert!(c.kernel.fi_cuda_graph, "graphs=auto ⇒ 开图");
        assert!(c.kernel.fi_plan.bakes());
        assert!(c.kernel.gdn_chunked);

        // 采样档
        assert_eq!(c.sampling.mode, crate::config::SamplerMode::Greedy);
    }

    /// `--check` 的估算必须与手写档 boot 现场对齐(合并预留后 / fixed 只剩 GDN)
    #[test]
    fn profile_estimate_matches_boot_ledger() {
        let mut v: Value = toml::from_str(INTENT_AWQ_3090_MAX).expect("toml");
        let mut origins = Origins::new();
        let meta = super::apply(&mut v, &mut origins)
            .expect("resolve")
            .expect("intent");
        let e = meta.estimate.expect("estimate");
        assert_eq!(e.context_tokens, 143_360);
        assert_eq!(
            e.pool_tokens, e.context_tokens,
            "逻辑池 = 上下文(物理池自动)"
        );
        assert_eq!(e.pool_bytes, 143_360 * 32768);
        assert_eq!(
            e.fixed_bytes,
            (148 << 20) + (1 << 19),
            "fixed 只剩 GDN 真实分配"
        );
        assert!(
            (e.budget_bytes as f64 / GB - 6.26).abs() < 0.02,
            "budget={:?}",
            e.budget_bytes
        );
        assert_eq!(e.stability_margin_bytes, STABILITY_MARGIN_BYTES);
        assert!(e.slack_bytes >= 0, "导出的 128k 应有正余量:{e:?}");
    }

    /// `[site]` 映射:路径/端口/卡位;未知键拒
    #[test]
    fn site_table_maps_and_can_override() {
        let (v, origins) = resolve_str(
            r#"
[intent]
model = "qwen3.8-27b-awq"
hardware = "3090ti-24g"
goal = "max-context"
context = 8192
[site]
model_dir = "/models/27b"
bind = "127.0.0.1:8140"
device = { bdf = "42:00.0" }
"#,
        );
        assert_eq!(
            get(&v, "model.path").and_then(|x| x.as_str()),
            Some("/models/27b")
        );
        assert_eq!(
            get(&v, "server.bind").and_then(|x| x.as_str()),
            Some("127.0.0.1:8140")
        );
        assert!(matches!(origins.get("server.bind"), Some(Origin::Site(_))));
        let mut bad: Value = toml::from_str("[site]\nmodel_dirz = \"x\"\n").expect("toml");
        let e = super::apply(&mut bad, &mut Origins::new()).expect_err("未知 site 键拒");
        assert!(e.contains("model_dirz"), "{e}");
    }

    /// 显式 context + concurrency:非超卖池 = 上下文 × 并发
    #[test]
    fn explicit_context_scales_pool_by_concurrency() {
        let (v, _o) = resolve_str(
            r#"
[intent]
model = "qwen3.8-27b-awq"
hardware = "3090ti-24g"
goal = "max-context"
context = 32768
concurrency = 2
"#,
        );
        assert_eq!(get_usize(&v, "runtime.max_context_length"), Some(32_768));
        assert_eq!(get_usize(&v, "runtime.max_concurrency"), Some(2));
    }

    /// CLI `--set` 层(loader 已合并,origin=Cli)覆盖派生值
    #[test]
    fn cli_override_beats_derived() {
        let mut v: Value = toml::from_str(
            r#"
[intent]
model = "qwen3.8-27b-awq"
hardware = "3090ti-24g"
goal = "max-context"
context = "max"
"#,
        )
        .expect("toml");
        // 模拟 loader 的 --set 层:先合并,并记 Cli 来源
        let cli: Value = toml::from_str("[runtime]\nprefill_chunk = 1024\n").expect("cli");
        super::super::merge(&mut v, cli);
        let mut origins = Origins::new();
        origins.insert("runtime.prefill_chunk".into(), Origin::Cli);
        super::apply(&mut v, &mut origins).expect("resolve");
        assert_eq!(get_usize(&v, "runtime.prefill_chunk"), Some(1024));
        assert_eq!(origins.get("runtime.prefill_chunk"), Some(&Origin::Cli));
        // 激活面随之变化(1024 档),context=max 解更小。
        // 2026-11-16:尾块合并退休(=0)⇒ 激活面只按 chunk 算(旧口径 chunk+512),
        // 解出的 ctx 比旧口径更大(106,496 → 126,976)。
        assert_eq!(get_usize(&v, "runtime.max_context_length"), Some(126_976));
    }

    /// 意图与显式 [model] 冲突 = 拒(模型只能有一个真源)
    #[test]
    fn intent_model_conflicts_with_explicit_model() {
        let mut v: Value = toml::from_str(
            r#"
[intent]
model = "qwen3.8-27b-awq"
hardware = "3090ti-24g"
context = 4096
[model]
format = "safetensors"
"#,
        )
        .expect("toml");
        let e = super::apply(&mut v, &mut Origins::new()).expect_err("冲突必拒");
        assert!(e.contains("真源") && e.contains("intent.model"), "{e}");
    }

    /// graphs=auto 在 f16 池上:F1 图档可用(plan2 的形状恒定已实测)⇒ 走 FI
    #[test]
    fn graphs_auto_enables_fi_on_f16() {
        // **2026-12-03 M2 起**:f16 池不再是降级理由 —— FI 的 f16 臂走
        // `plan2`(kv_bytes=2),图档瓦的形状恒定已由 `fi_window_probe`
        // (FI_CUDA_GRAPH=1)实测。旧断言(v2/不烘图)对应的是 plan2 之前的世界。
        let (v, _o) = resolve_str(
            r#"
[intent]
model = "qwen3.8-27b-awq"
hardware = "3090ti-24g"
goal = "max-speed"
context = 8192
kv = "f16"
graphs = "auto"
"#,
        );
        assert_eq!(get_bool(&v, "kernel.fi_cuda_graph"), Some(true));
        assert_eq!(
            get(&v, "kernel.decode_arm").and_then(|x| x.as_str()),
            Some("fi")
        );
        assert_eq!(
            get(&v, "kernel.fi_plan").and_then(|x| x.as_str()),
            Some("baked")
        );
        assert!(
            get(&v, "graph.prefill_bucket").is_none(),
            "prefill 桶已退役"
        );
    }

    /// 旧档(无 intent)零变化:apply 返回 None 且不增删键
    #[test]
    fn legacy_config_is_untouched() {
        let src = "[runtime]\nmax_context_length = 4096\n[store.gdn]\ngdn_slots = 2\n";
        let mut v: Value = toml::from_str(src).expect("toml");
        let before = v.clone();
        let mut origins = Origins::new();
        assert!(super::apply(&mut v, &mut origins).expect("ok").is_none());
        assert_eq!(v, before);
        assert!(origins.is_empty());
    }

    /// 超卖档:虚拟化开关与前缀缓存被强制打开(物理池由引擎按剩余显存自动定)
    #[test]
    fn overcommit_flags_and_prefix_cache() {
        let (v, _o) = resolve_str(
            r#"
[intent]
model = "qwen3.8-27b-awq"
hardware = "3090ti-24g"
goal = "low-memory"
context = "max"
kvmem = "overcommit"
"#,
        );
        let ctx = get_usize(&v, "runtime.max_context_length").expect("ctx");
        assert_eq!(ctx, 262_144, "超卖档逻辑上下文可到模型上限");
        assert_eq!(get_bool(&v, "store.prefix_cache"), Some(true));
        assert_eq!(get_bool(&v, "kvmem.select_decode"), Some(true));
        assert_eq!(get_bool(&v, "kvmem.pool_overcommit"), Some(true));
        // 选择层档不得建 FI 桶图
        assert!(
            get(&v, "graph.prefill_bucket").is_none(),
            "prefill 桶已退役"
        );
    }
}
