//! 真机 Qwen4 TP bank 字节门（纯 host，不开 GPU）。
//!
//! 批量装载口把 256 个 expert 映射成 `NativeCopy`；这里拿官方 33-shard
//! 检查点逐字节验证 **gate 行窗口** 与 **down 列窗口** 的源偏移/行距，
//! 避免“性能优化把 down 的行列顺序写反”这类静默错值。
//!
//! ```text
//! OWL_QWEN4_FP8=<官方目录> cargo test -p owl-models --test qwen4_bank_shard_check
//! ```

use owl_models::formats::qwen4::Qwen4Cfg;
use owl_models::formats::qwen4::bank::Qwen4BankSource;
use owl_models::formats::safetensors::SafeTensorsSource;
use owl_models::module::WeightSource;

const H: usize = 2048;
const I_FULL: usize = 512;
const I_LOCAL: usize = 256;
const E: usize = 256;
const LAYER: usize = 3;

#[test]
fn official_tp_bank_windows_match_source_bytes() {
    let Some(dir) = std::env::var_os("OWL_QWEN4_FP8") else {
        eprintln!("skip: OWL_QWEN4_FP8 未设");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let cfg = Qwen4Cfg::from_path(&dir.join("config.json")).expect("config");
    assert_eq!(cfg.text.moe.num_experts, E);
    assert_eq!(cfg.text.moe.intermediate_size, I_FULL);
    for slice in 0..2usize {
        let bank = Qwen4BankSource::new_sharded(
            SafeTensorsSource::open_dir_allow_metadata(&dir).expect("官方源"),
            "model.language_model",
            cfg.text.num_hidden_layers,
            H,
            I_LOCAL,
            I_FULL,
            E,
            128,
            slice,
            2,
        )
        .expect("TP bank");
        let inner = bank.inner();

        // down: [E,H,I_full] → [E,H,I_local] 列窗口
        let dkey = format!("model.language_model.layers.{LAYER}.mlp.experts.down_proj.weight");
        let dtotal = E * H * I_LOCAL;
        let mut got = vec![0u8; dtotal];
        bank.copy_native_into(&dkey, 0, dtotal, &mut got)
            .expect("批量 down")
            .expect("down 支持");
        for e in [0usize, 127, 255] {
            let part =
                format!("model.language_model.layers.{LAYER}.mlp.experts.{e}.down_proj.weight");
            for r in [0usize, 1, 1024, H - 1] {
                let mut want = [0u8; I_LOCAL];
                inner
                    .copy_native_into(&part, r * I_FULL + slice * I_LOCAL, I_LOCAL, &mut want)
                    .expect("源 down")
                    .expect("down 字节");
                let off = (e * H + r) * I_LOCAL;
                assert_eq!(
                    &got[off..off + I_LOCAL],
                    &want,
                    "down e={e} r={r} slice={slice}"
                );
            }
        }

        // gate: [E,I_full,H] → [E,I_local,H] 连续行窗口
        let gkey = format!("model.language_model.layers.{LAYER}.mlp.experts.gate_proj.weight");
        let gtotal = E * I_LOCAL * H;
        let mut got = vec![0u8; gtotal];
        bank.copy_native_into(&gkey, 0, gtotal, &mut got)
            .expect("批量 gate")
            .expect("gate 支持");
        for e in [0usize, 127, 255] {
            let part =
                format!("model.language_model.layers.{LAYER}.mlp.experts.{e}.gate_proj.weight");
            let mut want = vec![0u8; I_LOCAL * H];
            inner
                .copy_native_into(&part, slice * I_LOCAL * H, I_LOCAL * H, &mut want)
                .expect("源 gate")
                .expect("gate 字节");
            let off = e * I_LOCAL * H;
            assert_eq!(
                &got[off..off + I_LOCAL * H],
                &want[..],
                "gate e={e} slice={slice}"
            );
        }

        // down scale: [H/128,I_full/128] → [H/128,I_local/128] 列窗口
        let skey =
            format!("model.language_model.layers.{LAYER}.mlp.experts.down_proj.weight_scale_inv");
        let srows = H / 128;
        let scols = I_LOCAL / 128;
        let stotal = E * srows * scols;
        let mut got = vec![0u8; stotal * 4];
        bank.copy_native_into(&skey, 0, stotal, &mut got)
            .expect("批量 down scale")
            .expect("scale 支持");
        for e in [0usize, 255] {
            let part = format!(
                "model.language_model.layers.{LAYER}.mlp.experts.{e}.down_proj.weight_scale_inv"
            );
            for r in [0usize, srows - 1] {
                let mut want = [0u8; 4];
                let src = r * (I_FULL / 128) + slice * scols;
                inner
                    .copy_native_into(&part, src, 1, &mut want)
                    .expect("源 scale")
                    .expect("scale 字节");
                let off = (e * srows + r) * scols * 4;
                assert_eq!(
                    &got[off..off + 4],
                    &want,
                    "down scale e={e} r={r} slice={slice}"
                );
            }
        }
    }
    println!("[qwen4-bank] TP gate/down/scale 源字节门通过");
}
