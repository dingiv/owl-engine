//! 字节序 / 哈希的单一实现（全 crate 共用）。

/// f32 切片按 little-endian 展成字节（H2D 表常见形态）。
pub(crate) fn f32b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// u32 切片按 little-endian 展成字节。
pub(crate) fn u32b(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// FNV-1a 64 位指纹（探针 / 草稿 KV 链校验共用）。
pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x1_0000_01b3);
    }
    h
}
