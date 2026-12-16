# 6号 LDPC 信道编码

负责人：6号 · 关联 [Issue #8](https://github.com/Triwalt/srsran-cupy/issues/8)

对应上游：srsRAN Project `release_25_10`（`d2f4b70`）

上游输入：7号公共 CRC、待定 2号软解调 LLR、9号信道链配置

下游输出：2号扰码/调制及 9号 PDSCH/PUSCH 链

## 范围

`srsran_cupy.channel_coding.ldpc` 实现 BG1/BG2 LDPC 编码、TX/RX 码块分段、
速率匹配/反匹配、layered min-sum 译码和批量译码。NumPy 与 CuPy 具有相同
公共入口；通过 `SRSRAN_CUPY_BACKEND=numpy|cupy` 在导入前选择。

公共比特为逐位 `uint8`，CRC 和 filler 语义为：普通 bit=0/1，filler=254。
公共 LLR 为 `int8`，正值倾向 bit 0，负值倾向 bit 1，0 未知，有限范围
`[-120,120]`，`±127` 表示固定 bit；内部可用更宽整数计算。

## 公共入口

```python
from srsran_cupy.channel_coding import ldpc

ldpc.segment_tx(transport_block, config)
ldpc.segment_rx(codeword_llrs, tbs, config)
ldpc.encode(codeblock_bits, config)
ldpc.rate_match(encoded_bits, metadata)
ldpc.rate_dematch(rate_matched_llrs, metadata, new_data=True)
ldpc.decode(codeword_llrs, config)
ldpc.decode_batch(codeword_llrs, config)
```

配置和返回类型由 `ldpc` 导出：`SegmenterConfig`、`EncoderConfig`、
`DecoderConfig`、`CodeBlockMetadata`、`SegmentationResult`、
`RateMatchedCodeBlock`、`DematchedCodeBlock` 和 `DecodeResult`。

| 入口 | 输入 | 输出 |
|---|---|---|
| `segment_tx` | TB 逐位 uint8、分段配置 | CB 数组（含 TB/CB CRC 和 filler）及元数据 |
| `segment_rx` | CW LLR 向量、TBS、分段配置 | RX CB 视图及元数据 |
| `encode` | K×Zc 比特、BG/Zc/Nref | 去除前 2×Zc 打孔位后的完整码块 |
| `rate_match` | 完整码块、RV/Qm/Nref/filler 元数据 | E 比特 |
| `rate_dematch` | E 个 int8 LLR、`new_data` | 完整长度 int8 LLR |
| `decode` | 缩短码块 LLR、BG/Zc/filler/迭代配置 | 硬比特、成功、收敛、迭代次数 |
| `decode_batch` | `[B,L]` 等长 LLR | 每个 CB 的 `DecodeResult` |

## 后端、内存与缓存

- 公共入口由 `srsran_cupy.common.backend` 选库，模块不读取私有后端环境变量。
- NumPy 后端可在未安装 CuPy 的 Python 3.10 CPU 环境导入和运行。
- 显式请求 CuPy 失败时在公共后端入口报错，不回退到 NumPy。
- GPU 数组保留在设备上；输入可以是主机数组或所选后端的数组。
- TB/CB CRC 调用 7号 `crc_bits`；本模块不复制生产 CRC。
- 静态基图、shift 和节点索引按 BG/Zc 私有缓存；未验证多设备并发。
- 同一速率匹配块及 HARQ 重传的有限 LLR 使用 `int32` 合并后统一饱和到
  `[-120,120]`；±127 固定标记单独保留，filler 始终输出 +127。
- CuPy 的批量译码使用单个融合核完成全部层迭代与收敛检查；编码尾部校验行
  批量计算，避免按校验行逐次发射小算子。
- HARQ 重传通过 `new_data=False` 对同一元数据键的私有缓冲做饱和合并；
  `clear_cache()` 释放该状态，不清理公共 CUDA 内存池。

## 独立参考与测试

- `tests/ldpc/test_official_vectors.py`：Encoder 102 组、Segmenter 11 组、
  Rate matcher 25 组、Decoder 102 组及全零/近零 102 组；保留逐比特断言。
- `tests/ldpc/test_public.py`：公共入口/后端类型、独立 `H·cᵀ=0`、经 7号公共
  CRC 的无噪声闭环、同传输与 HARQ LLR 合并、早停最小迭代约束和全零 LLR
  失败语义；另覆盖 ±120 有限饱和、多圈混合正负合并、±127 固定标记和 filler。
- 官方 `.dat`、参数头和哈希清单只在测试中读取，运行时不依赖向量文件。

```bash
SRSRAN_CUPY_BACKEND=numpy python -B -m pytest -q -ra -m 'not gpu' tests/ldpc
SRSRAN_CUPY_BACKEND=cupy python -B -m pytest -q -ra -m 'not cpu' tests/ldpc
python -B tools/run_tests.py --modules group6 --backend both --no-cpp
```

## 来源复现

```bash
python tools/vectors/ldpc/extract_lifting_tables.py "$UPSTREAM/lib/phy/upper/channel_coding/ldpc/ldpc_luts_impl.cpp"
python tools/vectors/ldpc/build_vector_manifest.py
```

来源、哈希和许可见 `docs/modules/ldpc/NOTICE.md`。9号当前的内部 LDPC 使用
`release_24_10` 表及 `0.75` 归一化；切换到本模块 `release_25_10` 和 `0.8`
前需单独做链路回归。
