# 统一验证框架

从公共仓库根目录运行。依赖见 [README](../README.md)，公共环境用 Python 3.10。运行前激活对应环境。根目录有 `.venv/bin/activate` 时 worker 会再次激活它以保留设备库设置。板上用现有虚拟环境，源码另行干净检出。无需成员个人目录。

```bash
SRSRAN_CUPY_BACKEND=numpy python -m pytest -q -ra -m 'not gpu'
python -B tools/run_tests.py --backend numpy --no-bench
python -B tools/run_tests.py --modules group3 group4 group6 group7 --backend both --no-bench
SRSRAN_CUPY_BACKEND=cupy python -m pytest -q -ra -m 'not cpu' tests/common tests/integration tools/tests
python -B tools/run_tests.py --modules group4 --backend both --no-cpp
SRSRAN_UPSTREAM_ROOT="$UPSTREAM" python -B tools/run_tests.py --modules group3 --backend both --warmup 20 --repeats 100
```

最后一行需先将 UPSTREAM 设为 release_25_10 源码根目录。按环境逐条选用命令。`--backend` 取 numpy、cupy、both（默认）。`--modules` 省略时运行所有已注册模块，按 3、4、6、7 号和所选后端启动独立 worker。公共测试、框架自测、[9 号处理器](../docs/modules/channel_processors.md)和[跨模块联调](../tests/integration)在全仓 pytest 中另跑。`--no-bench` 只做正确性，`--no-cpp` 只关闭原生对照。未指定上游目录时，基本计时不依赖编译环境。

## 怎样查失败

- 首看 `artifacts/<运行号>/report.md` 的总判定和 `summary.csv`。退出码 0 表示所选检查通过，1 表示有失败，2 表示参数错误。显式请求 CuPy 先验证 GPU 数组平方与回读，检查公共后端和模块实际导入路径。保留失败输出并继续其他模块。
- 打开 `groupN/groupN-verification.log`、收集清单和各端 JSON。单端无 C++ 的详情位于 `results.json`，多端或带 C++ 时该文件为对照摘要，详情为 `numpy.json`、`cupy.json`、`cpp.json`。`framework.json` 保存框架文件指纹。各端记录运行选项、设备、Git 提交、源码、公共依赖、向量和实际输入指纹。
- [选择规则](pytest_gate.py)先独立收集，再在 worker 内运行 pytest。与 `coverage/<目录>-<后端>.json` 逐项复核，按模块核对循环体内执行的数据。空收集、实际设备不符、用例丢失或重复、失败、跳过、预期失败均不能通过。`-m "not gpu"` 与 `-m "not cpu"` 互补，公用项参与两端。禁用外部插件自动加载。

| 模块 | 选中 NumPy / CuPy | 另核对的内部覆盖 | 计时 |
|---|---|---|---|
| group3 | 14 / 16 | 调制和解调各 25 组，按原编号、长度及误差判据 | 单端口两档 FFT 共 4 项，A/B 套件单独运行 |
| group4 | 748 / 514 | 458 DMRS、118 低 PAPR、60 Gold，检查集合及信道计数 | 9 项，PBCH、低 PAPR、Gold |
| group6 | 361 / 361 | Encoder 1020 消息、Segmenter TX/RX 各 11、Rate matcher 75 次输入、Decoder 4400 次及边界 204 次 | 6 项，编码/匹配/译码的单条与批量 |
| group7 | 10 / 10 | 9 个 unittest 方法中的 458 次循环与输入摘要，另加 1 项公共调用 | 16 项 UCI 编码与译码 |

## 计时、传输和资源

[计时器](benchmark.py)预置输入，默认预热 5 次、计时 20 次，GPU 每次调用前后同步当前流。记录整次调用的墙钟毫秒中位数及每个样本。计入函数内部的分配、拷贝和同步，外部准备、摘要计算、参考输出回传与校验在计时外。原作者独立脚本的含回传均值单列。`comparison.csv` 按用例、操作、批量、形状、类型和输入 SHA-256 配对，`speedup` 为 NumPy / CuPy。大于 1 表示 GPU 延迟较低。一次批处理视为一次调用，避免按单条重复折算。CPU 和 GPU 同机、同输入、同工作量比较，频率、负载与预热仍可影响结果。

- OFDM 的独立回环使用种子 3003、μ=1、普通 CP、3.5 GHz、时隙 0。计时解调读取官方波形 6、9，避免调制误差带入。CUDA Graph 及批量结果另见 [原套件](../bench/verify.py)。
- 序列和 UCI 使用各模块 [cases](../bench/) 的固定配置，三个模块共 29 个计时项。
- `pool_peak_bytes` 为正确性期间 CuPy MemoryHook 跟踪的池在用峰值，计时前移除钩子。`pool_after_tests`、`pool_after_bench` 是结束时点在用和预留快照，不含驱动上下文、非池分配或其他进程。CPU 留空。2 GB 为全链路常驻设计目标，单进程结果不能证明整链路符合预算。成员维护私有缓存，1 号协调生命周期。

## C++ 补充对照

上游目录只读。工具链 g++，GNU++17、O3、NDEBUG，Orin 使用 mcpu=native，x86 使用 march=native。构建缓存位于 `artifacts/.cpp`，按架构、编译器、参数、源码和适配器指纹区分。指定上游并启动已支持对照后，若构建、参考校验或输入配对失败，则不能发布三方结果。

- **序列** 仅对照 4 项 Gold、4 项低 PAPR 和 1 项 PBCH 生成并映射。
- **OFDM** 调用官方时隙调制、解调、generic DFT 和资源栅格实现。调制输入按 cbf16 精度就近舍入，再以 complex64 交换。C++ 内部资源栅格使用 cbf16，Python 使用 complex64。C++ 计时前检查输出长度，最大绝对误差上限为参考峰值的 1/4096（调制）或 1/128（解调输出有 cbf16 量化），下限 1e-6。此处仅检查计时的有效性，原项目验收阈值保持不变。
- **UCI** A=11 直接调用官方短块编码器。A=20、360、1013 的发送由 1 号用官方 CRC、Polar 分配、编码和速率匹配组件组合，包含分段和填充。接收直接调用官方 UCI 译码器。检查编码或译码结果逐比特一致，译码还检查有效标志。C++ 单线程依次处理完整批次，Python 使用原批量接口。
- **计时边界** 第一个 Python 后端在计时外保存本次实际输入和参考输出，C++ 读取相同的二进制数据。首次调用的结果由 Python 先核验，成功后才通知同一个 C++ 进程预热和计时。临时数据在本组结束后清理。C++ 使用 `std::chrono::steady_clock`，不计入构建、进程启动、文件读写、工厂或对象初始化、外部缓冲区准备和校验。计时保留各自接口内部的分配开销。三方比较反映这些调用方式下的延迟，不能独立归因于语言或硬件。

## 数据复核和新模块注册

[注册表](registry.py)隔离目录，`tests/vectors/<测试目录>.json` 记录原路径、目标、字节数与原始 SHA-256。按目录闭集核对，无网络也可运行。3 号沿用仓库原始文件。其余模块可在配齐相同版本数据后于独立检出重建，使用事先准备的路径变量。VECTORS 是完整外层包，SOURCE_ZIP 是同版源码压缩包。UPSTREAM 为解压后的同版源码目录。下载链接、原文件与重建结果的对应关系见[数据来源](../docs/vectors.md)。提取器只用于复核，外层文件校验与内层文件校验分别记录。先检查 `artifacts/rebuild` 目标为空。

```bash
python tools/vectors/sequences/extract_dmrs_vectors.py --archive "$VECTORS" --source-archive "$SOURCE_ZIP"
python tools/vectors/sequences/extract_official_vectors.py --archive "$VECTORS" --source-archive "$SOURCE_ZIP"
python tools/vectors/channel_coding/import_upstream_vectors.py "$UPSTREAM" "$VECTORS"
mkdir -p artifacts/rebuild/channel_coding
python tools/vectors/channel_coding/generate_polar_reference.py "$UPSTREAM"
```

新模块按[交付规范](../docs/srsran-cupy项目结构与交付规范-v0.7.md)创建公共包、独立参考、向量清单和模块文档。在 registry 中登记包名、测试目录、向量根和操作数，补 `adapters/<目录>.py` 的 check、`bench/<目录>/cases.py` 的 workloads、两端覆盖清单及框架测试。`python -m pytest -q tools/tests` 复核失败路径。新增 C++ 适配另议。原始记录由 1 号按成员隔离、检查链接和 SHA-256 后归档。
