# Digit57

仅有 57 个字节的手写数字识别模型，可在 Rust 和浏览器中运行。

[English](README.md)

## 特性

- 在 MNIST 的 1 万张测试图像上准确率为 94.08%
- 用 Rust 实现分类器，无依赖
- 从训练图像中搜索出这 57 个字节
- 网页通过 WebAssembly 实时识别手写数字

## 快速开始

将 MNIST 的四个文件解压到 `data/`，然后搜索权重，最后一个参数是随机种子：

```bash
cargo run --release --bin search -- data/train-images-idx3-ubyte data/train-labels-idx1-ubyte 1
```

测试准确率：

```bash
cargo run --release -- data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte 'GGG4:chE-9Umra./_Jh&J^LLSxqdf]sgk|#pEfO;0zES3G)R.Tl]HougP'
```

打开网页，需要 Node.js 24、pnpm 和 Rust 编译目标 `wasm32-wasip1`：

```bash
cd web && pnpm install && pnpm dev
```

`pnpm build` 将静态文件输出到 `web/dist/client`。
