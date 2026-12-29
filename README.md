# Digit57

A 57-byte model that recognizes handwritten digits, in Rust and in the browser.

[简体中文](README.zh-CN.md)

## Features

- 94.08% accuracy on the 10,000 test images of MNIST
- A classifier in Rust without dependencies
- A search that finds the 57 bytes from the training images
- A page that recognizes digits while you write them, through WebAssembly

## Getting started

Unpack the four files of MNIST into `data/`, then search for weights, with a seed at the end:

```bash
cargo run --release --bin search -- data/train-images-idx3-ubyte data/train-labels-idx1-ubyte 1
```

Measure their accuracy:

```bash
cargo run --release -- data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte 'GGG4:chE-9Umra./_Jh&J^LLSxqdf]sgk|#pEfO;0zES3G)R.Tl]HougP'
```

Open the page, which needs Node.js 24, pnpm and the Rust target `wasm32-wasip1`:

```bash
cd web && pnpm install && pnpm dev
```

`pnpm build` writes static files to `web/dist/client`.
