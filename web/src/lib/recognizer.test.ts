import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import test from "node:test"

import { connect, imports } from "./recognizer.ts"
import { sample } from "./sample.ts"
import { extend, flatten, toPath, type Stroke } from "./strokes.ts"

const module = new WebAssembly.Module(readFileSync(new URL("../assets/digit57.wasm", import.meta.url)))
const recognize = connect(new WebAssembly.Instance(module, imports))

const seven: Stroke[] = [[[0.3, 0.22], [0.7, 0.22], [0.45, 0.8]]]
const four: Stroke[] = [[[0.35, 0.2], [0.3, 0.55], [0.7, 0.55]], [[0.62, 0.2], [0.58, 0.85]]]

test("recognizes strokes", () => {
  assert.equal(recognize(seven).digit, 7)
  assert.equal(recognize(four).digit, 4)
})

test("chances add up to 1", () => {
  const { digit, chances } = recognize(four)
  assert.equal(chances.length, 10)
  assert.ok(Math.abs(chances.reduce((a, b) => a + b) - 1) < 1e-5)
  assert.equal(chances[digit], Math.max(...chances))
})

test("evidence adds up to the lead over the average digit", () => {
  const { digit, chances, evidence } = recognize(four)
  assert.equal(evidence.length, 57)
  // The chances are a softmax, so their logarithms differ from the scores by a constant.
  const logs = chances.map(Math.log)
  const lead = logs[digit]! - logs.reduce((a, b) => a + b) / 10
  assert.ok(Math.abs(evidence.reduce((a, b) => a + b) - lead) < 1e-3)
})

test("the sample is written little by little and reads as a 5", () => {
  assert.deepEqual(sample(0), [])
  assert.equal(sample(0.5).length, 1)
  assert.equal(sample(1).length, 2)
  const { digit, chances } = recognize(sample(1))
  assert.equal(digit, 5)
  assert.ok(chances[5]! > 0.9)
})

test("a result survives the next one", () => {
  const first = recognize(seven)
  const copy = first.image.slice()
  recognize(four)
  assert.deepEqual(first.image, copy)
})

test("takes a lot of points", () => {
  const circle: Stroke = Array.from({ length: 20_000 }, (_, i) => [0.5 + 0.2 * Math.cos(i / 3183), 0.5 + 0.3 * Math.sin(i / 3183)])
  assert.equal(recognize([circle]).digit, 0)
})

test("strokes are kept apart", () => {
  assert.deepEqual([...flatten([[[1, 2]], [[3, 4]]])], [1, 2, NaN, NaN, 3, 4, NaN, NaN])
})

test("points on the same spot are dropped", () => {
  assert.deepEqual(extend([[0.5, 0.5]], [[0.501, 0.5], [0.6, 0.5]]), [[0.5, 0.5], [0.6, 0.5]])
})

test("a dot is a path too", () => {
  assert.equal(toPath([[0.5, 0.5]], 100), "M50.0 50.0L50.0 50.0")
  assert.equal(toPath([[0, 0], [0.5, 0], [0.5, 0.5]], 100), "M0.0 0.0Q50.0 0.0 50.0 25.0L50.0 50.0")
})
