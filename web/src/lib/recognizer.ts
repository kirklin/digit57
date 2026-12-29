import { flatten, type Stroke } from "./strokes.ts"

export const SIDE = 28
const DIGITS = 10
const FEATURES = 57

export interface Result {
  digit: number
  /** Of all ten digits, adding up to 1. */
  chances: number[]
  /** What the classifier sees: 28 x 28 bytes, 255 for full ink. */
  image: Uint8Array
  /** How much each of the 57 bytes speaks for the digit, or against it when negative. */
  evidence: number[]
}

export type Recognize = (strokes: Stroke[]) => Result

interface Exports {
  memory: WebAssembly.Memory
  _initialize(): void
  points(count: number): number
  recognize(): number
}

/** The standard library of Rust imports these, but nothing here calls them except a panic. */
export const imports = {
  wasi_snapshot_preview1: new Proxy({}, {
    get: (_, name) => () => {
      throw new Error(`The recognizer stopped at ${String(name)}`)
    },
  }),
}

export function connect(instance: WebAssembly.Instance): Recognize {
  const wasm = instance.exports as unknown as Exports
  wasm._initialize()
  return (strokes) => {
    const points = flatten(strokes)
    const input = wasm.points(points.length / 2)
    // The memory may have grown, so its buffer has to be read again after each call.
    new Float32Array(wasm.memory.buffer, input, points.length).set(points)
    const output = wasm.recognize()
    const image = new Uint8Array(wasm.memory.buffer, output, SIDE * SIDE).slice()
    const numbers = [...new Float32Array(wasm.memory.buffer, output + SIDE * SIDE, DIGITS + FEATURES)]
    const chances = numbers.slice(0, DIGITS)
    return { digit: chances.indexOf(Math.max(...chances)), chances, image, evidence: numbers.slice(DIGITS) }
  }
}
