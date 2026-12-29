/** x and y, in units of the side of the writing area. */
export type Point = [number, number]
export type Stroke = Point[]

/** Points closer to each other than this add nothing but work. */
const STEP = 0.004

export function extend(stroke: Stroke, points: Point[]): Stroke {
  const longer = [...stroke]
  for (const point of points) {
    const last = longer.at(-1)
    if (!last || Math.hypot(point[0] - last[0], point[1] - last[1]) >= STEP) longer.push(point)
  }
  return longer
}

/** An SVG path on a canvas of this size, rounded by a curve from middle to middle of the points. */
export function toPath(stroke: Stroke, size: number): string {
  const at = ([x, y]: Point) => `${(x * size).toFixed(1)} ${(y * size).toFixed(1)}`
  const [first, ...rest] = stroke
  if (!first) return ""
  let path = `M${at(first)}`
  rest.slice(0, -1).forEach((point, i) => {
    const next = rest[i + 1]!
    path += `Q${at(point)} ${at([(point[0] + next[0]) / 2, (point[1] + next[1]) / 2])}`
  })
  // A stroke of a single point still needs a line for its round ends to show.
  return `${path}L${at(rest.at(-1) ?? first)}`
}

/** All the strokes as pairs of numbers, with a pair of NaN between two strokes. */
export function flatten(strokes: Stroke[]): Float32Array {
  return new Float32Array(strokes.flatMap((stroke) => [...stroke, [NaN, NaN]]).flat())
}
