import type { Point, Stroke } from "./strokes.ts"

/** A handwritten 5: a few points on each stroke, joined by a curve through all of them. */
const STROKES: Stroke[] = [
  [[0.41, 0.24], [0.385, 0.35], [0.365, 0.465], [0.45, 0.425], [0.555, 0.445], [0.625, 0.535], [0.61, 0.665], [0.52, 0.755], [0.405, 0.76], [0.325, 0.7]],
  [[0.41, 0.24], [0.52, 0.235], [0.67, 0.215]],
]
const STEPS = 12

/** Catmull-Rom: at `t` between the points `b` and `c`. */
function between(a: Point, b: Point, c: Point, d: Point, t: number): Point {
  const along = (i: 0 | 1) =>
    b[i] + (t / 2) * (c[i] - a[i] + t * (2 * a[i] - 5 * b[i] + 4 * c[i] - d[i] + t * (3 * (b[i] - c[i]) + d[i] - a[i])))
  return [along(0), along(1)]
}

const curves = STROKES.map((points) =>
  points.slice(1).reduce<Stroke>((curve, to, i) => {
    const from = points[i]!
    for (let step = 1; step <= STEPS; step++) {
      curve.push(between(points[i - 1] ?? from, from, to, points[i + 2] ?? to, step / STEPS))
    }
    return curve
  }, [points[0]!])
)
const total = curves.reduce((sum, curve) => sum + curve.length, 0)

/** The sample as far as it is written at `progress`, from 0 to 1. */
export function sample(progress: number): Stroke[] {
  let left = Math.round(total * progress)
  return curves.flatMap((curve) => {
    const part = curve.slice(0, Math.max(left, 0))
    left -= curve.length
    return part.length > 0 ? [part] : []
  })
}
