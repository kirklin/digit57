import assert from "node:assert/strict"
import test from "node:test"

import { percent } from "./percent.ts"

test("a chance is never rounded up to certainty", () => {
  assert.deepEqual([0, 0.0123, 0.9994, 0.9996, 1].map(percent), ["0.0", "1.2", "99.9", ">99.9", ">99.9"])
})
