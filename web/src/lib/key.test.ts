import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import test from "node:test"

import { KEY } from "./key.ts"

test("the key is the one that was compiled", () => {
  const rust = readFileSync(new URL("../../../src/classifier.rs", import.meta.url), "utf8")
  assert.equal(KEY.length, 57)
  assert.equal(/FOUND_KEY: .*?=\s*b"(.*?)";/s.exec(rust)?.[1], KEY)
})
