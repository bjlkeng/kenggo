import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'

export async function checkGpu(page) {
  const oracle = JSON.parse(await readFile(new URL('../../.cache/play/oracle.json', import.meta.url)))
  const workerUrl = page.workers().find(w => w.url().includes('policy.worker')).url()
  const answers = await page.evaluate(async ({workerUrl, references}) => {
    const gpu = new Worker(workerUrl)
    function call(data) {
      return new Promise((resolve, reject) => {
        const timeout = setTimeout(() => reject(Error('GPU timeout')), 60000)
        gpu.onerror = e => reject(Error(e.message))
        gpu.onmessage = ({data}) => {
          clearTimeout(timeout)
          if (data.error) reject(Error(data.error))
          else resolve(data)
        }
        gpu.postMessage(data)
      })
    }
    const {renderer} = await call({})
    const outputs = []
    for (const {moves, rank} of references) {
      const response = await fetch('/api/open', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({version: 'scratch-93756-v1', human: 'B', seed: 0, style: 'top', moves, rank, resigned: false})
      })
      const {logits} = await call(await response.json())
      outputs.push(logits)
    }
    gpu.terminate()
    return {renderer, outputs}
  }, {workerUrl, references: oracle.references})
  let worst = 0
  for (const [i, {logits}] of oracle.references.entries()) {
    const actual = answers.outputs[i]
    assert.equal(actual.length, 362)
    for (const [j, expected] of logits.entries()) {
      if (expected === null) assert.equal(actual[j], -Infinity)
      else worst = Math.max(worst, Math.abs(actual[j] - expected))
    }
    assert.equal(actual.indexOf(Math.max(...actual)), logits.indexOf(Math.max(...logits.filter(x => x !== null))))
  }
  console.log('CUDA', oracle.device, 'WebGL', answers.renderer, 'max logit difference', worst)
  assert.ok(worst < 0.001)
}
