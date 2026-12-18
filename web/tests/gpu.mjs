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
    async function post(path, body) {
      const response = await fetch('/api/' + path, {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
      })
      if (!response.ok) throw Error(path + ' ' + response.status)
      return response.json()
    }
    for (const {moves, rank, actions} of references) {
      const human = moves.length % 2 ? 'B' : 'W'
      const root = await post('open', {version: 'scratch-93756-v1', human, seed: 0, style: 'eight', moves, rank, resigned: false})
      const {logits} = await call(root)
      async function search(actions) {
        const leaves = await post('search', {session: root.session, ply: root.ply, color: root.frame.turn, actions})
        return (await call({leaves})).leads
      }
      outputs.push({input: root.input, logits, scores: await search(actions), five: await search(actions.slice(0, 5)), pass: await search([361])})
    }
    gpu.terminate()
    return {renderer, outputs}
  }, {workerUrl, references: oracle.references})
  let worst = 0
  let leadError = 0
  for (const [i, {logits, actions, leads, passLead}] of oracle.references.entries()) {
    const {logits: actual, scores, five, pass} = answers.outputs[i]
    assert.deepEqual(answers.outputs[i].input, oracle.references[i].inputs)
    assert.equal(actual.length, 362)
    for (const [j, expected] of logits.entries()) {
      if (expected === null) assert.equal(actual[j], -Infinity)
      else worst = Math.max(worst, Math.abs(actual[j] - expected))
    }
    assert.equal(actual.indexOf(Math.max(...actual)), logits.indexOf(Math.max(...logits.filter(x => x !== null))))
    assert.deepEqual(actual.map((_, i) => i).sort((a, b) => actual[b] - actual[a]).slice(0, 8), actions)
    for (const [expected, values] of [[leads, scores], [leads.slice(0, 5), five], [[passLead], pass]]) {
      assert.equal(values.length, expected.length)
      leadError = Math.max(leadError, ...values.map((x, j) => Math.abs(x - expected[j])))
    }
  }
  console.log('CUDA', oracle.device, 'WebGL', answers.renderer, 'max logit difference', worst, 'max lead difference', leadError)
  assert.ok(worst < 0.001)
  assert.ok(leadError < 0.001)
}
