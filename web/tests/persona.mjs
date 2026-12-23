import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {chromium} from 'playwright'
import {checkGpu} from './gpu.mjs'

const references = JSON.parse(await readFile(process.env.ORACLE))
const url = process.env.URL
const browser = await chromium.launch({
  channel: 'chromium', executablePath: process.env.CHROME,
  args: ['--enable-gpu', '--disable-software-rasterizer', '--enable-features=Vulkan',
    '--use-angle=vulkan', '--disable-vulkan-surface', '--ignore-gpu-blocklist'],
})
try {
  const page = await browser.newPage({viewport: {width: 1400, height: 900}})
  const errors = []
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', request => {
    const target = new URL(request.url())
    if (!['blob:', 'data:'].includes(target.protocol) && target.origin !== new URL(url).origin) {
      errors.push(target.origin)
    }
  })
  await page.addInitScript(() => {
    window.Worker = class extends Worker {
      postMessage(request, ...args) {
        if (request.assets) window.modelWorker = this
        super.postMessage(request, ...args)
      }
    }
  })
  await page.goto(url)
  await page.locator('.device.ready').waitFor()
  await checkGpu(page)
  const outputs = await page.evaluate(async refs => {
    const worker = window.modelWorker
    let n = -500
    function call(data) {
      return new Promise((resolve, reject) => {
        const id = n--
        const timeout = setTimeout(() => reject(Error('GPU timeout')), 60000)
        function receive({data}) {
          if (data.id !== id) return
          worker.removeEventListener('message', receive)
          clearTimeout(timeout)
          if (data.error) reject(Error(data.error))
          else resolve(data)
        }
        worker.addEventListener('message', receive)
        worker.postMessage({...data, id})
      })
    }
    const results = []
    for (const {moves, rank, actions, persona} of refs) {
      const human = moves.length % 2 ? 'B' : 'W'
      const game = {version: 'scratch-93756-v1', human, seed: 0, style: 'eight', moves, rank, resigned: false, persona}
      const {logits} = await call({game})
      const {leads} = await call({game, actions})
      results.push({logits, leads})
    }
    return results
  }, references)
  let worst = 0, leadError = 0
  for (const [i, ref] of references.entries()) {
    const {logits, leads} = outputs[i]
    assert.equal(logits.length, 362)
    assert.equal(leads.length, ref.leads.length)
    for (const [j, expected] of ref.logits.entries()) {
      if (expected === null) assert.equal(logits[j], -Infinity)
      else worst = Math.max(worst, Math.abs(logits[j] - expected))
    }
    leadError = Math.max(leadError, ...leads.map((v, j) => Math.abs(v - ref.leads[j])))
  }
  assert.ok(worst < .001 && leadError < .001, JSON.stringify({worst, leadError}))
  assert.notDeepEqual(outputs[1].logits, outputs[2].logits)
  console.log(references.length, 'profiles × positions', {worst, leadError})
  const button = name => page.getByRole('button', {name, exact: true})
  const wait = async n => {
    await page.waitForFunction(n => document.querySelectorAll('.moves button').length === n, n)
    await page.getByRole('heading', {name: 'Your turn'}).waitFor()
    await page.locator('.actions button.primary:enabled').waitFor()
    assert.match(await page.locator('.match-info').innerText(), /Profile J/)
  }
  for (let i = 1; i <= 12; i++) {
    await page.selectOption('#rank', i + 'k')
    assert.equal(await page.locator('#profile option').count(), 12)
  }
  await page.selectOption('#profile', 'J')
  await button('Start game').click()
  await wait(0)
  await button('Pass').click()
  await wait(2)
  await page.reload()
  await wait(2)
  await button('Undo').click()
  await wait(0)
  await button('Resign').click()
  await page.getByRole('dialog').getByText(/unrated/).waitFor()
  await button('Resign game').click()
  await page.getByText('White wins by resignation').waitFor()
  assert.equal(await button('Use game for rank').count(), 0)
  assert.equal(await button('Remove from rank').count(), 0)
  const received = page.waitForEvent('download')
  await button('SGF').click()
  const sgf = await readFile(await (await received).path(), 'utf8')
  const envelope = JSON.parse(Buffer.from(sgf.match(/KGM\[([^\]]+)\]/)[1], 'base64').toString())
  assert.equal(envelope.metadata.persona, references[2].persona)
  const replies = []
  for (const profile of ['A', 'B']) {
    await page.goto(url)
    await page.setViewportSize({width: 390, height: 844})
    await page.selectOption('#rank', '6k')
    await page.selectOption('#profile', profile)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    await page.setViewportSize({width: 1400, height: 900})
    await button('Advanced').click()
    await button('Top move').click()
    await button('Start game').click()
    await page.getByRole('heading', {name: 'Your turn'}).waitFor()
    const board = page.locator('.board')
    const box = await board.boundingBox()
    await board.click({position: {x: box.width * 16 / 20, y: box.height * 10 / 20}})
    await page.waitForFunction(() => document.querySelectorAll('.moves button').length === 2)
    const moves = await page.locator('.moves button').allTextContents()
    assert.match(moves[0], /Q10/)
    replies.push(moves[1])
  }
  console.log('6k top move after Q10, A and B', replies)
  assert.match(replies[0], /D4/)
  assert.match(replies[1], /Q16/)
  assert.deepEqual(errors, [])
  console.log('12 levels, play, reload, undo, unrated resignation, SGF passed')
} finally {
  await browser.close()
}
