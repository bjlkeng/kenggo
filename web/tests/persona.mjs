import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {chromium} from 'playwright'
import {checkGpu} from './gpu.mjs'

const references = JSON.parse(await readFile(process.env.ORACLE))
const mixes = process.env.MIXES && JSON.parse(await readFile(process.env.MIXES)).players
const joint = references[0].version === 'joint-output-v1'
const example = process.env.EXAMPLE ? JSON.parse(await readFile(process.env.EXAMPLE)) :
  {rank: '6k', move: 186, opening: 'Q10', codes: ['A', 'B'], replies: ['D4', 'Q16']}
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
  assert.equal(await page.inputValue('#profile'), 'random')
  if (process.env.EXAMPLE) await page.getByText('Anonymous histories · Unrated profiles').waitFor()
  if (joint) {
    await page.getByText('Joint output pilot').waitFor()
    assert.equal(await page.locator('#profile option[value=""]').count(), 0)
    await page.getByRole('button', {name: 'About levels'}).click()
    const levels = page.getByRole('dialog', {name: 'Opponent levels'})
    const about = await levels.innerText()
    assert.doesNotMatch(about, /easier|easiest|harder|stronger/i)
    assert.match(about, /rank input/i)
    assert.match(about, /playing strength is uncalibrated/i)
    await levels.getByRole('button', {name: 'Close'}).click()
    console.log('About levels describes rank input and uncalibrated strength')
    await page.getByRole('link', {name: 'History'}).click()
    await page.locator('main.library').waitFor()
    assert.equal(await page.locator('.rank').count(), 0)
    await page.getByRole('link', {name: 'Play', exact: true}).click()
    await page.locator('#profile').waitFor()
  } else await checkGpu(page)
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
    const {renderer} = await call({})
    const results = []
    for (const {moves, rank, actions, persona, version = 'scratch-93756-v1'} of refs) {
      const human = moves.length % 2 ? 'B' : 'W'
      const game = {version, human, seed: 0, style: 'eight', moves, rank, resigned: false, persona}
      const {logits} = await call({game})
      const {leads} = await call({game, actions})
      results.push({logits, leads})
    }
    return {results, renderer}
  }, references)
  console.log('WebGL', outputs.renderer)
  let worst = 0, leadError = 0
  for (const [i, ref] of references.entries()) {
    const {logits, leads} = outputs.results[i]
    assert.equal(logits.length, 362)
    assert.equal(leads.length, ref.leads.length)
    for (const [j, expected] of ref.logits.entries()) {
      if (expected === null) assert.equal(logits[j], -Infinity)
      else worst = Math.max(worst, Math.abs(logits[j] - expected))
    }
    leadError = Math.max(leadError, ...leads.map((v, j) => Math.abs(v - ref.leads[j])))
  }
  assert.ok(worst < .001 && leadError < .001, JSON.stringify({worst, leadError}))
  assert.notDeepEqual(outputs.results[1].logits, outputs.results[2].logits)
  console.log(references.length, 'profiles × positions', {worst, leadError})
  const button = name => page.getByRole('button', {name, exact: true})
  async function sgfMetadata() {
    const download = page.waitForEvent('download')
    await button('SGF').click()
    const sgf = await readFile(await (await download).path(), 'utf8')
    return JSON.parse(Buffer.from(sgf.match(/KGM\[([^\]]+)\]/)[1], 'base64').toString()).metadata
  }
  for (const [rank, draw, code] of [['12k', 0, 'A'], ['6k', .999, 'J']]) {
    await page.locator('.device.ready').waitFor()
    await page.selectOption('#rank', rank)
    assert.equal(await page.inputValue('#profile'), 'random')
    const label = await page.locator(`#profile option[value="${code}"]`).innerText()
    const name = label.split(' · ')[0]
    const opponent = name === code ? 'Profile ' + code : name
    await page.evaluate(value => { Math.random = () => value }, draw)
    if (code === 'A') await button('Start game').click()
    else await page.locator('.board').press('Enter')
    const player = page.locator('.player strong').last()
    assert.equal(await player.innerText(), opponent)
    await page.getByRole('heading', {name: 'Your turn'}).waitFor()
    await page.reload()
    assert.equal(await player.innerText(), opponent)
    const metadata = await sgfMetadata()
    assert.equal(metadata.persona, [references[0].persona.split('/')[0], rank, code].join('/'))
    if (mixes) {
      assert.equal(metadata.recipe, 'e3-persona-refine-v2')
      assert.deepEqual(metadata.mixture_per_thousand, mixes[rank + code].card.matched)
    }
    await page.getByRole('link', {name: 'New game'}).click()
  }
  console.log('Random opponent for button and board starts, reload and SGF passed')
  if (joint) {
    const names = new Set()
    for (let i = 1; i <= 12; i++) {
      await page.selectOption('#rank', i + 'k')
      const options = await page.locator('#profile option').evaluateAll(list =>
        list.map(o => [o.value, o.textContent.split(' · ')[0]]))
      for (const [code, name] of options) {
        if (code === 'default' || code === 'random') continue
        assert.equal(name[0], code)
        assert.ok(name.length > 1)
        names.add(name)
      }
    }
    assert.equal(names.size, 120)
    await page.setViewportSize({width: 360, height: 740})
    await page.selectOption('#rank', '6k')
    await page.selectOption('#profile', 'default')
    assert.equal(await button('Style details').count(), 0)
    for (const [code, name, odds] of [['H', 'Hana', '98.9%'], ['J', 'Juno', '73.2%']]) {
      await page.selectOption('#profile', code)
      await button('Style details').click()
      const card = page.getByRole('dialog', {name: name + ' · 6k'})
      assert.ok((await card.innerText()).includes(odds))
      assert.equal(await card.locator('table').first().locator('tbody tr').count(), 4)
      assert.ok(await card.evaluate(node => node.scrollWidth <= node.clientWidth))
      await page.keyboard.press('Escape')
      await card.waitFor({state: 'hidden'})
    }
    await page.setViewportSize({width: 1400, height: 900})
    console.log('120 unique names and narrow style dialogs passed')
    const updated = mixes ? Object.keys(mixes).filter(k => mixes[k].card.previous || mixes[k].card.priorMix) : []
    for (const [mode, id] of [['trial', process.env.TRIAL], ['matched', mixes && '11kA'],
                              ...updated.map(k => ['matched', k])]) {
      if (!id) continue
      await page.selectOption('#rank', id.slice(0, -1))
      await page.selectOption('#profile', id.slice(-1))
      await button('Advanced').click()
      const policy = page.getByLabel('Search policy')
      if (mode === 'matched') {
        assert.equal(await policy.inputValue(), 'matched')
        await page.setViewportSize({width: 320, height: 620})
        const [sample, top, five, eight] = mixes[id].card.matched
        const detail = page.locator('.search-settings .hint-text')
        assert.ok(await detail.isVisible())
        assert.equal(await detail.innerText(), `Samples ${sample / 10}% · Top move ${top / 10}% · Search ${(five + eight) / 10}%`)
        await page.setViewportSize({width: 1400, height: 900})
      }
      await policy.selectOption(mode)
      await page.selectOption('#profile', 'default')
      assert.equal(await policy.inputValue(), 'tuned')
      assert.equal(await policy.locator('option[value="matched"]').count(), 0)
      await page.selectOption('#profile', id.slice(-1))
      if (mode === 'matched') assert.equal(await policy.inputValue(), 'matched')
      await policy.selectOption(mode)
      await button('Start game').click()
      await page.getByRole('heading', {name: 'Your turn'}).waitFor()
      await button('Pass').click()
      await page.waitForFunction(() => document.querySelectorAll('.moves button').length === 2)
      await page.reload()
      await page.getByRole('heading', {name: 'Your turn'}).waitFor()
      assert.match(await page.locator('.match-info').innerText(), mode === 'matched' ? /Player mix/ : /Player trial/)
      const metadata = await sgfMetadata()
      const matchedRecipe = mixes?.[id].card.priorMix ? 'e3-persona-center-v4' :
        updated.includes(id) ? 'e3-persona-field-v3' : 'e3-persona-refine-v2'
      assert.equal(metadata.recipe, mode === 'matched' ? matchedRecipe : 'e3-persona-calibration-v1')
      assert.deepEqual(metadata.mixture_per_thousand, mode === 'matched' ?
        mixes[id].card.matched : JSON.parse(process.env.MIX))
      await page.goto(url)
      await page.locator('.device.ready').waitFor()
      console.log(mode, 'reset, play, reload and SGF passed for', id)
    }
  }
  const wait = async n => {
    await page.waitForFunction(n => document.querySelectorAll('.moves button').length === n, n)
    await page.getByRole('heading', {name: 'Your turn'}).waitFor()
    await page.locator('.actions button.primary:enabled').waitFor()
    assert.equal(await page.locator('.player strong').last().innerText(), joint ? 'Jasper' : 'Profile J')
  }
  for (let i = 1; i <= 12; i++) {
    await page.selectOption('#rank', i + 'k')
    assert.equal(await page.locator('#profile option').count(), joint ? 12 : 13)
  }
  await page.selectOption('#profile', 'J')
  await button('Start game').click()
  await wait(0)
  await button('Pass').click()
  await wait(2)
  await page.reload()
  await wait(2)
  if (joint) {
    await button('Style details').click()
    await page.getByRole('dialog', {name: 'Jasper · 12k'}).waitFor()
    await button('Close').click()
  }
  await button('Undo').click()
  await wait(0)
  await button('Resign').click()
  await page.getByRole('dialog').getByText(/unrated/).waitFor()
  await button('Resign game').click()
  await page.getByText('White wins by resignation').waitFor()
  assert.equal(await button('Use game for rank').count(), 0)
  assert.equal(await button('Remove from rank').count(), 0)
  const metadata = await sgfMetadata()
  assert.equal(metadata.persona, references[2].persona)
  if (joint) {
    assert.equal(metadata.version, 'joint-output-v1')
    assert.equal(metadata.checkpoint, '15feae97d0822d1e4f3b7b5f2ab2e8e16b8dd7a47c10d63a2bd03264cea4117e')
    assert.equal(metadata.weights, '4c22e990af647ad6e5f49fed136baec61402018c0dfbfb7dd33f99c76203d534')
    await page.getByRole('link', {name: 'History'}).click()
    await page.locator('.saved-style').filter({hasText: 'Jasper'}).first().waitFor()
  }
  const replies = []
  for (const profile of example.codes) {
    await page.goto(url)
    await page.setViewportSize({width: 390, height: 844})
    await page.selectOption('#rank', example.rank)
    await page.selectOption('#profile', profile)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    await page.setViewportSize({width: 1400, height: 900})
    await button('Advanced').click()
    await button('Top move').click()
    await button('Start game').click()
    await page.getByRole('heading', {name: 'Your turn'}).waitFor()
    const board = page.locator('.board')
    const box = await board.boundingBox()
    const x = example.move % 19 + 1, y = Math.floor(example.move / 19) + 1
    await board.click({position: {x: box.width * x / 20, y: box.height * y / 20}})
    await page.waitForFunction(() => document.querySelectorAll('.moves button').length === 2)
    const moves = await page.locator('.moves button').allTextContents()
    assert.equal(moves[0].slice(1), example.opening)
    replies.push(moves[1].slice(1))
  }
  console.log(example.rank, 'top move after', example.opening, example.codes, replies)
  assert.deepEqual(replies, example.replies)
  assert.notEqual(replies[0], replies[1])
  assert.deepEqual(errors, [])
  console.log('12 levels, play, reload, undo, unrated resignation, SGF passed')
} finally {
  await browser.close()
}
