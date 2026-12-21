import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {chromium} from 'playwright'
import {checkGpu} from './gpu.mjs'
import {scoringBoard} from './scoring-board.ts'
import {replay} from '../src/rules.ts'

const standalone = new URL('../../dist/standalone/KengGo.html', import.meta.url)
const url = process.env.URL || standalone.href
const local = url.startsWith('file:')
const browser = await chromium.launch({
  channel: 'chromium', executablePath: process.env.CHROME,
  args: ['--enable-gpu', '--disable-software-rasterizer', '--enable-features=Vulkan',
    '--use-angle=vulkan', '--disable-vulkan-surface', '--ignore-gpu-blocklist'],
})
try {
  const context = await browser.newContext({viewport: {width: 1440, height: 900}, offline: local})
  const page = await context.newPage()
  const errors = []
  const searches = []
  await page.exposeFunction('recordSearch', actions => searches.push(actions))
  await page.addInitScript(() => {
    window.Worker = class extends Worker {
      postMessage(request, ...args) {
        if (request.assets) window.modelWorker = this
        if (request.id > 0 && request.actions) window.recordSearch(request.actions)
        super.postMessage(request, ...args)
      }
    }
  })
  page.on('pageerror', e => errors.push(e.message))
  context.on('request', request => {
    const target = new URL(request.url())
    if (target.protocol === 'blob:' || target.protocol === 'data:') return
    if (request.method() !== 'GET' || target.origin !== new URL(url).origin ||
        (local ? target.pathname !== standalone.pathname : !['/', '/licenses.txt', '/KengGo.html', '/sw.js'].includes(target.pathname))) {
      errors.push(request.method() + ' ' + target.href)
    }
  })
  const button = name => page.getByRole('button', {name, exact: true})
  const link = name => page.getByRole('link', {name, exact: true})
  const gameRow = title => page.getByRole('article').filter({has: page.getByRole('heading', {name: title, exact: true})})
  const checkRank = (row, included) => row.getByText(included ? 'Included in rank' : 'Not included in rank', {exact: true}).waitFor()
  async function point(x, y) {
    const board = page.locator('.board')
    const box = await board.boundingBox()
    await board.click({position: {x: box.width * x / 20, y: box.height * y / 20}})
  }
  async function waitMoves(n) {
    await page.waitForFunction(n => document.querySelectorAll('.moves button').length === n, n)
    await page.getByRole('heading', {name: 'Your turn'}).waitFor()
    await page.locator('.actions button.primary:enabled').waitFor()
  }
  async function finishByPassing(moves) {
    await page.evaluate(async moves => {
      const db = await new Promise(resolve => {
        const request = indexedDB.open('kenggo')
        request.onsuccess = () => resolve(request.result)
      })
      const tx = db.transaction('games', 'readwrite')
      const game = {version: 'scratch-93756-v1', human: moves.length % 2 ? 'B' : 'W', seed: 1, style: 'top', rank: '12k',
        moves: [...moves, 361], resigned: false}
      tx.objectStore('games').put({id: 'ended', game, rev: 1, rankResult: null}, 'ended')
      await new Promise(resolve => {tx.oncomplete = resolve})
      db.close()
      location.hash = 'game/ended'
    }, moves)
    await button('Pass').click()
    await page.getByRole('heading', {name: 'Manual count'}).waitFor()
    assert.equal(await button('Remove from rank').count(), 1)
  }
  await page.goto(url)
  await page.locator('.device.ready').waitFor()
  if (!local) {
    await page.waitForFunction(() => navigator.serviceWorker.controller)
    await context.setOffline(true)
    assert.ok((await page.reload()).fromServiceWorker())
    await page.locator('.device.ready').waitFor()
  }
  await page.locator('.device.ready').click()
  await page.getByText(local ? 'Standalone copy' : 'Ready offline', {exact: true}).waitFor()
  if (!local) {
    const download = page.waitForEvent('download')
    await button('Save offline copy').click()
    const copy = await download
    assert.match(copy.url(), /^blob:/)
    assert.ok((await readFile(await copy.path())).equals(await readFile(standalone)))
  }
  const licenses = page.getByRole('link', {name: 'Software and model licenses'})
  const popup = page.waitForEvent('popup')
  await licenses.click()
  const licensePage = await popup
  const notices = await licensePage.locator('body').innerText()
  await licensePage.close()
  for (const name of ['KataGo Neural Network License', '@tensorflow/tfjs-backend-webgl', 'Emscripten',
    'Florian Loitsch', 'Bjoern Hoehrmann', 'musl', 'LLVM']) {
    assert.ok(notices.includes(name), 'Missing license for ' + name)
  }
  await button('Close').click()
  await checkGpu(page)
  assert.equal(await page.locator('#rank option').count(), 12)
  await button('Top move').click()
  await button('Start game').click()
  await waitMoves(0)
  await point(10, 10)
  await waitMoves(2)
  assert.match(await page.locator('.moves').innerText(), /K10/)
  assert.match(await page.locator('.moves').innerText(), /D4/)
  await point(10, 10)
  await page.getByText('K10 is occupied').waitFor()
  await button('Previous move').click()
  await page.getByRole('heading', {name: 'Review'}).waitFor()
  assert.equal(await page.locator('.board [transform]').count(), 1)
  await button('Last position').click()
  await button('Undo').click()
  await waitMoves(0)
  await button('Pass').click()
  await waitMoves(2)
  await page.reload()
  await waitMoves(2)
  assert.match(await page.locator('.moves').innerText(), /Pass/)
  await button('Resign').click()
  await page.getByRole('dialog').getByText(/loss will count toward your rank/).waitFor()
  await button('Resign game').click()
  await page.getByText('White wins by resignation').waitFor()
  await button('Remove from rank').waitFor()
  const received = page.waitForEvent('download')
  await button('SGF').click()
  const data = await readFile(await (await received).path(), 'utf8')
  assert.match(data, /RE\[W\+R\]/)
  assert.match(data, /;B\[\]/)

  const resigned = gameRow('White wins by resignation')
  await link('History').click()
  await checkRank(resigned, true)
  await page.getByText('1 game · 0 wins · 1 loss').waitFor()
  await page.getByText('Provisional').waitFor()
  await page.getByText('90% range').waitFor()
  await button('About rank estimates').click()
  await page.getByRole('dialog').getByText(/human ranks/).waitFor()
  await page.getByRole('dialog').getByText(/resignations count automatically/i).waitFor()
  await button('Close').click()
  await page.locator('article a').click()
  await page.getByText('White wins by resignation').waitFor()
  await button('Remove from rank').click()
  await button('Use game for rank').waitFor()
  await page.reload()
  await button('Use game for rank').waitFor()
  const excluded = page.waitForEvent('download')
  await button('SGF').click()
  assert.equal(await readFile(await (await excluded).path(), 'utf8'), data)
  await link('History').click()
  await checkRank(resigned, false)
  await page.getByText(/Unrated/).waitFor()
  await resigned.locator('a').click()
  await button('Use game for rank').click()
  await button('Remove from rank').waitFor()
  await page.setViewportSize({width: 390, height: 844})
  await page.locator('header .new').click()
  const policy = page.getByLabel('Search policy')
  await button('Search').click()
  assert.equal(await policy.inputValue(), 'search')
  assert.match(await policy.locator('option:checked').innerText(), /35%/)
  await page.locator('#rank').selectOption('12k')
  await page.getByText('Choose 5 or 8 candidates to search at 12k.').waitFor()
  await button('Varied').click()
  await button('Search').click()
  assert.equal(await policy.inputValue(), 'five')
  await policy.selectOption('eight')
  await button('White').click()
  const box = await button('Start game').boundingBox()
  assert.ok(box.y + box.height < 844)
  await page.evaluate(() => {
    // Seed 1 searches on the first two computer turns.
    const random = crypto.getRandomValues
    crypto.getRandomValues = function (array) {
      if (!(array instanceof Uint32Array) || array.length !== 1) return random.call(this, array)
      crypto.getRandomValues = random
      return array.fill(1)
    }
  })
  await button('Start game').click()
  await waitMoves(1)
  assert.deepEqual(searches, [[72, 300, 73, 60, 301, 53, 288, 54]])
  assert.match(await page.locator('.moves').innerText(), /D4/) // Seventh by policy, best Black lead.
  assert.match(await page.locator('.match-info').innerText(), /Search 8/)
  await button('Settings').click()
  await page.getByRole('switch', {name: 'Confirm each placement'}).click()
  await button('Close').click()
  await point(10, 10)
  await button('Place at K10').click()
  await waitMoves(3)
  const searched = await page.locator('.moves').innerText()
  await button('Undo').click()
  await waitMoves(1)
  await page.reload()
  await waitMoves(1)
  await point(10, 10)
  await button('Place at K10').click()
  await waitMoves(3)
  assert.equal(await page.locator('.moves').innerText(), searched)
  assert.equal(searches.length, 3)
  assert.deepEqual(searches[1], searches[2])
  await link('History').click()
  await page.locator('article').first().waitFor()
  await page.locator('article').first().getByText(/Search 8/).waitFor()
  assert.equal(await page.locator('article').count(), 2)
  await checkRank(gameRow('In progress'), false)
  await checkRank(resigned, true)
  await page.getByText('1 game · 0 wins · 1 loss').waitFor()
  await page.locator('article a').first().click()
  await waitMoves(3)
  await page.getByText('12k input', {exact: false}).first().waitFor()

  // A second tab cannot overwrite a newer revision.
  const stale = await page.context().newPage()
  await stale.goto(page.url())
  await stale.locator('.device.ready').waitFor()
  await stale.locator('.moves button:nth-child(3)').waitFor()
  await button('Resign').click()
  await button('Resign game').click()
  await page.getByText('Black wins by resignation').waitFor()
  await stale.getByRole('button', {name: 'Pass', exact: true}).click()
  await stale.getByRole('alert').filter({hasText: 'another tab'}).waitFor()
  await stale.close()
  await page.reload()
  await page.getByText('Black wins by resignation').waitFor()
  await button('Remove from rank').waitFor()
  await link('History').click()
  await checkRank(gameRow('Black wins by resignation'), true)
  await page.getByText('2 games · 0 wins · 2 losses').waitFor()
  await button('Delete game').first().click()
  await page.getByRole('dialog').getByText('Delete game').click()
  await page.waitForFunction(() => document.querySelectorAll('article').length === 1)
  await page.getByText('1 game · 0 wins · 1 loss').waitFor()

  await finishByPassing([0, 2, 1, 19, 360, 20, 180])
  await page.getByText('White 10.5').waitFor()
  await link('History').click()
  await checkRank(gameRow('Two passes'), true)
  await gameRow('Two passes').getByText('Manual loss by 10.5 points').waitFor()
  await page.getByText('2 games · 0 wins · 2 losses').waitFor()
  await page.getByText('Two passes').click()
  await point(3, 1)
  await page.getByText('White 8.5').waitFor()
  await page.reload()
  await page.getByText('White 8.5').waitFor()
  await link('History').click()
  await gameRow('Two passes').getByText('Manual loss by 7.5 points').waitFor()
  await page.getByText('Two passes').click()
  await point(1, 2)
  await page.getByText(/You lead by/).waitFor()
  await page.reload()
  await button('Remove from rank').waitFor()
  const manual = page.waitForEvent('download')
  await button('SGF').click()
  assert.doesNotMatch(await readFile(await (await manual).path(), 'utf8'), /RE\[/)
  const other = await context.newPage()
  await other.goto(page.url())
  await other.getByRole('button', {name: 'Remove from rank'}).waitFor()
  await link('History').click()
  await page.getByText('2 games · 1 win · 1 loss').waitFor()
  await gameRow('Two passes').getByText('Manual win by 353.5 points').waitFor()
  await checkRank(gameRow('Two passes'), true)
  await page.setViewportSize({width: 320, height: 610})
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320)
  await button('Clear history').click()
  const dialog = page.getByRole('dialog')
  await dialog.getByText(/all 2 saved games/).waitFor()
  await button('Cancel').click()
  assert.equal(await page.locator('article').count(), 2)

  // A newer count in another tab must invalidate the whole deletion.
  await button('Clear history').click()
  await other.getByRole('button', {name: 'Remove from rank'}).click()
  await other.getByRole('button', {name: 'Use count for rank'}).waitFor()
  await dialog.getByRole('button', {name: 'Clear history'}).click()
  await page.getByRole('alert').filter({hasText: 'Nothing was deleted'}).waitFor()
  await page.getByText('1 game · 0 wins · 1 loss').waitFor()
  assert.equal(await page.locator('article').count(), 2)
  const playing = await context.newPage()
  await playing.goto(url)
  await button('Clear history').click()
  await playing.getByRole('button', {name: 'Start game'}).click()
  await playing.getByRole('heading', {name: 'Your turn'}).waitFor()
  await dialog.getByRole('button', {name: 'Clear history'}).click()
  await page.getByText('Saved games (3)').waitFor()
  await page.getByText('In progress').waitFor()
  await checkRank(gameRow('Two passes'), false)
  await checkRank(gameRow('In progress'), false)
  await checkRank(resigned, true)
  await button('Clear history').click()
  await dialog.getByText(/all 3 saved games/).waitFor()
  await dialog.getByRole('button', {name: 'Clear history'}).click()
  await page.getByText('No saved games yet').waitFor()
  await playing.getByRole('button', {name: 'Pass', exact: true}).click()
  await playing.getByRole('alert').filter({hasText: 'another tab'}).waitFor()
  await playing.close()
  await other.getByRole('button', {name: 'Use count for rank'}).click()
  await other.getByRole('alert').filter({hasText: 'another tab'}).waitFor()
  await other.close()
  await page.reload()
  await page.getByText(/Unrated/).waitFor()
  assert.equal(await page.locator('article').count(), 0)
  await button('Settings').click()
  assert.equal(await page.getByRole('switch', {name: 'Confirm each placement'}).getAttribute('aria-checked'), 'true')
  await button('Close').click()
  await link('New game').click()
  await page.locator('#rank').waitFor()
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320)

  // Alternating the stones in reading order legally reconstructs the reported position.
  const stones = color => Array.from(scoringBoard).flatMap((c, i) => c === color ? [i] : [])
  const white = stones('W')
  await finishByPassing(stones('B').flatMap((p, i) => [p, white[i]]))
  await page.getByText('D6 marked dead').waitFor()
  await page.getByText('Black 124').waitFor()
  await page.getByText('White 95.5').waitFor()
  await point(4, 14)
  await page.getByText('White 21.5').waitFor()
  await point(7, 7)
  await dialog.getByText('G13 · 68 connected points · Neutral').waitFor()
  await button('White').click()
  await page.getByText('White 89.5').waitFor()
  await page.reload()
  await page.getByText('White 89.5').waitFor()
  await link('History').click()
  await gameRow('Two passes').getByText('Manual loss by 34.5 points').waitFor()
  await page.getByText('Two passes').click()
  await button('Remove from rank').click()
  await button('Use count for rank').waitFor()
  await point(6, 1)
  assert.equal(await button('White').getAttribute('aria-pressed'), 'true')
  await button('Black').click()
  await page.getByText('Black 192').waitFor()
  await button('Use count for rank').waitFor()
  await point(7, 7)
  await button('Neutral').click()
  await page.getByText('Black 124').waitFor()
  await point(7, 7)
  await button('Automatic').click()
  await button('Reset').click()
  await page.getByText('White 95.5').waitFor()
  await page.reload()
  await button('Use count for rank').click()
  await button('Remove from rank').waitFor()
  await link('History').click()
  await gameRow('Two passes').getByText('Manual loss by 28.5 points').waitFor()
  await page.getByText('Two passes').click()
  await button('Remove from rank').click()
  await button('Use count for rank').waitFor()
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320)

  // Pre-margin saves, with Black enclosing eight or four points along the top.
  const pair = []
  for (const [points, human, rank] of [[8, 'B', '9k'], [4, 'W', '8k']]) {
    const wall = Array.from({length: points}, (_, i) => 19 + i).concat(points)
    const moves = [...wall.flatMap((p, i) => [p, 180 + i]), 361, 361]
    const game = {version: 'scratch-93756-v1', human, rank, seed: 1, style: 'search', moves, resigned: false}
    const {frame, status} = replay(game)
    assert.equal(status, 'unresolved')
    pair.push({id: rank, game, rev: 1, board: frame.board, summary: 'Two passes', updated: Date.now(),
      marks: {dead: [], owners: {}}, rankResult: {source: 'manual', winner: human}})
  }
  const seedHistory = records => page.evaluate(async games => {
    const db = await new Promise(resolve => {
      const request = indexedDB.open('kenggo')
      request.onsuccess = () => resolve(request.result)
    })
    const tx = db.transaction('games', 'readwrite')
    for (const saved of games) tx.objectStore('games').put(saved, saved.id)
    await new Promise(resolve => {tx.oncomplete = resolve})
    db.close()
  }, records)
  await seedHistory(pair)
  await link('History').click()
  await page.getByText('2 games · 2 wins · 0 losses').waitFor()
  assert.equal(await page.locator('.level strong').innerText(), '8k')
  await page.getByText('11k to 4k').waitFor()
  for (const margin of [1.5, 2.5]) {
    await checkRank(gameRow('Two passes').filter({hasText: 'Manual win by ' + margin + ' points'}), true)
  }
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320)
  await button('About rank estimates').click()
  await dialog.getByText(/From 10 games on/).waitFor()
  await button('Close').click()
  await page.getByText(/Manual win by 1.5 points/).click()
  await button('Remove from rank').click()
  await button('Use count for rank').waitFor()
  await link('History').click()
  await page.getByText('1 game · 1 win · 0 losses').waitFor()

  const oldGame = {...pair[1].game, moves: [180], resigned: true}
  await seedHistory([{id: 'legacy', game: oldGame, rev: 1, updated: Date.now(),
    board: replay(oldGame).frame.board, summary: 'Black wins by resignation'}])
  await page.reload()
  const legacy = gameRow('Black wins by resignation')
  await checkRank(legacy, true)
  await legacy.getByText(/1 move$/).waitFor()
  await page.getByText('2 games · 1 win · 1 loss').waitFor()
  await legacy.locator('a').click()
  await button('Remove from rank').click()
  await button('Use game for rank').waitFor()
  await link('History').click()
  await checkRank(legacy, false)
  await page.getByText('1 game · 1 win · 0 losses').waitFor()
  assert.deepEqual(errors, [])
  console.log('Rank labels, automatic resignation losses, removal and restoration, legacy results, scoring, search, undo, resume, deletion, stale tabs, SGF and mobile controls passed.')
} finally {
  await browser.close()
}

const disabled = await chromium.launch({
  executablePath: process.env.CHROME, channel: 'chromium', args: ['--disable-webgl'],
})
try {
  const page = await disabled.newPage()
  await page.goto(url)
  await page.getByRole('alert').filter({hasText: 'WebGL'}).waitFor()
  assert.equal(await page.locator('.start button').isDisabled(), true)
  console.log('No CPU fallback with WebGL disabled.')
} finally {
  await disabled.close()
}
