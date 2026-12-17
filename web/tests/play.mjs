import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {chromium} from 'playwright'
import {checkGpu} from './gpu.mjs'

const url = process.env.URL || 'http://127.0.0.1:8031/'
const browser = await chromium.launch({
  channel: 'chromium', executablePath: process.env.CHROME,
  args: ['--enable-gpu', '--disable-software-rasterizer', '--enable-features=Vulkan',
    '--use-angle=vulkan', '--disable-vulkan-surface', '--ignore-gpu-blocklist'],
})
try {
  const context = await browser.newContext({viewport: {width: 1440, height: 900}})
  const page = await context.newPage()
  const errors = []
  page.on('pageerror', e => errors.push(e.message))
  page.on('request', request => assert.equal(new URL(request.url()).origin, new URL(url).origin))
  const button = name => page.getByRole('button', {name, exact: true})
  const link = name => page.getByRole('link', {name, exact: true})
  async function point(x, y) {
    const board = page.locator('.board')
    const box = await board.boundingBox()
    await board.click({position: {x: box.width * x / 20, y: box.height * y / 20}})
  }
  async function waitMoves(n) {
    await page.waitForFunction(n => document.querySelectorAll('.moves button').length === n, n)
    await page.getByRole('heading', {name: 'Your turn'}).waitFor()
  }
  await page.goto(url)
  await page.locator('.device.ready').waitFor()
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
  await button('Resign game').click()
  await page.getByText('White wins by resignation').waitFor()
  const received = page.waitForEvent('download')
  await button('SGF').click()
  const data = await readFile(await (await received).path(), 'utf8')
  assert.match(data, /RE\[W\+R\]/)
  assert.match(data, /;B\[\]/)

  await link('History').click()
  await page.locator('article a').click()
  await page.getByText('White wins by resignation').waitFor()
  await page.setViewportSize({width: 390, height: 844})
  await page.locator('header .new').click()
  await page.locator('#rank').selectOption('12k')
  await button('White').click()
  const box = await button('Start game').boundingBox()
  assert.ok(box.y + box.height < 844)
  await button('Start game').click()
  await waitMoves(1)
  await button('Settings').click()
  await page.getByRole('switch', {name: 'Confirm each placement'}).click()
  await button('Close').click()
  await point(10, 10)
  await button('Place at K10').click()
  await waitMoves(3)
  await link('History').click()
  await page.locator('article').first().waitFor()
  assert.equal(await page.locator('article').count(), 2)
  await page.locator('article a').first().click()
  await waitMoves(3)
  await page.getByText('12k input', {exact: false}).first().waitFor()

  // A second tab cannot overwrite a newer revision, even if its server session is still valid.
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
  await link('History').click()
  await button('Delete game').first().click()
  await page.getByRole('dialog').getByText('Delete game').click()
  await page.waitForFunction(() => document.querySelectorAll('article').length === 1)

  // Resume a legal two-pass record. The service must replay it before showing the manual count.
  await page.evaluate(async () => {
    const db = await new Promise(resolve => {
      const request = indexedDB.open('kenggo')
      request.onsuccess = () => resolve(request.result)
    })
    const tx = db.transaction('games', 'readwrite')
    const game = {version: 'scratch-93756-v1', human: 'B', seed: 1, style: 'top', rank: '1k',
      moves: [0, 2, 1, 19, 360, 20, 361, 361], resigned: false}
    tx.objectStore('games').put({id: 'ended', game, rev: 1}, 'ended')
    await new Promise(resolve => {tx.oncomplete = resolve})
    db.close()
    location.hash = 'game/ended'
  })
  await page.getByRole('heading', {name: 'Manual count'}).waitFor()
  await page.getByText('White 10.5').waitFor()
  await point(3, 1)
  await page.getByText('White 8.5').waitFor()
  await page.reload()
  await page.getByText('White 8.5').waitFor()
  await page.locator('header .new').click()
  await page.setViewportSize({width: 320, height: 610})
  await page.locator('#rank').waitFor()
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320)
  assert.deepEqual(errors, [])
  console.log('Browser play, local history, duplicate tabs, undo, replay, pass, resignation, SGF and mobile controls passed.')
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
