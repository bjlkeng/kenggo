import * as tf from '@tensorflow/tfjs-core'
import type {Color} from './game.ts'

interface Features {
  turn: Color
  ones: number[]
  globals: number[]
}
export type Leaf = Features | {whiteLead: number}
type Weights = Record<string, tf.Tensor>

function forward(w: Weights, rows: Features[]) {
  const n = rows.length
  const spatial = new Float32Array(n * 361 * 22)
  rows.forEach(({ones}, i) => {
    for (const p of ones) spatial[i * 361 * 22 + p] = 1
  })

  function conv(x: tf.Tensor, name: string) {
    return tf.conv2d(x as tf.Tensor4D, w[name] as tf.Tensor4D, 1, 'same')
  }

  function norm(x: tf.Tensor, name: string) {
    return tf.relu(tf.add(tf.mul(x, w[name + '/scale']), w[name + '/bias']))
  }

  function pool(x: tf.Tensor, value = false) {
    // KataGo scales the pooled means by board size. For 19x19 the factors are .5 and .15.
    const mean = tf.mean(x, [1, 2])
    return tf.concat([mean, tf.mul(mean, .5), value ? tf.mul(mean, .15) : tf.max(x, [1, 2])], 1)
  }

  function broadcast(inputs: tf.Tensor, name: string) {
    return tf.reshape(tf.matMul(inputs, w[name]), [n, 1, 1, -1])
  }

  function dense(x: tf.Tensor, name: string) {
    return tf.add(tf.matMul(x, w[name + '/w']), w[name + '/b'])
  }

  const globals = tf.tensor2d(rows.map(row => row.globals))
  let x = tf.add(conv(tf.tensor4d(spatial, [n, 19, 19, 22]), 'conv1'), broadcast(globals, 'ginputw'))
  function residual(x: tf.Tensor, i: number) {
    const name = 'rconv' + i + '/'
    const h = norm(x, name + 'norm1')
    let mid
    if (w[name + 'w1r']) {
      const pooled = pool(norm(conv(h, name + 'w1b'), name + 'norm1b'))
      mid = tf.add(conv(h, name + 'w1a'), broadcast(pooled, name + 'w1r'))
    } else mid = conv(h, name + 'w1')
    return tf.add(x, conv(norm(mid, name + 'norm2'), name + 'w2'))
  }
  for (let i = 1; i <= 10; i++) x = tf.tidy(() => residual(x, i))
  const value = norm(conv(norm(x, 'trunk/norm'), 'v1/w'), 'v1/norm')
  const hidden = tf.relu(dense(pool(value, true), 'v2'))
  const noResult = tf.slice(tf.softmax(dense(hidden, 'v3')), [0, 2], [n, 1])
  const lead = tf.slice(dense(hidden, 'sv3'), [0, 2], [n, 1])
  return tf.mul(tf.mul(lead, 20), tf.sub(1, noResult))
}

export async function evaluate(load: () => Promise<Weights>, leaves: Leaf[]) {
  const rows = leaves.filter((leaf): leaf is Features => 'turn' in leaf)
  if (!rows.length) return leaves.flatMap(leaf => 'whiteLead' in leaf ? [leaf.whiteLead] : [])
  const weights = await load()
  const result = tf.tidy(() => forward(weights, rows))
  try {
    const leads = await result.data()
    let i = 0
    return leaves.map(leaf => 'whiteLead' in leaf ? leaf.whiteLead : leads[i++] * (leaf.turn === 'W' ? 1 : -1))
  } finally {
    result.dispose()
  }
}
