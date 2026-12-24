import * as tf from '@tensorflow/tfjs-core'
import {setWebGLContext} from '@tensorflow/tfjs-backend-webgl'
import {PASS, type Frame, type Game, type Input} from './game.ts'
import {evaluate} from './lead.ts'
import type {Assets, Binary, Model} from './assets.ts'
import {replay} from './rules.ts'
import {policyInput} from './inputs.ts'
import {loadEncoder} from './features.ts'
import {resolveProfile, spatialFeatures, type Profile} from './persona.ts'

type Weights = Record<string, tf.Tensor>
let weights: Weights
let evaluator: Promise<Weights> | undefined
const digest = 'f2321054ce01431d44ccb6d1b6af251d2a8ded94a6bca24a233918fbc8ea54fc'
const jointDigest = '4c22e990af647ad6e5f49fed136baec61402018c0dfbfb7dd33f99c76203d534'
const leadDigest = '7fd288455337ef55549acfa31bee74b4b908bf16caf9a5ad02827583864fee95'

async function load(assets: Assets) {
  if (typeof OffscreenCanvas === 'undefined') throw Error('This browser lacks WebGL support in workers.')
  const gl = new OffscreenCanvas(1, 1).getContext('webgl2', {
    failIfMajorPerformanceCaveat: true, antialias: false, depth: false,
  })
  if (!gl) throw Error('Enable hardware acceleration and WebGL 2 to play.')
  const info = gl.getExtension('WEBGL_debug_renderer_info')
  const renderer = gl.getParameter(info?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER)
  if (/swiftshader|llvmpipe|softpipe|software|lavapipe|microsoft basic render/i.test(renderer)) {
    throw Error('WebGL is using software rendering. Enable GPU acceleration to play.')
  }
  setWebGLContext(2, gl)
  tf.env().set('WEBGL_CPU_FORWARD', false)
  if (!await tf.setBackend('webgl') || tf.env().getNumber('WEBGL_VERSION') !== 2 ||
      !tf.env().getBool('WEBGL_RENDER_FLOAT32_ENABLED')) {
    throw Error('This GPU needs WebGL 2 with full precision textures.')
  }
  weights = await loadWeights(assets.policy, assets.profiles?.joint ? jointDigest : digest)
  const encode = await loadEncoder(await decode(assets.features))
  return {gl, renderer, encode, policy: assets.policy, lead: assets.lead, profiles: assets.profiles}
}

async function decode(binary: Binary) {
  const raw = atob(binary.data)
  binary.data = ''
  const bytes = new Uint8Array(raw.length)
  for (let i = 0; i < bytes.length; i++) bytes[i] = raw.charCodeAt(i)
  const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
  if (Array.from(hash, b => b.toString(16).padStart(2, '0')).join('') !== binary.sha256) {
    throw Error('This copy of KengGo is damaged. Download a fresh copy.')
  }
  return bytes.buffer
}

async function loadWeights(model: Model, digest: string) {
  if (model.sha256 !== digest) throw Error('Unexpected model version.')
  const {shapes} = model
  const data = await decode(model)
  const weights: Weights = {}
  let offset = 0
  for (const [name, shape] of Object.entries(shapes)) {
    const size = shape.reduce((a, b) => a * b)
    weights[name] = tf.tensor(new Float32Array(data, offset, size), shape)
    offset += size * 4
  }
  return weights
}

function conv(x: tf.Tensor, name: string) {
  return tf.conv2d(x as tf.Tensor4D, weights[name + '.weight'] as tf.Tensor4D, 1, 'same')
}

function linear(x: tf.Tensor, name: string) {
  const product = tf.matMul(x, weights[name + '.weight'])
  const bias = weights[name + '.bias']
  return bias ? tf.add(product, bias) : product
}

function norm(x: tf.Tensor, name: string) {
  // PyTorch GroupNorm reduces over all points and the 16 channels in each group.
  const grouped = tf.reshape(x, [361, 8, 16])
  const {mean, variance} = tf.moments(grouped, [0, 2], true)
  const unit = tf.mul(tf.sub(grouped, mean), tf.rsqrt(tf.add(variance, 1e-5)))
  return tf.add(tf.mul(tf.reshape(unit, x.shape), weights[name + '.weight']), weights[name + '.bias'])
}

function forward(frame: Frame, input: Input, ply: number, profile?: Profile) {
  const board = new Float32Array(PASS * 4)
  for (let p = 0; p < PASS; p++) {
    const stone = frame.board[p]
    if (stone !== '.') board[4 * p + Number(stone !== frame.turn)] = 1
    board[4 * p + 2] = Number(p === input.ko)
    board[4 * p + 3] = Number(input.legal[p])
  }
  const recent = new Float32Array(PASS * 16)
  const passes = new Float32Array(32)
  input.actions.forEach((p, i) => {
    if (p < 0) return
    passes[16 + i] = 1
    if (p === PASS) passes[i] = input.colors[i]
    else recent[16 * p + i] = input.colors[i]
  })
  const rank = tf.slice(weights['rank_embedding.weight'], [input.rank, 0], [1, 16])
  const meta = tf.concat([tf.tensor2d([[...input.scalars, ...input.valid]]), rank, tf.ones([1, 1])], 1)
  const context = linear(tf.relu(linear(meta, 'metadata.0')), 'metadata.2')
  const stem = tf.add(conv(tf.tensor4d(board, [1, 19, 19, 4]), 'stem'), context)
  const history = tf.add(conv(tf.tensor4d(recent, [1, 19, 19, 16]), 'history_stem'),
                         linear(tf.tensor2d(passes, [1, 32]), 'history_metadata'))
  let x = tf.relu(norm(tf.add(stem, history), 'stem_norm'))
  for (let i = 0; i < 8; i++) {
    const block = 'blocks.' + i + '.'
    const hidden = tf.relu(norm(conv(x, block + 'conv1'), block + 'norm1'))
    x = tf.relu(tf.add(x, norm(conv(hidden, block + 'conv2'), block + 'norm2')))
  }
  const points = tf.add(conv(x, 'board_policy'), weights['board_policy.bias'])
  const pass = linear(tf.mean(x, [1, 2]), 'pass_policy')
  const base = tf.concat([tf.reshape(points, [PASS]), tf.reshape(pass, [1])])
  if (!profile) return base
  const coeff = profile.weights
  const boardDelta = tf.matMul(tf.reshape(x, [PASS, 128]), tf.tensor2d(coeff.slice(0, 128), [128, 1]))
  if (coeff.length === 128) {
    return tf.concat([tf.add(tf.reshape(points, [PASS]), tf.reshape(boardDelta, [PASS])), tf.reshape(pass, [1])])
  }
  const geometry = tf.tensor2d(spatialFeatures(frame, ply, input.actions.at(-1)), [362, 14])
  const adjustment = tf.matMul(geometry, tf.tensor2d(coeff.slice(128, 142), [14, 1]))
  const delta = tf.concat([tf.reshape(boardDelta, [PASS]), tf.tensor1d([coeff[143]])])
  return tf.add(tf.mul(base, 1 + .25 * coeff[142]), tf.add(delta, tf.reshape(adjustment, [362])))
}

let ready: ReturnType<typeof load>
interface Request {id: number, game?: Game, actions?: number[], assets?: Assets}

self.onmessage = async ({data: {id, game, actions, assets}}: MessageEvent<Request>) => {
  try {
    if (assets) ready ??= load(assets)
    const {gl, renderer, encode, policy, lead, profiles} = await ready
    if (gl.isContextLost()) throw Error('GPU connection lost.')
    if (!game) return self.postMessage({id, renderer})
    const state = replay(game)
    const profile = resolveProfile(profiles, game)
    if (actions) {
      const leaves = encode(game, state, actions)
      const leads = await evaluate(() => evaluator ??= loadWeights(lead, leadDigest), leaves)
      if (gl.isContextLost()) throw Error('GPU connection lost.')
      return self.postMessage({id, leads})
    }
    const input = policyInput(game, state, policy.normalizer)
    const result = tf.tidy(() => forward(state.frame, input, game.moves.length, profile))
    try {
      const values = await result.data()
      if (gl.isContextLost()) throw Error('GPU connection lost.')
      const logits = Array.from(values, (x, i) => input.legal[i] ? x : -Infinity)
      self.postMessage({id, logits, input})
    } finally {
      result.dispose()
    }
  } catch (e) {
    self.postMessage({id, error: e instanceof Error ? e.message : String(e)})
  }
}
