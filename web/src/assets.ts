export interface Binary {
  sha256: string
  data: string
}
export interface Model extends Binary {
  shapes: Record<string, number[]>
}
export interface Assets {
  profiles?: import('./persona.ts').Profiles
  policy: Model & {checkpoint: string, normalizerHash: string, normalizer: {mean: number[], scale: number[]}}
  lead: Model & {model: string}
  features: Binary
  licenses: string
}

const embedded = document.getElementById('assets')!
export const assets: Assets = JSON.parse(embedded.textContent!)
embedded.remove()
export const local = location.protocol === 'file:'
export const icon = document.querySelector<HTMLLinkElement>('link[rel=icon]')!.href
export const licenses = local
  ? URL.createObjectURL(new Blob([assets.licenses], {type: 'text/plain;charset=utf-8'}))
  : './licenses.txt'

export async function prepareOffline() {
  const registration = await navigator.serviceWorker.register('./sw.js')
  const installing = registration.installing
  if (installing && !registration.active) {
    await new Promise<void>((resolve, reject) => {
      const check = () => {
        if (installing.state === 'activated') resolve()
        if (installing.state === 'redundant') reject()
      }
      installing.addEventListener('statechange', check)
      check()
    })
  }
  await navigator.serviceWorker.ready
  if (!await caches.match('./')) throw Error('No offline copy.')
}

export function saveFile(file: Blob, name: string) {
  const link = document.createElement('a')
  const url = URL.createObjectURL(file)
  link.href = url
  link.download = name
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 30000)
}

export async function saveCopy() {
  const cached = await caches.match('./')
  if (!cached) throw Error('No offline copy.')
  saveFile(await cached.blob(), 'KengGo.html')
}
