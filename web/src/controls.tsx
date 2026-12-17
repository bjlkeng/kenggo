import {useEffect, useRef, useState, type ReactNode} from 'react'
import {ArrowRight, ChartNoAxesColumn, Check, ChevronDown, CircleHelp, HardDrive, Shuffle, Target, X} from 'lucide-react'
import {type Color, type Settings, type Style} from './game.ts'

export function Modal({title, close, children}: {title: string, close: () => void, children: ReactNode}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    return () => dialog.close()
  }, [])
  return <dialog ref={ref} onCancel={close} aria-label={title} onClick={e => e.target === ref.current && close()}>
    <section>
      <div className="row"><h2>{title}</h2><button className="icon" aria-label="Close" onClick={close}><X/></button></div>
      {children}
    </section>
  </dialog>
}

export function Banner({title, subtitle}: {title: string, subtitle: string}) {
  return <div className="banner" aria-live="polite">
    <h1>{title}</h1>
    <p>{subtitle}</p>
  </div>
}

export function Stone({color}: {color: Color | 'random'}) {
  return <span className={'stone ' + color} aria-hidden/>
}

interface SetupProps {
  start: (settings: Settings) => void
  color: Color | 'random'
  setColor: (side: Color | 'random') => void
  rank: string
  setRank: (rank: string) => void
  style: Style
  setStyle: (style: Style) => void
  disabled: boolean
}

export function Setup({start, color, setColor, rank, setRank, style, setStyle, disabled}: SetupProps) {
  const [info, show] = useState(false)
  const colors = [['B', 'Black'], ['W', 'White'], ['random', 'Random']] as const
  return <aside className="panel setup">
    <Banner title="New game" subtitle="Play against KengGo"/>
    <div className="options">
      <fieldset>
        <legend>Play as</legend>
        <div className="colors">
          {colors.map(([id, label]) => <button key={id} onClick={() => setColor(id)} aria-pressed={color === id}>
            <Stone color={id}/>{label}
            {color === id && <Check className="check" size={15}/>}
          </button>)}
        </div>
      </fieldset>
      <div>
        <div className="label">
          <label htmlFor="rank">Model level</label>
          <button className="hint" aria-label="About levels" onClick={() => show(true)}><CircleHelp size={16}/></button>
        </div>
        <div className="select">
          <ChartNoAxesColumn size={20}/>
          <select id="rank" value={rank} onChange={e => setRank(e.target.value)}>
            {Array.from({length: 12}, (_, i) => <option key={i} value={(12 - i) + 'k'}>{12 - i}k</option>)}
          </select>
          <ChevronDown size={18}/>
        </div>
        <p className="hint-text">Levels are experimental. Strength is unverified.</p>
      </div>
      <fieldset>
        <legend>Playing style</legend>
        <div className="styles">
          <button aria-pressed={style === 'soft'} onClick={() => setStyle('soft')}><Shuffle/>Varied</button>
          <button aria-pressed={style === 'top'} onClick={() => setStyle('top')}><Target/>Top move</button>
        </div>
        <p className="hint-text">{style === 'soft' ? 'Mixes likely moves for variety.' : 'Always plays the most likely move.'}</p>
      </fieldset>
      <div className="start">
        <button className="primary" disabled={disabled} onClick={() => start({
          human: color === 'random' ? (Math.random() < .5 ? 'B' : 'W') : color, rank, style,
        })}>{disabled ? 'Preparing game…' : 'Start game'}<ArrowRight size={19}/></button>
        <p className="local"><HardDrive size={15}/>Games saved in this browser</p>
      </div>
    </div>
    {info && <Modal title="Opponent levels" close={() => show(false)}>
      <p>Each level changes the rank input to KengGo’s move model. The labels range from 12k to 1k. They describe the games the model learned from. Human playing strength at each level has yet to be verified.</p>
      <p>Varied samples from the model on 40% of turns and takes the top move otherwise. Both styles play without search.</p>
    </Modal>}
  </aside>
}

export const defaults = {
  sound: true, coords: true, numbers: false, confirm: false,
}
export type Prefs = typeof defaults
const labels = {sound: 'Stone sounds', coords: 'Board coordinates', numbers: 'Move numbers', confirm: 'Confirm each placement'}

export function Preferences({prefs, toggle}: {prefs: Prefs, toggle: (key: keyof Prefs) => void}) {
  return (Object.keys(defaults) as (keyof Prefs)[]).map(key =>
    <button className="switch" key={key} role="switch" aria-checked={prefs[key]} onClick={() => toggle(key)}>
      {labels[key]}<span/>
    </button>)
}

let audio: AudioContext | undefined
export function enableSound() {
  if (!window.AudioContext) return
  audio ??= new AudioContext()
  if (audio.state === 'suspended') void audio.resume()
}

export function clickStone(color: Color) {
  if (!audio || audio.state !== 'running') return
  const t = audio.currentTime
  for (const freq of [680, 1220, 1960]) {
    const tone = audio.createOscillator()
    const gain = audio.createGain()
    tone.frequency.value = freq * (color === 'B' ? .92 : 1.05)
    gain.gain.setValueAtTime(.085, t)
    gain.gain.exponentialRampToValueAtTime(.0001, t + .08)
    tone.connect(gain).connect(audio.destination)
    tone.start()
    tone.stop(t + .08)
  }
}
