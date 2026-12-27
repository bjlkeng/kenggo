import {useLayoutEffect, useRef, useState, type ReactNode} from 'react'
import {ArrowRight, ChartNoAxesColumn, Check, ChevronDown, CircleHelp, GitFork, HardDrive, Shuffle, Target, X} from 'lucide-react'
import {defaultStyle, recipe, styleDetail, styleName, type Color, type Settings, type Style} from './game.ts'
import type {PlayerCard} from './persona.ts'

export function Modal({title, close, children}: {title: string, close: () => void, children: ReactNode}) {
  const ref = useRef<HTMLDialogElement>(null)
  useLayoutEffect(() => {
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

export function PlayerDetails({card, rank}: {card: PlayerCard, rank: string}) {
  const [open, show] = useState(false)
  return <>
    <button className="player-details" aria-haspopup="dialog" onClick={() => show(true)}>
      Style details <CircleHelp size={15}/>
    </button>
    {open && <Modal title={card.name + ' · ' + rank} close={() => show(false)}>
      <div className="player-card">
        <small>Fictional name · 40-game profile · Unrated</small>
        <h3>Opening as Black</h3>
        <p>{card.opening}</p>
        <div className="opening-odds">
          <span>4–4 <b>{card.star}%</b></span>
          <span>3–4 <b>{card.komoku}%</b></span>
        </div>
        <small>First-move probabilities across all corners before search.</small>
        <h3>{card.games ? 'In ' + card.games + ' games with Standard search' : 'In the 40 historical games'}</h3>
        <p>{card.details.join(' ')}</p>
        <table>
          <thead><tr><th>Moves</th><th>{card.name}</th><th>Peers</th></tr></thead>
          <tbody>{card.traits.map(t => <tr key={t.label}>
            <th scope="row">{t.label}</th><td>{t.value}%</td><td>{t.peer}%</td>
          </tr>)}</tbody>
        </table>
        <small>Peers average the other nine profiles at {rank}. Low and high mean lines 1–3 and 5+ in the first 60 moves.
          On moves 21–180, contact means touching an opponent stone. A switch is at least seven lines from the last move.</small>
        {card.scores && <>
          <h3>Engine match scores</h3>
          <small>{card.trial ? 'Player trial' : 'Standard search'} · Both colors · {rank} opponents</small>
          {card.trial && <p>Choose Advanced → Search → Player trial to try this mix. It checks candidates on {(card.trial[2]+card.trial[3])/10}% of turns.</p>}
          <table>
            <thead><tr><th>Opponent</th><th>Games</th><th>Score</th></tr></thead>
            <tbody>{card.scores.map(s => <tr key={s.label}>
              <th scope="row">{s.label}</th><td>{s.n}</td><td>{s.low === s.high ? s.low : s.low + '–' + s.high}%</td>
            </tr>)}</tbody>
          </table>
          <small>Ranges count undecided games as losses or wins. Short series can vary widely. These scores do not establish a human rank.</small>
          <details><summary>How precise are the scores?</summary>
            <p>We replayed each pairing with colors reversed. Resampling those pairs gives these approximate 95% intervals.</p>
            {card.scores.map(s => <p key={s.label}>{s.label} · {s.interval[0]}–{s.interval[1]}%</p>)}
          </details>
        </>}
      </div>
    </Modal>}
  </>
}

interface SetupProps {
  profiles?: import('./persona.ts').Profiles
  profile: string
  setProfile: (profile: string) => void
  start: (settings: Settings) => void
  color: Color | 'random'
  setColor: (side: Color | 'random') => void
  rank: string
  setRank: (rank: string) => void
  style: Style
  setStyle: (style: Style) => void
  disabled: boolean
}

export function Setup({start, color, setColor, rank, setRank, style, setStyle, disabled,
  profiles, profile, setProfile}: SetupProps) {
  const [info, show] = useState(false)
  const [advanced, setAdvanced] = useState(false)
  const searching = style !== 'soft' && style !== 'top'
  const card = profiles?.ranks[rank][profile]?.card
  const trial = card?.trial
  function resetTrial() {
    if (style === 'trial') setStyle(defaultStyle)
  }
  const [, , five, eight] = recipe(defaultStyle, rank)
  const rate = (five + eight) / 10
  const StyleIcon = style === 'soft' ? Shuffle : style === 'top' ? Target : GitFork
  const colors = [['B', 'Black'], ['W', 'White'], ['random', 'Random']] as const
  return <aside className="panel setup">
    <Banner title={profiles?.joint ? 'Joint output pilot' : profiles ? 'Personality pilot' : 'New game'}
      subtitle={profiles?.anonymous ? 'Anonymous histories · Unrated profiles' :
        profiles ? 'Shared styles · Experimental strength' : 'Play against KengGo'}/>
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
          <select id="rank" value={rank} onChange={e => {
            resetTrial()
            setRank(e.target.value)
          }}>
            {Array.from({length: 12}, (_, i) => <option key={i} value={(12 - i) + 'k'}>{12 - i}k</option>)}
          </select>
          <ChevronDown size={18}/>
        </div>
        <p className="hint-text">{profiles?.joint ? 'Rank input only. Playing strength is uncalibrated.' :
          profiles ? 'Rank input only. Styles can change difficulty.' : '12k is easier, 1k harder. Levels are approximate.'}</p>
      </div>
      {profiles && <div className="personality">
        <div className="label"><label htmlFor="profile">Opponent personality</label>
          {card && <PlayerDetails card={card} rank={rank}/>}
        </div>
        <div className="select">
          <select id="profile" value={profile} onChange={e => {
            resetTrial()
            setProfile(e.target.value)
          }}>
            <option value="random">Random</option>
            {!profiles.joint && <option value="">Original · No adaptation</option>}
            {Object.entries(profiles.ranks[rank]).map(([key, p]) =>
              <option key={key} value={key}>{p.card ? p.card.name + ' · ' + p.card.tag : p.label}</option>)}
          </select>
          <ChevronDown size={18}/>
        </div>
        <p className="hint-text">{profile === 'random'
          ? 'You’ll see who you’re playing when the game starts.'
          : card?.opening ?? profiles.ranks[rank][profile]?.detail ?? 'The original KengGo policy, for comparison.'}</p>
      </div>}
      <div className="playing-style" role="group" aria-labelledby="playing-style">
        <div className="label">
          <span id="playing-style">{profiles ? 'Move selection' : 'Playing style'}</span>
          <button className="advanced" aria-expanded={advanced} onClick={() => setAdvanced(!advanced)}>
            Advanced <ChevronDown size={15}/>
          </button>
        </div>
        {advanced ? <div className="styles">
          <button aria-pressed={style === 'soft'} onClick={() => setStyle('soft')}><Shuffle/>Varied</button>
          <button aria-label="Top move" aria-pressed={style === 'top'} onClick={() => setStyle('top')}><Target/><span>Top<span className="long"> move</span></span></button>
          <button aria-pressed={searching} onClick={() => !searching && setStyle(defaultStyle)}><GitFork/>Search</button>
        </div> : <div className="current-style"><StyleIcon size={18}/>{profiles && style === 'tuned' ? 'Standard search' : styleName[style]}</div>}
        {(!advanced || !searching) && <p className="hint-text">{styleDetail(style, rank, trial)}.</p>}
      </div>
      {advanced && searching && <section className="search-settings">
        <div className="select">
          <select aria-label="Search policy" value={style} onChange={e => setStyle(e.target.value as Style)}>
            <option value={defaultStyle}>{profiles ? 'Standard' : 'Calibrated'} · {rate}% of turns</option>
            {trial && <option value="trial">Player trial · {(trial[2] + trial[3]) / 10}% of turns</option>}
            <option value="five">5 candidates · 50% of turns</option>
            <option value="eight">8 candidates · 85% of turns</option>
          </select>
          <ChevronDown size={18}/>
        </div>
        <p className="hint-text">{style === 'trial' ? 'Experimental search frequency for ' + card?.name + '.' :
          style === defaultStyle ? 'Search frequency follows the model level.' : 'Search frequency stays fixed at every level.'}</p>
      </section>}
      <div className="start">
        <button className="primary" disabled={disabled} onClick={() => start({
          human: color === 'random' ? (Math.random() < .5 ? 'B' : 'W') : color, rank, style,
        })}>{disabled ? 'Preparing game…' : 'Start game'}<ArrowRight size={19}/></button>
        <p className="local"><HardDrive size={15}/>Games saved in this browser</p>
      </div>
    </div>
    {info && <Modal title="Opponent levels" close={() => show(false)}>
      {profiles?.joint ?
        <p>The rank input tells KengGo which players’ moves to predict. Each rank has its own ten profiles. Playing strength is uncalibrated.</p> :
        <p>Start at 12k for the easiest setting and move toward 1k for a harder opponent. Each level asks KengGo to predict moves by players at that level. The labels are approximate and haven’t been verified against human ranks.</p>}
      <p>With {profiles ? 'standard' : 'calibrated'} search at {rank}, KengGo compares possible moves on {rate}% of its turns. Choose <strong>Advanced</strong> to try a different style.</p>
      {trial && <p>Player trial changes how often {card?.name} searches. It resets to Standard when you change players or levels.</p>}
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
