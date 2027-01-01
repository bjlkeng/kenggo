import {useLayoutEffect, useRef, useState, type ReactNode} from 'react'
import {ChevronDown, ChevronLeft, ChevronRight, CircleHelp, X} from 'lucide-react'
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
          {card.matched && card.check ? <>
            <small>Player mix · {card.check.source} · Both colors · {rank} opponents</small>
            <p>{styleDetail('matched', rank, card.matched)}</p>
            <p>{card.check.inside ? 'Both scores fell inside the 40–60% target.' :
              'This mix missed the 40–60% target against at least one engine.'}</p>
            {card.check.field && <p>Against all 11 opponents at this level, {card.name} scored {card.check.field.low}
              {card.check.field.low !== card.check.field.high && '–' + card.check.field.high}%.
              Each opponent counts equally across {card.check.field.n} games.</p>}
            {card.check.field?.interval && <p>The 95% interval against all 11 opponents was
              {' '}{card.check.field.interval.join('–')}%. It includes 50%.</p>}
          </> : <>
            <small>{card.trial ? 'Player trial' : 'Standard search'} · Both colors · {rank} opponents</small>
            {card.trial && <p>Choose Advanced → Search → Player trial to try this mix. It checks candidates on {(card.trial[2]+card.trial[3])/10}% of turns.</p>}
          </>}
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

const levels = Array.from({length: 12}, (_, i) => (12 - i) + 'k')

interface SetupProps {
  profiles?: import('./persona.ts').Profiles
  playerMix: boolean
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
  profiles, playerMix, profile, setProfile}: SetupProps) {
  const [info, show] = useState(false)
  const [advanced, setAdvanced] = useState(false)
  const searching = style !== 'soft' && style !== 'top'
  const card = profiles?.ranks[rank][profile]?.card
  const trial = card?.trial
  const mixDetail = card?.matched ? styleDetail('matched', rank, card.matched) :
    'Each named opponent uses its own move settings.'
  function resetTrial() {
    if (style === 'trial') setStyle(defaultStyle)
  }
  const [, , five, eight] = recipe(defaultStyle, rank)
  const rate = (five + eight) / 10
  const level = levels.indexOf(rank)
  function chooseLevel(value: string) {
    resetTrial()
    setRank(value)
  }
  const colors = [['B', 'Black'], ['W', 'White'], ['random', 'Random']] as const
  const styleLabel = profiles && style === 'tuned' ? 'Standard search' : styleName[style]
  return <aside className="setup">
    {profiles ? <Banner title={profiles.joint ? 'Joint output pilot' : 'Personality pilot'}
      subtitle={profiles.anonymous ? 'Anonymous histories · Unrated profiles' : 'Shared styles · Experimental strength'}/>
      : <h1 className="new-title">New game</h1>}
    <div className="options">
      <fieldset>
        <legend>Play as</legend>
        <div className="colors">
          {colors.map(([id, label]) => <button key={id} onClick={() => setColor(id)} aria-pressed={color === id}>
            <Stone color={id}/>{label}
          </button>)}
        </div>
      </fieldset>
      <div className="level-row">
        <div>
          <label htmlFor="rank">Model level</label>
          <button className="hint" aria-label="About levels" title="About levels" aria-haspopup="dialog" onClick={() => show(true)}><CircleHelp size={15}/></button>
        </div>
        <div className="stepper">
          <button aria-label="Previous level" disabled={level === 0} onClick={() => chooseLevel(levels[level - 1])}>
            <ChevronLeft/>
          </button>
          <select id="rank" value={rank} onChange={e => chooseLevel(e.target.value)}>
            {levels.map(value => <option key={value}>{value}</option>)}
          </select>
          <button aria-label="Next level" disabled={level === levels.length - 1} onClick={() => chooseLevel(levels[level + 1])}>
            <ChevronRight/>
          </button>
        </div>
      </div>
      {profiles && <p className="hint-text">{profiles.joint ? 'Rank input only. Playing strength is uncalibrated.' :
        'Rank input only. Styles can change difficulty.'}</p>}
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
      <div className="playing-style">
        <button className="advanced" aria-expanded={advanced} onClick={() => setAdvanced(!advanced)}>
          <span aria-hidden={!!profiles}>{profiles?.joint ? 'Move selection' : 'Playing style'}</span>
          <span>{profiles ? 'Advanced' : styleLabel}<ChevronDown size={18}/></span>
        </button>
        {advanced && <div className="styles" role="group" aria-label="Move selection">
          <button aria-pressed={style === 'soft'} onClick={() => setStyle('soft')}>Varied</button>
          <button aria-pressed={style === 'top'} onClick={() => setStyle('top')}>Top move</button>
          <button aria-pressed={searching} onClick={() => !searching && setStyle(defaultStyle)}>Search</button>
        </div>}
        {profiles && !advanced && <strong>{styleLabel}</strong>}
        {(advanced ? !searching : profiles) && <p className="hint-text">{style === 'matched' ? mixDetail : styleDetail(style, rank, trial) + '.'}</p>}
      </div>
      {advanced && searching && <section className="search-settings">
        <div className="select">
          <select aria-label="Search policy" value={style} onChange={e => setStyle(e.target.value as Style)}>
            {playerMix && profile !== 'default' && <option value="matched">Player mix</option>}
            <option value={defaultStyle}>{profiles ? 'Standard' : 'Calibrated'} · {rate}% of turns</option>
            {trial && <option value="trial">Player trial · {(trial[2] + trial[3]) / 10}% of turns</option>}
            <option value="five">5 candidates · 50% of turns</option>
            <option value="eight">8 candidates · 85% of turns</option>
          </select>
          <ChevronDown size={18}/>
        </div>
        <p className={style === 'matched' ? 'hint-text player-mix' : 'hint-text'}>{style === 'matched' ? mixDetail :
          style === 'trial' ? (playerMix ? 'Earlier search setting for ' : 'Experimental search frequency for ') + card?.name + '.' :
          style === defaultStyle ? 'Search frequency follows the model level.' : 'Search frequency stays fixed at every level.'}</p>
      </section>}
      <div className="start">
        <button className="primary" disabled={disabled} onClick={() => start({
          human: color === 'random' ? (Math.random() < .5 ? 'B' : 'W') : color, rank, style,
        })}>{disabled ? 'Preparing game…' : 'Start game'}</button>
        <p className="local">{color === 'B' && !disabled ? 'Or place a black stone on the board to start.' : 'Games are saved in this browser.'}</p>
      </div>
    </div>
    {info && <Modal title="Opponent levels" close={() => show(false)}>
      {profiles?.joint ?
        <p>The rank input tells KengGo which players’ moves to predict. Each rank has its own ten profiles. Playing strength is uncalibrated.</p> :
        <p>Start at 12k for the easiest setting and move toward 1k for a harder opponent. Each level asks KengGo to predict moves by players at that level. The labels are approximate and haven’t been verified against human ranks.</p>}
      <p>With {profiles ? 'standard' : 'calibrated'} search at {rank}, KengGo compares possible moves on {rate}% of its turns. Open <strong>{profiles ? 'Advanced' : 'Playing style'}</strong> to try a different style.</p>
      {playerMix && <p>Player mix varies search and sampling by personality. Style details shows its results against two engines at the same rank input.</p>}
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
