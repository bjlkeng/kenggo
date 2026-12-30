export function Help({joint, playerMix}: {joint?: boolean, playerMix?: boolean}) {
  return <div className="help">
    <p>Surround more empty space than your opponent. Black moves first. Take turns placing one stone where two lines meet, including along the edges.</p>

    <details>
      <summary>Start a game</summary>
      <p>Choose <strong>Black</strong> to go first, <strong>White</strong> to let KengGo open, or <strong>Random</strong> to let the game pick your color.</p>
      {joint ? <p>Choose a rank input and one of its ten fictional names, or let <strong>Random</strong> pick at game start. Open <strong>Style details</strong> before or during play to see the selected opponent’s habits and match scores. Some players have an optional <strong>Player trial</strong> under Advanced that changes how often they search. Try <strong>Top move</strong> with the same opening to compare profiles without search or sampling. Human playing strength is uncalibrated.</p> :
        <p>Pick a <strong>Model level</strong> from 12k (easier) to 1k (harder). These are approximate KengGo levels. Leave <strong>Calibrated search</strong> on to play with the settings tuned for that level.</p>}
      <p>Choose <strong>Start game</strong>. As Black, you can also start by placing a stone. Use the arrow keys and Enter to play on a focused board.</p>
    </details>

    <details>
      <summary>Captures and turns</summary>
      <p>Stones of the same color touching along a line form a group. Empty points next to a group along the lines are its liberties. Fill its last liberty to capture it. Diagonals don’t count.</p>
      <p>You can’t leave your own group without a liberty or immediately recapture a stone to repeat the previous position (ko).</p>
      <p><strong>Undo</strong> takes back your last move and the reply. Select a move to review it, then choose <strong>Return to game</strong> to continue. <strong>Pass</strong> skips your turn. <strong>Resign</strong> ends the game as a loss.</p>
    </details>

    <details>
      <summary>Playing styles</summary>
      <p>Open <strong>{joint ? 'Advanced' : 'Playing style'}</strong> to change how KengGo chooses moves. Closing the options keeps your choice for this game.</p>
      {playerMix && <p><strong>Player mix</strong> is the default for named and random opponents. It sets how often each player searches, plays the top move or samples a move. The same mix applies against everyone. Scores in Style details refer to this mix. Player trial uses an earlier setting.</p>}
      <p><strong>Search</strong> compares the estimated score after five or eight likely moves. Choose <strong>{joint ? 'Standard' : 'Calibrated'}</strong> to use the same rates for everyone at your chosen level.</p>
      <p>For a fixed search rate, choose <strong>5 candidates</strong> on 50% of turns or <strong>8 candidates</strong> on 85% of turns. KengGo plays its top move on the other turns.</p>
      <p><strong>Top move</strong> always plays the most likely legal move. <strong>Varied</strong> picks from the model’s probabilities on 40% of turns and plays the top move otherwise. Neither uses search.</p>
    </details>

    <details>
      <summary>Board settings</summary>
      <p>Open <strong>Settings</strong> at any time. On a phone, open <strong>Menu</strong> first.</p>
      <p>Turn on <strong>Stone sounds</strong> to hear each placement. Use <strong>Board coordinates</strong> for letters and numbers along the edges, and <strong>Move numbers</strong> for the order stones were played.</p>
      <p><strong>Confirm each placement</strong> lets you preview a move. Tap the point again or choose <strong>Place</strong> to play it. Choose <strong>Cancel</strong> to clear the preview.</p>
    </details>

    <details>
      <summary>Scoring and rank</summary>
      <p>Pass when you’re done. Two passes in a row end play. Under Japanese rules, count surrounded empty points and captured stones. White gets 6.5 points (komi) for going second.</p>
      <p>For a <strong>Manual count</strong>, tap a stone to mark its group dead or alive. Tap an empty point to assign that region to Black, White or neither. <strong>Automatic</strong> restores that region’s suggested owner. <strong>Reset</strong> restores all suggestions.</p>
      {joint ? <p>Scores and resignations in this pilot never affect rank estimates.</p> :
        <p>Scores and resignations count toward your KengGo rank by default. In <strong>History</strong>, check the level and style, then choose <strong>Remove from rank</strong> to leave a game out. <strong>Use game for rank</strong> or <strong>Use count for rank</strong> adds it back. The estimate treats all styles equally.</p>}
    </details>

    <details>
      <summary>Saved games and offline play</summary>
      <p>Open <strong>History</strong> to resume or review a game. The browser saves games on this device.{!joint && ' Deleting a game also removes it from your estimate.'}</p>
      <p>Choose <strong>SGF</strong> to download a game record for another Go viewer. Manual counts stay in this browser.</p>
      <p>On the website, open <strong>About</strong> and wait for <strong>Ready offline</strong>, or save an offline copy. The downloaded game has a separate history.</p>
    </details>
  </div>
}
