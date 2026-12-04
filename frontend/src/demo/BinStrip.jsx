import { BIN_META, BIN_ORDER } from './logic.mjs';
import { BinIcon } from './icons.jsx';

/** The four legal bins as signage plates. A plate fills when an object of the photo goes there.
 *  No per-bin colours: Da Nang has no published bin-colour rule, so colour must not suggest one. */
export default function BinStrip({ tally = null, compact = false }) {
  return <ol className={`bins${compact ? ' bins-compact' : ''}`} aria-label="Bốn nhóm thùng theo Luật Bảo vệ môi trường 2020">
    {BIN_ORDER.map((kind) => {
      const count = tally?.[kind] || 0;
      const on = count > 0;
      return <li key={kind} className={`bin bin-${kind}${on ? ' on' : ''}`}>
        <BinIcon kind={kind} size={compact ? 22 : 30} />
        <span className="bin-name">{BIN_META[kind].name}</span>
        {!compact && <span className="bin-law">{BIN_META[kind].law}</span>}
        {!compact && !tally && <span className="bin-hint">{BIN_META[kind].hint}</span>}
        {tally && <span className="bin-count" aria-label={`${count} vật`}>{count}</span>}
      </li>;
    })}
  </ol>;
}
