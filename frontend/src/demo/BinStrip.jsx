import { BIN_META, BIN_ORDER } from './logic.mjs';
import { BinIcon } from './icons.jsx';

const DANANG_BINS = BIN_ORDER.map((id) => ({ id, name_vi: BIN_META[id].name, law: BIN_META[id].law, hint: BIN_META[id].hint,
  kind: id === 'hazardous' ? 'hazard' : 'normal' }));

/** Pictogram for any city's bin, from its id and kind. */
function iconFor(bin) {
  if (BIN_META[bin.id]) return bin.id;
  if (bin.kind === 'hazard' || bin.kind === 'caution') return 'hazardous';
  if (bin.kind === 'not_collected' || bin.id === 'not_at_station') return 'blocked';
  if (/recycl|paper|pet|bottle|can|metal|cloth|appliance/.test(bin.id)) return 'recyclable';
  if (bin.id === 'burnable') return 'burnable';
  return 'other';
}

/** The city's bins as signage plates. A plate fills when an object of the photo goes there.
 *  No per-bin colours: colours must not suggest an official scheme the city has not published.
 *  onlyActive: after a photo, show just the bins that received something (Japanese cities have 11-15). */
export default function BinStrip({ city = null, tally = null, onlyActive = false }) {
  const bins = city && city.id !== 'danang' ? city.bins : DANANG_BINS.map((b) => ({ ...b, ...(city?.bins?.find((x) => x.id === b.id) || {}), name_vi: b.name_vi }));
  const shown = onlyActive ? bins.filter((b) => (tally?.[b.id] || 0) > 0) : bins;
  const many = bins.length > 4;
  if (!shown.length) return null;
  return <ol className={`bins${many ? ' bins-many' : ''}`} aria-label={`Các thùng của ${city?.name_vi || 'Đà Nẵng'}`}>
    {shown.map((bin) => {
      const count = tally?.[bin.id] || 0;
      return <li key={bin.id} className={`bin kind-${bin.kind || 'normal'}${count > 0 ? ' on' : ''}`}>
        <BinIcon kind={iconFor(bin)} size={many ? 24 : 30} />
        <span className="bin-name">{bin.name_vi}</span>
        <span className="bin-law">{bin.law || bin.name_local}</span>
        {!tally && bin.hint && <span className="bin-hint">{bin.hint}</span>}
        {tally && <span className="bin-count" aria-label={`${count} vật`}>{count}</span>}
      </li>;
    })}
  </ol>;
}
