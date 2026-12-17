// Line pictograms drawn for this app (24px grid, currentColor), in the style of public signage.
const base = { width: 24, height: 24, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth: 1.8,
  strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true, focusable: 'false' };

export function BinIcon({ kind, size = 28 }) {
  const p = { ...base, width: size, height: size };
  if (kind === 'recyclable') return <svg {...p}><path d="M7.5 9.5 10 5.2a2 2 0 0 1 3.4 0l1.3 2.2" /><path d="m14 4.5.7 3-3 .6" />
    <path d="M18.8 12.5 21 16.3a2 2 0 0 1-1.7 3H17" /><path d="m19.2 21.2-2.2-1.9 2-2.3" /><path d="M8 19.3H4.7a2 2 0 0 1-1.7-3l1.6-2.8" /><path d="m2.4 14.6 2.2-1.3 1.5 2.7" /></svg>;
  if (kind === 'food') return <svg {...p}><path d="M12 7c-3.5-2-7.5.3-7.5 5 0 4.4 3.3 8.5 5.5 8.5.9 0 1.3-.4 2-.4s1.1.4 2 .4c2.2 0 5.5-4.1 5.5-8.5 0-4.7-4-7-7.5-5Z" />
    <path d="M12 7c0-2 1-3.5 3-4" /></svg>;
  if (kind === 'burnable') return <svg {...p}><path d="M12 21c-3.9 0-6.5-2.6-6.5-6.2 0-3.4 2.4-5.3 3.6-8.3.4 1.9 1.4 3 2.4 3.4.2-2.8 1.6-5.4 3.9-6.9-.3 2.6.9 4.4 2.2 6.1 1.1 1.5 1.9 3 1.9 5.2C19.5 18.3 16.4 21 12 21Z" />
    <path d="M12 21c-1.7 0-2.9-1.2-2.9-2.9 0-1.6 1.1-2.6 2.1-3.8.3 1 .9 1.6 1.6 1.8.3-.9.8-1.6 1.5-2.1.5 1.4 1.6 2.4 1.6 4.1C15.9 19.8 14.2 21 12 21Z" /></svg>;
  if (kind === 'blocked') return <svg {...p}><circle cx="12" cy="12" r="8.5" /><path d="m6 6 12 12" /></svg>;
  if (kind === 'other') return <svg {...p}><path d="M4 6.5h16" /><path d="M9.5 6.5V4.8c0-.7.5-1.3 1.2-1.3h2.6c.7 0 1.2.6 1.2 1.3v1.7" />
    <path d="m6 6.5 1 13a1.6 1.6 0 0 0 1.6 1.5h6.8a1.6 1.6 0 0 0 1.6-1.5l1-13" /><path d="M10 10.5v6.5M14 10.5v6.5" /></svg>;
  return <svg {...p}><path d="M10.3 3.9 2.6 17.4A2 2 0 0 0 4.3 20.4h15.4a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" /><path d="M12 9.5v4.5" /><path d="M12 17.2h.01" /></svg>;
}

export function CameraIcon({ size = 22 }) {
  return <svg {...base} width={size} height={size}><path d="M4 8.5A1.5 1.5 0 0 1 5.5 7h2.1l1.4-2h6l1.4 2h2.1A1.5 1.5 0 0 1 20 8.5v9A1.5 1.5 0 0 1 18.5 19h-13A1.5 1.5 0 0 1 4 17.5Z" /><circle cx="12" cy="12.8" r="3.4" /></svg>;
}

export function PhotoIcon({ size = 22 }) {
  return <svg {...base} width={size} height={size}><rect x="3.5" y="5" width="17" height="14" rx="1.5" /><circle cx="9" cy="10" r="1.6" /><path d="m20.5 16-4.6-4.6L7 19" /></svg>;
}

export function MenuIcon({ size = 22 }) {
  return <svg {...base} width={size} height={size}><path d="M4 7h16M4 12h16M4 17h16" /></svg>;
}

export function CloseIcon({ size = 22 }) {
  return <svg {...base} width={size} height={size}><path d="m6 6 12 12M18 6 6 18" /></svg>;
}

export function LocateIcon({ size = 20 }) {
  return <svg {...base} width={size} height={size}><path d="M12 21s-6.5-5.6-6.5-11a6.5 6.5 0 0 1 13 0c0 5.4-6.5 11-6.5 11Z" /><circle cx="12" cy="10" r="2.3" /></svg>;
}

export function LeafIcon({ size = 22 }) {
  return <svg {...base} width={size} height={size}><path d="M5 19c0-8 5.5-13.5 15-14-.4 9.6-6 15-14 15" /><path d="M5 19c3-4.5 6.5-7.5 10-9.5" /></svg>;
}

export function TruckIcon({ size = 22 }) {
  return <svg {...base} width={size} height={size}><path d="M3 6.5h10.5v9.5H3z" /><path d="M13.5 9.5h3.8l2.7 3.2V16h-6.5" />
    <circle cx="7" cy="17.5" r="1.7" /><circle cx="16.8" cy="17.5" r="1.7" /><path d="M6 9.5v3.5M9 9.5v3.5" /></svg>;
}

export function WaveIcon({ size = 22 }) {
  return <svg {...base} width={size} height={size}><path d="M2.5 9c2.4 0 2.4-2 4.8-2s2.4 2 4.7 2 2.4-2 4.8-2 2.3 2 4.7 2" />
    <path d="M2.5 14c2.4 0 2.4-2 4.8-2s2.4 2 4.7 2 2.4-2 4.8-2 2.3 2 4.7 2" /><path d="M2.5 19c2.4 0 2.4-2 4.8-2s2.4 2 4.7 2 2.4-2 4.8-2 2.3 2 4.7 2" /></svg>;
}
