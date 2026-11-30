export function normalizeCode(value) {
  const match = value.trim().match(/^((?:cv|nlp)?\d+|c)\.(\d+)$/i);
  if (!match) return '';
  const unpad = (part) => part.replace(/^0+(?=\d)/, '');
  return `${unpad(match[1].toLowerCase().replace(/^(cv|nlp)0+(?=\d)/, '$1'))}.${unpad(match[2])}`;
}

export function fold(value) {
  return value.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '').replaceAll('đ', 'd');
}

export function findLessons(index, query) {
  const code = normalizeCode(query);
  const words = fold(query).trim().split(/[^\p{L}\p{N}.]+/u).filter(Boolean);
  if (!words.length) return [];
  return index.filter((entry) => {
    const terms = fold(`${entry.code} ${entry.title}`);
    return (code && entry.code.toLowerCase() === code) || words.every((word) => terms.includes(word));
  }).sort((a, b) => Number(b.code.toLowerCase() === code && !!code) - Number(a.code.toLowerCase() === code && !!code));
}
