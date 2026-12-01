export const vercelBuild = process.argv.includes('--vercel');

export function href(from, to) {
  const [target, fragment] = to.split('#');
  const hash = fragment ? `#${fragment}` : '';
  if (vercelBuild) return (target.replace(/\/$/, '') || '/') + hash;

  const origin = from.split('/').filter(Boolean);
  const destination = target.split('/').filter(Boolean);
  let shared = 0;
  while (shared < origin.length && origin[shared] === destination[shared]) shared++;
  const relative = [...origin.slice(shared).map(() => '..'), ...destination.slice(shared)].join('/');
  const suffix = target.endsWith('/') ? '/' : '';
  return relative ? relative + suffix + hash : './' + hash;
}
