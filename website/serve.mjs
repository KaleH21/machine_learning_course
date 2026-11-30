import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const types = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.json': 'application/json', '.pdf': 'application/pdf', '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.gif': 'image/gif', '.avif': 'image/avif' };

export function preview(directory = 'dist', { trailingSlash = true } = {}) {
  const root = path.resolve(directory);
  return createServer(async (request, response) => {
    try {
      if (!['GET', 'HEAD'].includes(request.method)) {
        response.writeHead(405).end();
        return;
      }
      const url = new URL(request.url, 'http://localhost');
      const name = decodeURIComponent(url.pathname);
      let file = path.resolve(root, `.${name}`);
      const relative = path.relative(root, file);
      if (relative.startsWith('..') || path.isAbsolute(relative)) throw new Error('Tệp nằm ngoài thư mục xuất');
      if ((await stat(file)).isDirectory()) {
        const canonical = trailingSlash ? url.pathname.replace(/\/?$/, '/') : (url.pathname.replace(/\/$/, '') || '/');
        if (url.pathname !== canonical) {
          response.writeHead(308, { Location: `${canonical}${url.search}` }).end();
          return;
        }
        file = path.join(file, 'index.html');
      }
      const { size } = await stat(file);
      response.writeHead(200, { 'Content-Type': types[path.extname(file)] ?? 'application/octet-stream', 'Content-Length': size, 'X-Content-Type-Options': 'nosniff' });
      if (request.method === 'HEAD') response.end();
      else createReadStream(file).on('error', () => response.destroy()).pipe(response);
    } catch {
      response.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' }).end('Không tìm thấy trang');
    }
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const port = Number(process.env.PORT ?? 4173);
  preview('dist', { trailingSlash: !process.argv.includes('--vercel') }).listen(port, '127.0.0.1', () => console.log(`http://127.0.0.1:${port}/`));
}
