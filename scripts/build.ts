// Bundles the TypeScript into dist/app.js, then inlines it and the stylesheet into
// single self-contained pages:
//   dist/v60.html        – the standalone app
//   dist/v60-embed.html  – the same without page chrome, for embedding in a host page
//   dist/site/index.html – the standalone app again, as the only file of the deployed site
// With --watch, rebuilds dist/app.js on every change instead (for index.html).
import { build, context, type BuildOptions } from 'esbuild';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const read = (f: string): string => readFileSync(root + f, 'utf8');
const options: BuildOptions = {
  entryPoints: [`${root}src/app.ts`],
  outfile: `${root}dist/app.js`,
  bundle: true,
  format: 'iife',
  target: 'es2022',
  logLevel: 'info',
};

if (process.argv.includes('--watch')) {
  await (await context(options)).watch();
} else {
  mkdirSync(`${root}dist`, { recursive: true });
  await build(options);
  for (const [name, embed] of [['v60.html', false], ['v60-embed.html', true]] as const) {
    let html = read('index.html');
    if (embed) html = html.replace(/<!-- standalone:start -->[\s\S]*?<!-- standalone:end -->\n?/g, '');
    html = html.replace(/<link rel="stylesheet" href="([^"]+)">/g, (_, href: string) => `<style>\n${read(href)}</style>`);
    html = html.replace(/<script src="([^"]+)"><\/script>/g, (_, src: string) => `<script>\n${read(src).replace(/<\/script/g, '<\\/script')}</script>`);
    writeFileSync(`${root}dist/${name}`, html);
    console.log(`dist/${name}  ${(html.length / 1024).toFixed(1)} kB`);
    // The deployed site is the standalone page alone (npm run deploy).
    if (!embed) {
      mkdirSync(`${root}dist/site`, { recursive: true });
      writeFileSync(`${root}dist/site/index.html`, html);
    }
  }
}
