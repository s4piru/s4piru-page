// Builds ../../blog/saplex-ja/index.html (served at s4piru.org/blog/saplex-ja/)
// from article.md, the Notion page exported as Markdown.
// Usage: npm ci && node build.mjs
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import MarkdownIt from 'markdown-it';

const TITLE = 'saplex-ja';
const HEADLINE =
  'saplex-ja: a Japanese spoken dialogue model that listens while it speaks, built cheaply and reasonably smart';
const DESCRIPTION =
  'How saplex-ja, a Japanese full-duplex spoken dialogue model, was built by adding small trained parts to a frozen LLM: mechanism, data, evaluation, costs and known problems.';

const here = path.dirname(fileURLToPath(import.meta.url));
const outDir = path.join(here, '../../blog/saplex-ja');

let src = fs.readFileSync(path.join(here, 'article.md'), 'utf8');

// Notion-specific blocks -> plain HTML that markdown-it passes through.
src = src
  .replace(/^<table-of-contents[ \t]*\/>[ \t]*$/m, '')
  .replace(/^<callout[^>]*>[ \t]*$/gm, '<aside class="callout">\n')
  .replace(/^<\/callout>[ \t]*$/gm, '\n</aside>\n');

const md = new MarkdownIt({ html: true, linkify: false, typographer: false });
const esc = md.utils.escapeHtml;

// Mermaid blocks become <pre class="mermaid">, drawn in the browser by mermaid.js.
const defaultFence = md.renderer.rules.fence;
md.renderer.rules.fence = (tokens, idx, options, env, self) => {
  const t = tokens[idx];
  if (t.info.trim() === 'mermaid') {
    return `<figure class="diagram"><pre class="mermaid">${esc(t.content)}</pre></figure>\n`;
  }
  return defaultFence(tokens, idx, options, env, self);
};

// Wide tables scroll inside their own box.
md.renderer.rules.table_open = () => '<div class="table-wrap"><table>\n';
md.renderer.rules.table_close = () => '</table></div>\n';

// External links open in a new tab.
md.renderer.rules.link_open = (tokens, idx, options, env, self) => {
  const href = tokens[idx].attrGet('href') || '';
  if (/^https?:/.test(href)) {
    tokens[idx].attrSet('target', '_blank');
    tokens[idx].attrSet('rel', 'noopener');
  }
  return self.renderToken(tokens, idx, options);
};

// Headings: "#" -> h2, "##" -> h3 (h1 is the page title), with ids for the contents list.
const toc = [];
const used = new Set();
const slug = (s) => {
  let base =
    s.toLowerCase().replace(/<[^>]+>/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'section';
  let id = base;
  for (let n = 2; used.has(id); n++) id = `${base}-${n}`;
  used.add(id);
  return id;
};
md.core.ruler.push('headings', (state) => {
  const tk = state.tokens;
  for (let i = 0; i < tk.length; i++) {
    if (tk[i].type !== 'heading_open') continue;
    const level = Number(tk[i].tag.slice(1));
    const text = tk[i + 1].children
      .filter((c) => c.type === 'text' || c.type === 'code_inline')
      .map((c) => c.content)
      .join('');
    const id = slug(text);
    const tag = `h${Math.min(level + 1, 6)}`;
    tk[i].tag = tag;
    tk[i + 2].tag = tag;
    tk[i].attrSet('id', id);
    if (level <= 2) toc.push({ level, text, id });
  }
});

const body = md.render(src);

// Contents list: top-level sections with their subsections nested.
let tocHtml = '<ol class="toc-list">\n';
let open = false;
let sub = false;
for (const h of toc) {
  if (h.level === 1) {
    if (sub) tocHtml += '</ol>';
    if (open) tocHtml += '</li>\n';
    tocHtml += `<li><a href="#${h.id}">${esc(h.text)}</a>`;
    open = true;
    sub = false;
  } else {
    if (!sub) tocHtml += '<ol>';
    sub = true;
    tocHtml += `<li><a href="#${h.id}">${esc(h.text)}</a></li>`;
  }
}
if (sub) tocHtml += '</ol>';
if (open) tocHtml += '</li>\n';
tocHtml += '</ol>';

const page = fs
  .readFileSync(path.join(here, 'template.html'), 'utf8')
  .replaceAll('{{TITLE}}', esc(TITLE))
  .replaceAll('{{HEADLINE}}', esc(HEADLINE))
  .replaceAll('{{DESCRIPTION}}', esc(DESCRIPTION))
  .replace('{{TOC}}', () => tocHtml)
  .replace('{{BODY}}', () => body);

fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(path.join(outDir, 'index.html'), page);
console.log(`blog/saplex-ja/index.html written: ${toc.length} headings, ${(page.length / 1024).toFixed(0)} KB`);
