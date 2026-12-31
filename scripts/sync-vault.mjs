// Syncs published content from the Obsidian vault (a separate git repo) into
// src/content/*, so Astro's glob() loader can pick it up like any other
// local content collection. Runs automatically before `astro build` (see
// package.json) and on start/vault changes during `astro dev` (see
// vault-sync-integration.mjs) — there's nothing to do by hand.
import fs from "node:fs";
import path from "node:path";
import { VAULT_ROOT } from "./vault-path.mjs";
import { relateNotes } from "./related-notes.mjs";
import { slug as slugHeading } from "github-slugger";

// Outputs are written only when their content changed, and stale ones are
// pruned at the end, so a resync during `astro dev` touches just what moved
// instead of flooding Vite's watcher with a full rewrite.
const written = new Set();
function writeIfChanged(file, data) {
  written.add(path.resolve(file));
  try {
    if (fs.readFileSync(file).equals(Buffer.from(data))) return;
  } catch {}
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, data);
}
function pruneUnwritten(dir) {
  if (!fs.existsSync(dir)) return;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.resolve(dir, entry.name);
    if (entry.isDirectory()) {
      pruneUnwritten(full);
      if (fs.readdirSync(full).length === 0) fs.rmdirSync(full);
    } else if (!written.has(full)) {
      fs.rmSync(full);
    }
  }
}

const VAULT = path.join(VAULT_ROOT, "content");

function parseFrontmatter(raw) {
  const match = raw.match(/^---\n([\s\S]*?)\n---/);
  if (!match) return null;
  const lines = match[1].split("\n");
  const data = {};
  let currentKey = null;
  for (const line of lines) {
    const listMatch = line.match(/^\s*-\s*(.+)$/);
    if (listMatch && currentKey) {
      if (!Array.isArray(data[currentKey])) data[currentKey] = [];
      data[currentKey].push(listMatch[1].trim());
      continue;
    }
    const kvMatch = line.match(/^([^:]+):\s*(.*)$/);
    if (kvMatch) {
      const key = kvMatch[1].trim();
      const value = kvMatch[2].trim();
      currentKey = key;
      if (value === "") {
        data[key] = undefined; // will become array via following list items
      } else {
        let v = value;
        if (key === "comment") {
          // Only strip one layer of YAML quoting (whichever quote char the
          // vault note used to wrap the value, chosen to avoid escaping
          // whatever literal quote marks are already inside). Don't loop:
          // an intentional quoted line inside the comment (e.g. a quote
          // wrapped in the *other* quote char) must survive.
          const quoted = v.match(/^"(.*)"$|^'(.*)'$/);
          if (quoted) v = quoted[1] ?? quoted[2];
        } else {
          let quoted;
          while ((quoted = v.match(/^"(.*)"$|^'(.*)'$/))) {
            v = quoted[1] ?? quoted[2];
          }
        }
        data[key] = v;
      }
    }
  }
  const body = raw.slice(match[0].length).replace(/^\n+/, "");
  return { fm: data, body };
}

// Vault folders like book/ and film/ are treated as flat: any subfolder the
// vault app creates inside them (e.g. book/reading/, film/watching/) is
// walked too, but only the filename is kept, never the subfolder path.
function listMarkdownFiles(dir) {
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...listMarkdownFiles(fullPath));
    } else if (entry.isFile() && entry.name.endsWith(".md")) {
      results.push(fullPath);
    }
  }
  return results;
}

// Today's date in Korea as YYYY-MM-DD. `created` is a Korean calendar date, so
// comparing it as a UTC timestamp would hide same-day entries until 09:00 KST.
const today = new Intl.DateTimeFormat("sv-SE", { timeZone: "Asia/Seoul" }).format(new Date());

function readCollection(folder, { requireRating = false, minYear = 2000 } = {}) {
  const dir = path.join(VAULT, folder);
  const files = listMarkdownFiles(dir);

  const entries = [];
  for (const filePath of files) {
    const raw = fs.readFileSync(filePath, "utf-8");
    const parsed = parseFrontmatter(raw);
    if (!parsed) continue;
    const { fm, body } = parsed;
    if (!fm.created) continue;
    if (new Date(fm.created).getFullYear() < minYear) continue;
    if (fm.created.slice(0, 10) > today) continue;
    if (requireRating && !(Number(fm.rating) > 0)) continue;
    entries.push({ file: path.basename(filePath), fm, body });
  }
  return entries.sort((a, b) => new Date(b.fm.created) - new Date(a.fm.created));
}

function readPublishedCollection(folder) {
  const dir = path.join(VAULT, folder);
  const files = listMarkdownFiles(dir);

  const entries = [];
  for (const filePath of files) {
    const raw = fs.readFileSync(filePath, "utf-8");
    const parsed = parseFrontmatter(raw);
    if (!parsed) continue;
    const { fm, body } = parsed;
    if (!fm.created) continue;
    if (fm.publish !== "true") continue;
    entries.push({ file: path.basename(filePath), fm, body });
  }
  return entries.sort((a, b) => new Date(b.fm.created) - new Date(a.fm.created));
}

function slugify(str) {
  const slug = str
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 80);
  return slug || "untitled";
}

function makeSlugger() {
  const used = new Set();
  return (title) => {
    const base = slugify(title);
    let slug = base;
    let n = 2;
    while (used.has(slug)) {
      slug = `${base}-${n++}`;
    }
    used.add(slug);
    return slug;
  };
}

// Promotes single-line $$formula$$ into a genuine multi-line $$ block, which
// is the only form remark-math renders in KaTeX display (centered) mode.
// The prefix also carries any "> " blockquote markers, so a formula inside a
// (foldable) callout stays inside it.
function normalizeMathBlocks(body) {
  return body.replace(/^([ \t>]*)\$\$(.+)\$\$[ \t]*$/gm, "$1$$$$\n$1$2\n$1$$$$");
}

const IMAGE_EXT_RE = /\.(png|jpe?g|gif|svg|webp)$/i;

// macOS's filesystem is case-insensitive, so a vault folder/file whose case
// drifted from the note's title/filename (e.g. Obsidian creating "deep &
// cross network" for a note titled "Deep & Cross Network") still resolves
// locally — but silently fails on the case-sensitive Linux runner that CI
// builds run on, leaving the raw ![[...]] embed unresolved in production.
// These two helpers do the same directory/file lookups case-insensitively so
// local and CI behavior match.
const ASSETS_ROOT = path.join(VAULT_ROOT, "assets");
let assetDirsByLowerName;
function resolveAssetDir(name) {
  if (!assetDirsByLowerName) {
    assetDirsByLowerName = new Map();
    for (const entry of fs.readdirSync(ASSETS_ROOT, { withFileTypes: true })) {
      if (entry.isDirectory()) assetDirsByLowerName.set(entry.name.toLowerCase(), entry.name);
    }
  }
  const real = assetDirsByLowerName.get(name.toLowerCase());
  return real ? path.join(ASSETS_ROOT, real) : null;
}
function findFileCaseInsensitive(dir, filename) {
  const direct = path.join(dir, filename);
  if (fs.existsSync(direct)) return direct;
  const lower = filename.toLowerCase();
  const match = fs.readdirSync(dir).find((f) => f.toLowerCase() === lower);
  return match ? path.join(dir, match) : null;
}

// Resolves ![[filename|width]] image embeds: copies the referenced asset from
// the vault's assets/ folder into public/<kind>/<slug>/, and rewrites the
// embed into a raw <img> tag (Astro's markdown pipeline passes raw HTML
// through, so the width hint survives).
//
// The attachment folder is named after the *title* for most notes, but posts
// use a short English slug as their filename while keeping the attachment
// folder under the original (often Korean) title — and some notes have had
// their title edited without renaming the file, leaving the folder matching
// only the filename. `names` is the ordered list of candidate folder names
// to try — normally just [title, filename], but a note being inlined via
// ![[..]] also carries the host note's own names, since Obsidian resolves
// ![[img]] by a vault-wide filename search and an image referenced from an
// embedded note is often actually sitting in the folder of whichever note
// first pasted it.
//
// Only embeds with an image extension are touched here — a bare ![[Title]]
// embed (no extension) is a note transclusion, handled by resolveEmbeds.
function resolveImages(body, kind, slug, names) {
  const candidateDirs = [...new Set(names)].map(resolveAssetDir).filter(Boolean);
  const publicDir = path.join("public", kind, slug);
  const withImages = body.replace(/!\[\[([^|\]]+)(?:\|(\d+))?\]\]/g, (whole, filename, width) => {
    if (!IMAGE_EXT_RE.test(filename.trim())) return whole;
    // the embed text is sometimes a bare filename and sometimes a full
    // "assets/<title>/..." path (Obsidian writes either depending on vault
    // settings) — assets always live flat under their folder, so only the
    // basename matters regardless of which form was written.
    const baseFilename = path.basename(filename);
    const srcPath = candidateDirs
      .map((dir) => findFileCaseInsensitive(dir, baseFilename))
      .find(Boolean);
    if (!srcPath) return whole;
    writeIfChanged(path.join(publicDir, baseFilename), fs.readFileSync(srcPath));
    const widthAttr = width ? ` width="${width}"` : "";
    return `<img src="/${kind}/${slug}/${baseFilename}"${widthAttr} alt="" />`;
  });
  // A caption is written as one line wrapped in underscores (_caption_) right
  // after the image — blank lines between are fine; anything else after an
  // image is ordinary body. Mark the image so the stylesheet can target only
  // real captions (img.captioned + p): in the rendered HTML a caption is just
  // the next <p>, indistinguishable from body text. "> " markers are skipped
  // so this also works inside a callout.
  const captionsMarked = withImages.replace(
    /<img([^>]*)\/>(?=[ \t]*\n(?:[ \t]*(?:>[ \t]*)*\n)*[ \t]*(?:>[ \t]*)*_(?!_)[^\n]*[^_\s]_[ \t]*$)/gm,
    (_, attrs) => `<img class="captioned"${attrs}/>`,
  );
  // an <img> HTML block absorbs any immediately-following line as raw HTML
  // (no blank line = same block in CommonMark) — force a blank line after so
  // a caption paragraph right below it still parses as markdown. Inside a
  // callout the blank line repeats the "> " markers, or it would end the
  // blockquote right after the image.
  return captionsMarked.replace(/^(.*<img[^>]*\/>)\n(?!\n)/gm, (_, line) => {
    const quote = line.match(/^[ \t]*(?:>[ \t]*)*/)[0].trimEnd();
    return `${line}\n${quote}\n`;
  });
}

// Extracts one section (a heading and everything under it, up to the next
// heading of the same or shallower level) out of a body of markdown, by
// exact heading-text match. Returns null if no heading matches.
function extractSection(body, heading) {
  const lines = body.split("\n");
  const headingRe = /^(#{1,6})\s+(.*)$/;
  let startIdx = -1;
  let level = 0;
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(headingRe);
    if (m && m[2].trim() === heading) {
      startIdx = i;
      level = m[1].length;
      break;
    }
  }
  if (startIdx === -1) return null;
  let endIdx = lines.length;
  for (let i = startIdx + 1; i < lines.length; i++) {
    const m = lines[i].match(headingRe);
    if (m && m[1].length <= level) {
      endIdx = i;
      break;
    }
  }
  return lines.slice(startIdx, endIdx).join("\n").trim();
}

// Splits a wikilink/embed target into the note it names and an optional
// heading. Obsidian writes the note part as a bare filename, a title, or (with
// "absolute path in vault" link format) a vault-relative path, sometimes with
// a .md extension — all of them reduce to the filename, which is what linkMap
// and embedMap are keyed by. Nested headings ("Note#H2#H3") point at the last
// one, and an empty note part ("#Heading") means the current note.
function parseLinkTarget(target) {
  const [notePart, ...headings] = target.split("#");
  const key = notePart.trim().split("/").pop().replace(/\.md$/i, "").trim();
  const heading = headings.length ? headings[headings.length - 1].trim() || null : null;
  return { key, heading };
}

// The id Astro gives a heading: github-slugger over the heading's rendered
// text, so inline markdown (emphasis, code, links) is stripped first.
function headingAnchor(heading) {
  const text = heading
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/[*_`~]/g, "");
  return slugHeading(text);
}

function escapeHtml(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// Resolves ![[Title]] / ![[Title#Heading]] note-transclusion embeds by
// inlining the target's own content in place — the closest equivalent to
// Obsidian's live transclusion, since the site has no per-block embed
// rendering of its own. Works for a title from any published collection
// (books/notes/posts): a #Heading suffix extracts just that section,
// otherwise the whole body is inlined. The target's own images are
// resolved against the host page's kind/slug,
// falling back to the host note's own asset folder for any image the
// target's folder doesn't have (Obsidian resolves ![[img]] by a vault-wide
// filename search, so an image referenced from an embedded note is often
// actually sitting in whichever note first pasted it). Anything that
// doesn't match a known title falls back to plain display text.
//
// When the embed is the sole content of its own line, the inlined content
// is boxed as a raw <div class="embed"> (Astro's markdown passes block-level
// HTML through untouched, the same trick resolveImages relies on for <img>)
// with a link back to the source note tucked in its bottom-right corner —
// so a reader can always tell an excerpt apart from the surrounding note and
// jump to where it came from. An embed used inline mid-sentence/mid-line is
// left as plain inlined text so it doesn't break the surrounding paragraph.
function resolveEmbeds(body, kind, slug, hostNames, depth = 0) {
  if (depth > 5) return body;
  return body.replace(
    /!\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g,
    (whole, target, alias, offset, full) => {
      if (IMAGE_EXT_RE.test(target.trim())) return whole;
      const { key, heading } = parseLinkTarget(target);
      const display = (alias ?? key).trim();

      const entry = embedMap.get(key);
      if (!entry) return display;

      const names = [entry.title, path.basename(entry.file, ".md"), ...hostNames];
      let content = resolveImages(entry.body, kind, slug, names);
      if (heading) {
        const section = extractSection(content, heading);
        if (section === null) return display;
        content = section;
      }
      content = resolveEmbeds(content, kind, slug, hostNames, depth + 1);

      const lineStart = full.lastIndexOf("\n", offset - 1) + 1;
      const lineEndIdx = full.indexOf("\n", offset + whole.length);
      const line = full.slice(lineStart, lineEndIdx === -1 ? full.length : lineEndIdx);
      if (line.trim() !== whole.trim()) return content;

      const link = linkMap.get(key);
      const sourceHref = link ? `/${link.kind}/${link.slug}` : null;
      const sourceLabel = escapeHtml(entry.title);
      const source = sourceHref
        ? `<a href="${sourceHref}">${sourceLabel}</a>`
        : sourceLabel;

      return `<div class="embed">\n\n${content}\n\n<p class="embed-source">${source}</p>\n</div>\n`;
    }
  );
}

// Resolves [[Note Title]] / [[Note Title|display]] wikilinks into real links
// to the matching book/note/post page — by filename, title or vault path,
// with an optional #Heading that becomes the page's heading anchor (and a
// bare [[#Heading]] links within the current page). A wikilink with no
// matching page (e.g. it points at a private or unpublished vault note) is
// rendered as plain text instead of the raw brackets.
function resolveWikilinks(body, selfHref) {
  return body.replace(/(?<!!)\[\[([^\]|]+)(?:\|([^\]]+))?\]\]/g, (whole, target, alias) => {
    const { key, heading } = parseLinkTarget(target);
    // Unaliased display mirrors Obsidian: "Note", "Note > Heading", "Heading".
    const display = (alias ?? (key && heading ? `${key} > ${heading}` : key || heading || "")).trim();

    // "YYYY 📚" / "YYYY 🎬" are the vault's yearly index notes — point them at
    // the matching year tab on the books/films listing instead of leaving
    // them unresolved (those index notes themselves aren't published).
    const yearIndex = key.match(/^(\d{4})\s*(📚|🎬)$/);
    if (yearIndex) {
      const kind = yearIndex[2] === "📚" ? "books" : "films";
      return `[${display}](/${kind}#${yearIndex[1]})`;
    }

    const hit = key ? linkMap.get(key) : null;
    const href = hit ? `/${hit.kind}/${hit.slug}` : key ? null : selfHref;
    if (!href) return display;
    return `[${display}](${heading ? `${href}#${headingAnchor(heading)}` : href})`;
  });
}

function cleanBody(body, kind, slug, title, file) {
  const names = [title, path.basename(file, ".md")];
  return resolveWikilinks(
    resolveEmbeds(normalizeMathBlocks(resolveImages(body, kind, slug, names)), kind, slug, names),
    `/${kind}/${slug}`
  );
}

const films = readCollection("film", { requireRating: true });
const books = readCollection("book");
const notes = readPublishedCollection("note");
const posts = readPublishedCollection("post");

console.log(
  `films: ${films.length}, books: ${books.length}, notes: ${notes.length}, posts: ${posts.length}`
);

// Precompute output slugs up front (in the same order/sluggers used below)
// so the link map below and the write loops agree on the same slug per
// entry without calling any slugger twice.
const filmSlug = makeSlugger();
for (const e of films) {
  e.title = e.fm.title ?? path.basename(e.file, ".md");
  e.slug = filmSlug(e.title);
}
const bookSlug = makeSlugger();
for (const e of books) {
  e.title = e.fm.title ?? path.basename(e.file, ".md");
  e.slug = bookSlug(e.title);
}

// Related books, picked here so the vault's topics/keywords never reach
// src/content — only the chosen slugs do. Up to 5: same author first (max 2),
// then a shared keyword, then shared topics (same category, or ≥2 shared).
// The page shuffles their order on load; the selection itself is fixed.
const RELATED_LIMIT = 5;
const AUTHOR_LIMIT = 2;
const asList = (v) => (Array.isArray(v) ? v : v ? [v] : []).map(String).filter(Boolean);
const shelf = books.map((e) => ({
  slug: e.slug,
  authors: new Set(asList(e.fm.author)),
  categories: new Set(asList(e.fm.category)),
  topics: new Set(asList(e.fm.topics)),
  keywords: new Set(asList(e.fm.keywords)),
  rating: Number(e.fm.rating) || 0,
  created: String(e.fm.created),
}));
const topicCount = new Map();
for (const b of shelf) for (const t of b.topics) topicCount.set(t, (topicCount.get(t) ?? 0) + 1);
const idf = (t) => Math.log(shelf.length / topicCount.get(t));
const overlap = (a, b) => [...a].filter((x) => b.has(x));
// Each comparator returns negative when x should come first.
const byRatingThenRecency = (x, y) => y.rating - x.rating || y.created.localeCompare(x.created);
for (const [i, e] of books.entries()) {
  const self = shelf[i];
  const others = shelf
    .filter((b) => b !== self)
    .map((b) => {
      const topics = overlap(self.topics, b.topics);
      return {
        ...b,
        sameAuthor: overlap(self.authors, b.authors).length > 0,
        sameCategory: overlap(self.categories, b.categories).length > 0,
        sharedKeywords: overlap(self.keywords, b.keywords).length,
        sharedTopics: topics.length,
        topicRarity: topics.reduce((sum, t) => sum + idf(t), 0),
      };
    });
  const picked = new Set();
  const take = (candidates, max) => {
    for (const c of candidates) {
      if (picked.size >= RELATED_LIMIT || max-- <= 0) break;
      picked.add(c.slug);
    }
  };
  take(
    others
      .filter((b) => b.sameAuthor)
      .sort(
        (x, y) =>
          Number(y.sharedKeywords + y.sharedTopics > 0) -
            Number(x.sharedKeywords + x.sharedTopics > 0) || byRatingThenRecency(x, y)
      ),
    AUTHOR_LIMIT
  );
  take(
    others
      .filter((b) => !picked.has(b.slug) && b.sharedKeywords > 0)
      .sort(
        (x, y) =>
          Number(y.sameCategory) - Number(x.sameCategory) ||
          y.sharedKeywords - x.sharedKeywords ||
          byRatingThenRecency(x, y)
      ),
    RELATED_LIMIT
  );
  take(
    others
      .filter(
        (b) =>
          !picked.has(b.slug) && b.sharedTopics > 0 && (b.sameCategory || b.sharedTopics >= 2)
      )
      .sort(
        (x, y) =>
          y.sharedTopics - x.sharedTopics ||
          y.topicRarity - x.topicRarity ||
          Number(y.sameCategory) - Number(x.sameCategory) ||
          byRatingThenRecency(x, y)
      ),
    RELATED_LIMIT
  );
  e.related = [...picked];
}
const noteSlug = makeSlugger();
for (const e of notes) {
  e.title = e.fm.title ?? path.basename(e.file, ".md");
  e.slug = noteSlug(e.title);
}
const postSlug = makeSlugger();
for (const e of posts) {
  e.title = e.fm.title ?? path.basename(e.file, ".md");
  e.slug = postSlug(path.basename(e.file, ".md"));
}
const notebookEntries = [
  ...notes.map((e) => [e, `notes/${e.slug}`]),
  ...posts.map((e) => [e, `posts/${e.slug}`]),
];
const relatedNotes = relateNotes(
  notebookEntries.map(([e, ref]) => ({ ref, title: e.title, file: e.file, fm: e.fm, body: e.body }))
);
for (const [e, ref] of notebookEntries) e.related = relatedNotes.get(ref).map((p) => p.ref);

// Films have no individual page (just the /films listing), so they're left
// out of the map — a wikilink to a film falls back to plain text.
const linkMap = new Map();
// embedMap backs resolveEmbeds' ![[Title]] lookups — unlike linkMap it also
// carries the target's raw body (so it can be inlined).
const embedMap = new Map();
for (const [entries, kind] of [
  [books, "books"],
  [notes, "notes"],
  [posts, "posts"],
]) {
  for (const e of entries) {
    const filenameKey = path.basename(e.file, ".md");
    linkMap.set(filenameKey, { kind, slug: e.slug });
    if (e.title !== filenameKey) linkMap.set(e.title, { kind, slug: e.slug });
    const embedEntry = { body: e.body, file: e.file, title: e.title };
    embedMap.set(filenameKey, embedEntry);
    if (e.title !== filenameKey) embedMap.set(e.title, embedEntry);
  }
}

const outDirs = {
  films: "src/content/films",
  books: "src/content/books",
  notes: "src/content/notes",
  posts: "src/content/posts",
};

films.forEach(({ fm, title, slug }) => {
  const fmOut = [
    "---",
    `title: ${JSON.stringify(title)}`,
    fm.year ? `year: ${fm.year}` : null,
    `created: ${fm.created}`,
    fm.rating != null ? `rating: ${fm.rating}` : null,
    fm.comment ? `comment: ${JSON.stringify(fm.comment)}` : null,
    `publish: true`,
    "---",
    "",
  ]
    .filter(Boolean)
    .join("\n");
  writeIfChanged(path.join(outDirs.films, `${slug}.md`), fmOut);
});

books.forEach(({ fm, body, title, slug, file, related }) => {
  const author = Array.isArray(fm.author) ? fm.author.join(", ") : fm.author;
  const fmOut = [
    "---",
    `title: ${JSON.stringify(title)}`,
    author ? `author: ${JSON.stringify(author)}` : null,
    fm.publisher ? `publisher: ${JSON.stringify(fm.publisher)}` : null,
    fm["year of publication"] ? `yearOfPublication: ${fm["year of publication"]}` : null,
    fm["original title"] && fm["original title"] !== fm.title
      ? `originalTitle: ${JSON.stringify(fm["original title"])}`
      : null,
    `created: ${fm.created}`,
    fm.rating != null ? `rating: ${fm.rating}` : null,
    related.length ? `related: ${JSON.stringify(related)}` : null,
    `publish: true`,
    "---",
    "",
    cleanBody(body, "books", slug, title, file),
  ]
    .filter((line) => line !== null)
    .join("\n");
  writeIfChanged(path.join(outDirs.books, `${slug}.md`), fmOut);
});

notes.forEach(({ fm, body, title, slug, file, related }) => {
  const tags = Array.isArray(fm.tags) ? fm.tags : fm.tags ? [fm.tags] : [];
  const fmOut = [
    "---",
    `title: ${JSON.stringify(title)}`,
    tags.length ? `tags: [${tags.map((t) => JSON.stringify(t)).join(", ")}]` : null,
    `created: ${fm.created}`,
    related.length ? `related: ${JSON.stringify(related)}` : null,
    `publish: true`,
    "---",
    "",
    cleanBody(body, "notes", slug, title, file),
  ]
    .filter((line) => line !== null)
    .join("\n");
  writeIfChanged(path.join(outDirs.notes, `${slug}.md`), fmOut);
});

posts.forEach(({ fm, body, title, slug, file, related }) => {
  const tags = Array.isArray(fm.tags) ? fm.tags : fm.tags ? [fm.tags] : [];
  const fmOut = [
    "---",
    `title: ${JSON.stringify(title)}`,
    tags.length ? `tags: [${tags.map((t) => JSON.stringify(t)).join(", ")}]` : null,
    `created: ${fm.created}`,
    related.length ? `related: ${JSON.stringify(related)}` : null,
    `publish: true`,
    "---",
    "",
    cleanBody(body, "posts", slug, title, file),
  ]
    .filter((line) => line !== null)
    .join("\n");
  writeIfChanged(path.join(outDirs.posts, `${slug}.md`), fmOut);
});

for (const [kind, dir] of Object.entries(outDirs)) {
  pruneUnwritten(dir);
  pruneUnwritten(path.join("public", kind));
}

console.log("done");
