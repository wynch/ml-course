(() => {
  "use strict";

  const DATA = window.ML_COURSE;
  // A long lesson may go on in a second part, a page of its own. It belongs to
  // its module, which keeps the one quiz, explorable and completion.
  const PARTS = DATA.parts || [];
  const partOf = (page) => PARTS.find((part) => part.module === page.id);
  const pages = [...DATA.guides, ...DATA.modules, ...PARTS];
  // The payload says which language it is in, which languages the reader exists
  // in, the tracks (by stable id) and the bundled pages that exist in this
  // language. build_reader.py writes one payload per language.
  const LANG = DATA.lang || "en";
  const LANGUAGES = DATA.languages || [];
  // A course-content.js cached before the tracks moved into the payload has no
  // list and names each module's track by its display name: read them from there.
  const TRACKS = DATA.tracks || [...new Set(DATA.modules.map((page) => page.track))].map((name) => ({ id: name, name, blurb: "" }));
  const LOCAL_PAGES = new Set(DATA.pages || []);
  const LANG_KEY = "ml-course-lang";
  // Opening a language's shell is a choice of language, like a click on the
  // switcher: it is stored, so a link back from an English page (an explorable
  // not translated yet links to index.html) returns to this language.
  if (LANG !== "en") {
    try { localStorage.setItem(LANG_KEY, LANG); } catch { /* storage is blocked: the address still says the language */ }
  }
  const CONTENT_FILE = LANG === "en" ? "course-content.js" : `course-content.${LANG}.js`;
  const ASSET_ROOTS = ["explorables", "quizzes", "research", "moves", "palace", "games"];
  // Pages serves source files as application/octet-stream, so a direct link
  // downloads them. build_reader.py writes a readable <name>.html beside every
  // file with one of these extensions; this mirrors that rule.
  const VIEWABLE = /\.(cfg|csv|ini|json|lock|md|py|sh|toml|txt|ya?ml|zig|zon)$/i;
  // The reader lives at a domain root when served locally and under
  // /ml-course/reader/ on GitHub Pages. Every generated URL hangs off BASE, the
  // directory holding index.html, so both layouts resolve identically.
  const BASE = location.pathname.replace(/[^/]*$/, "");
  const storageKey = "ml-course-progress-v1";
  const emptyProgress = { completed: [], answers: {}, lastVisited: "01-autograd", updatedAt: new Date(0).toISOString() };
  let progress = loadProgress();
  let installPrompt = null;

  function escapeHtml(value) {
    return String(value)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#039;");
  }

  function slugify(value) {
    return value.toLowerCase().replace(/<[^>]+>/g, "").replace(/[^\p{L}\p{N}\s-]/gu, "").trim().replace(/\s+/g, "-");
  }

  function normalizePath(path) {
    const parts = [];
    path.split("/").forEach((part) => {
      if (!part || part === ".") return;
      if (part === "..") parts.pop();
      else parts.push(part);
    });
    return parts.join("/");
  }

  function resolveLocalPath(documentPath, href) {
    const clean = href.split("#")[0].split("?")[0];
    if (clean.startsWith("/")) return normalizePath(clean);
    const base = documentPath.split("/").slice(0, -1).join("/");
    return normalizePath(`${base}/${clean}`);
  }

  // A bundled page's sibling in this language when the build made one, else the
  // page itself. A folder stands for its index.html.
  function localPage(path) {
    if (LANG === "en") return path;
    const file = /\.html$/.test(path) ? path : /\.[a-z0-9]+$/i.test(path) ? "" : `${path.replace(/\/$/, "")}/index.html`;
    const local = file.replace(/\.html$/, `.${LANG}.html`);
    return LOCAL_PAGES.has(local) ? local : path;
  }

  function shellFile(code) {
    return code === "en" ? "index.html" : `index.${code}.html`;
  }

  // A side track (Origins) names the module it leads back to: it is optional.
  const returnsTo = (trackId) => (TRACKS.find((track) => track.id === trackId) || {}).returnsTo;
  const optional = (trackId) => (returnsTo(trackId) ? " · optional" : "");

  function trackName(id) {
    return (TRACKS.find((track) => track.id === id) || { name: id }).name;
  }

  function pageForPath(path) {
    return pages.find((page) => page.path === path || page.path === `${path.replace(/\/$/, "")}/README.md`);
  }

  function emphasis(text) {
    return text
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/__([^_]+)__/g, "<strong>$1</strong>")
      .replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>")
      .replace(/~~([^~]+)~~/g, "<del>$1</del>");
  }

  function inline(value, page) {
    let text = escapeHtml(value);
    const tokens = [];
    const hold = (html) => {
      const key = `\u0000${tokens.length}\u0000`;
      tokens.push(html);
      return key;
    };

    text = text.replace(/!\[([^\]]*)\]\(([^)\s]+)(?:\s+&quot;[^&]*&quot;)?\)/g, (_, alt, src) => {
      const source = /^(https?:|data:|\/)/.test(src) ? src : `${BASE}content/${resolveLocalPath(page.path, src)}`;
      return hold(`<img src="${source}" alt="${alt}" loading="lazy">`); // both are escaped already
    });
    // Before the links: a link's text may hold code.
    text = text.replace(/`([^`]+)`/g, (_, code) => hold(`<code>${code}</code>`));
    text = text.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, words, rawHref) => {
      const label = emphasis(words);
      const href = rawHref.replace(/^&lt;|&gt;$/g, "");
      if (/^(https?:|mailto:)/.test(href)) {
        return hold(`<a href="${href}" target="_blank" rel="noreferrer">${label}</a>`);
      }
      if (href.startsWith("#")) {
        return hold(`<a href="${href}" data-section="${escapeHtml(href.slice(1))}">${label}</a>`);
      }
      const [pathPart, anchor = ""] = href.split("#");
      const resolved = resolveLocalPath(page.path, pathPart);
      const targetPage = pageForPath(resolved);
      if (targetPage) {
        return hold(`<a href="#/${targetPage.id}" data-route="${targetPage.id}" data-anchor="${escapeHtml(anchor)}">${label}</a>`);
      }
      // A bare "explorables/" link points at the gallery, not at content/.
      const bundled = ASSET_ROOTS.some((root) => resolved === root || resolved.startsWith(`${root}/`));
      const view = VIEWABLE.test(resolved) ? ".html" : "";
      const target = bundled ? `${BASE}${localPage(resolved)}` : `${BASE}content/${resolved}${view}`;
      return hold(`<a href="${escapeHtml(target)}">${label}</a>`);
    });
    text = text.replace(/&lt;(https?:\/\/[^&\s]+)&gt;/g, (_, href) =>
      hold(`<a href="${href}" target="_blank" rel="noreferrer">${href}</a>`));
    text = emphasis(text);
    // From the last held to the first: a link holds the code inside its text.
    for (let index = tokens.length - 1; index >= 0; index -= 1) {
      text = text.replaceAll(`\u0000${index}\u0000`, () => tokens[index]);
    }
    return text;
  }

  // The line under a table's header: "|---|---:|", never a bullet, "- weights".
  const TABLE_RULE = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

  function isBlockStart(line, next = "") {
    return /^(```|#{1,6}\s|>\s?|[-*_]{3,}\s*$|[-*+]\s+|\d+\.\s+)/.test(line)
      || (/^\|?.+\|.+/.test(line) && TABLE_RULE.test(next));
  }

  const LIST_ITEM = /^(\s*)([-*+]|\d+\.)\s+(.+)$/;

  // Whether a line ends the text above it. One that opens on a number, "120. The",
  // is the text going on: only "1." starts a list there.
  function endsText(line, next) {
    return isBlockStart(line, next) && !/^(?!1\.)\d+\.\s/.test(line);
  }

  // A cell holds a pipe written "\|"; the others part the cells.
  function splitCells(line) {
    const held = line.trim().replaceAll("\\|", "\u0000").replace(/^\||\|$/g, "");
    return held.split("|").map((cell) => cell.trim().replaceAll("\u0000", "|"));
  }

  function renderMarkdown(markdown, page) {
    const lines = markdown.replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let index = 0;
    while (index < lines.length) {
      const line = lines[index];
      if (!line.trim()) { index += 1; continue; }

      const fence = line.match(/^```(.*)$/);
      if (fence) {
        const language = fence[1].trim();
        const code = [];
        index += 1;
        while (index < lines.length && !lines[index].startsWith("```")) code.push(lines[index++]);
        index += 1;
        if (language === "mermaid") {
          out.push(`<div class="mermaid-source"><span>Flow diagram · source preserved offline</span><pre><code>${escapeHtml(code.join("\n"))}</code></pre></div>`);
        } else {
          out.push(`<pre><code class="language-${escapeHtml(language)}">${escapeHtml(code.join("\n"))}</code></pre>`);
        }
        continue;
      }

      const heading = line.match(/^(#{1,6})\s+(.+)$/);
      if (heading) {
        const level = heading[1].length;
        const content = inline(heading[2], page);
        out.push(`<h${level} id="${slugify(heading[2])}">${content}</h${level}>`);
        index += 1;
        continue;
      }

      if (/^[-*_]{3,}\s*$/.test(line)) {
        out.push("<hr>");
        index += 1;
        continue;
      }

      if (line.startsWith(">")) {
        const quote = [];
        while (index < lines.length && lines[index].startsWith(">")) {
          quote.push(lines[index++].replace(/^>\s?/, ""));
        }
        out.push(`<blockquote><p>${inline(quote.join(" "), page)}</p></blockquote>`);
        continue;
      }

      if (/^\|?.+\|.+/.test(line) && TABLE_RULE.test(lines[index + 1] || "")) {
        const headers = splitCells(line);
        index += 2;
        const rows = [];
        while (index < lines.length && lines[index].includes("|") && lines[index].trim()) rows.push(splitCells(lines[index++]));
        out.push(`<div class="table-scroll"><table><thead><tr>${headers.map((cell) => `<th>${inline(cell, page)}</th>`).join("")}</tr></thead><tbody>${rows.map((row) => `<tr>${row.map((cell) => `<td>${inline(cell, page)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
        continue;
      }

      const list = line.match(LIST_ITEM);
      if (list) {
        const ordered = /\d/.test(list[2]);
        const tag = ordered ? "ol" : "ul";
        const start = parseInt(list[2], 10);
        const items = [];
        while (index < lines.length) {
          const item = lines[index].match(LIST_ITEM);
          if (!item || /\d/.test(item[2]) !== ordered) break;
          let content = item[3];
          index += 1;
          // An item may wrap: the lines up to a blank one, a new block or the
          // next number are its own.
          while (index < lines.length && lines[index].trim() && !endsText(lines[index].trim(), (lines[index + 1] || "").trim())) {
            if (ordered && /^\d+\.\s/.test(lines[index])) break;
            content += ` ${lines[index].trim()}`;
            index += 1;
          }
          // So is what comes next with a deeper indent: code, a table, a list.
          const inside = [];
          const indent = (text) => text.search(/\S/);
          for (let at = index; at < lines.length && (!lines[at].trim() || indent(lines[at]) > item[1].length); at += 1) {
            if (!lines[at].trim()) continue;
            inside.push(...lines.slice(index, at + 1));
            index = at + 1;
          }
          const margin = Math.min(...inside.filter((text) => text.trim()).map(indent));
          const more = inside.length ? `\n${renderMarkdown(inside.map((text) => text.slice(margin)).join("\n"), page)}` : "";
          const task = content.match(/^\[([ xX])\]\s+(.+)$/);
          if (task) {
            const checked = task[1].trim() ? " checked" : "";
            items.push(`<li class="task-item"><input type="checkbox" disabled${checked}> ${inline(task[2], page)}${more}</li>`);
          } else {
            items.push(`<li>${inline(content, page)}${more}</li>`);
          }
          // A blank line between two items does not end the list.
          let next = index;
          while (next < lines.length && !lines[next].trim()) next += 1;
          if (LIST_ITEM.test(lines[next] || "")) index = next;
        }
        out.push(`<${tag}${ordered && start !== 1 ? ` start="${start}"` : ""}>${items.join("")}</${tag}>`);
        continue;
      }

      if (/^<!--/.test(line)) {
        while (index < lines.length && !lines[index++].includes("-->")) {}
        continue;
      }

      const paragraph = [line.trim()];
      index += 1;
      while (
        index < lines.length &&
        lines[index].trim() &&
        !endsText(lines[index], lines[index + 1] || "")
      ) paragraph.push(lines[index++].trim());
      out.push(`<p>${inline(paragraph.join(" "), page)}</p>`);
    }
    return out.join("\n");
  }

  function loadProgress() {
    try {
      return { ...emptyProgress, ...JSON.parse(localStorage.getItem(storageKey) || "{}") };
    } catch {
      localStorage.removeItem(storageKey);
      return { ...emptyProgress };
    }
  }

  function saveProgress() {
    progress.updatedAt = new Date().toISOString();
    localStorage.setItem(storageKey, JSON.stringify(progress));
  }

  function route() {
    const id = location.hash.replace(/^#\/?/, "").split("?")[0];
    return pages.some((page) => page.id === id) ? id : "home";
  }

  function choose(id) {
    if (id !== "home") {
      progress.lastVisited = id;
      saveProgress();
    }
    location.hash = id === "home" ? "#/" : `#/${id}`;
  }

  function formatMinutes(minutes = 0) {
    const hours = Math.floor(minutes / 60);
    const rest = minutes % 60;
    return hours ? `${hours}h${rest ? ` ${rest}m` : ""}` : `${rest} min`;
  }

  function moduleNumber(id, compact = false) {
    if (id.startsWith("05a")) return compact ? "½" : "05½";
    const match = id.match(/^\d+[a-z]?/);
    return match ? match[0] : id.slice(0, 2);
  }

  function partButton(module, active) {
    const part = partOf(module);
    return !part ? "" : `
            <button type="button" class="part ${active === part.id ? "active" : ""} accent-${part.accent}" data-route="${part.id}" ${active === part.id ? 'aria-current="page"' : ""}>
              <span class="nav-index"></span><span>${escapeHtml(part.shortTitle)}</span>
            </button>`;
  }

  function sidebar(active) {
    return `<aside class="sidebar">
      <button class="brand" type="button" data-route="home">
        <span class="brand-shape" aria-hidden="true"><i></i><i></i><i></i></span>
        <span>Build ML<br><small>from scratch</small></span>
      </button>
      <nav aria-label="Course modules">${TRACKS.map((track) => `
        <section class="nav-track"><h2>${escapeHtml(track.name)}${optional(track.id)}</h2>
          ${DATA.modules.filter((page) => page.track === track.id).map((page) => `
            <button type="button" class="${active === page.id ? "active" : ""} accent-${page.accent}" data-route="${page.id}" ${active === page.id ? 'aria-current="page"' : ""}>
              <span class="nav-index">${moduleNumber(page.id, true)}</span>
              <span>${escapeHtml(page.shortTitle)}</span>
              <span class="completion-dot ${progress.completed.includes(page.id) ? "done" : ""}">${progress.completed.includes(page.id) ? "✓" : ""}</span>
            </button>${partButton(page, active)}`).join("")}
        </section>`).join("")}</nav>
      <div class="sidebar-foot"><button data-route="offline">Offline packs</button><button data-route="resources">Resources</button></div>
    </aside>`;
  }

  // One link per language, to the same route in that language's shell. A click
  // stores the choice; index.html reads it, so an installed app opens in it.
  function languageSwitch() {
    if (LANGUAGES.length < 2) return "";
    return `<nav class="lang-switch" aria-label="Language">${LANGUAGES.map(({ code, name }) =>
      `<a href="${BASE}${shellFile(code)}${escapeHtml(location.hash)}" data-lang="${code}" lang="${code}" hreflang="${code}" title="${escapeHtml(name)}"${code === LANG ? ' aria-current="page"' : ""}>${code.toUpperCase()}</a>`).join("")}</nav>`;
  }

  function topbar() {
    return `<header class="topbar">
      <button class="nav-toggle" type="button" aria-label="Toggle course navigation"><span></span><span></span><span></span></button>
      <div class="search-wrap">
        <label class="sr-only" for="course-search">Search the course</label>
        <span class="search-mark" aria-hidden="true">⌕</span>
        <input id="course-search" placeholder="Search concepts, commands, exercises…" autocomplete="off">
        <div class="search-results" hidden></div>
      </div>
      ${offlineStatus()}
      ${installPrompt ? '<button class="install-button" type="button">Install</button>' : ""}
      ${languageSwitch()}
      <details class="progress-menu"><summary aria-label="Progress options">${progress.completed.length}/${DATA.modules.length}</summary>
        <div><strong>Local progress</strong><p>Move progress between devices without an account.</p>
          <button type="button" id="export-progress">Export JSON</button>
          <button type="button" id="import-progress">Import JSON</button>
          <input id="progress-file" type="file" accept="application/json" hidden>
        </div>
      </details>
    </header>`;
  }

  function home() {
    const completed = progress.completed.length;
    const completion = Math.round(completed / DATA.modules.length * 100);
    // To the nearest hour, a half down: the README's rule (scripts/test_reader.py).
    const hours = (modules) => Math.ceil(modules.reduce((sum, page) => sum + page.minutes, 0) / 60 - 0.5);
    const partOne = DATA.modules.filter((page) => ["foundations", "transformers", "breadth"].includes(page.track));
    return `<main class="home-page">
      <section class="home-hero">
        <div class="eyebrow">A graphical, build-it-twice machine-learning course</div>
        <h1>First, make it work.<br><em>Then see why.</em></h1>
        <p>From one scalar gradient to a local tool-using agent. Build the machinery in Python and Zig, then meet the production ecosystem—with every important shape, trade-off, and failure mode made visible. Then question what you built, one small laptop experiment at a time.</p>
        <p class="home-needs">Before you start: you need some Python, derivatives and matrix products, and an Apple-silicon Mac for the labs; any browser will do for the lessons, the explorables and the quizzes. Allow about ${hours(DATA.modules)} hours, or ${hours(partOne)} for part one alone, which is a whole course; no learner has tested these estimates yet.</p>
        <div class="hero-actions">
          <button class="primary-button" data-route="${progress.lastVisited || "01-autograd"}">${completed ? "Continue learning" : "Start with autograd"} <span>→</span></button>
          <button class="secondary-button" data-route="course">Read the course guide</button>
        </div>
        <div class="course-facts"><span><b>${DATA.modules.length}</b> hands-on labs</span><span><b>${DATA.modules.length}</b> browser explorables</span><span><b>2</b> implementation languages</span><span><b>0</b> runtime network calls</span></div>
      </section>
      <section class="progress-strip"><div><span>Your path</span><strong>${completed ? `${completed} of ${DATA.modules.length} labs complete` : "Ready when you are"}</strong></div><div class="progress-track"><i style="width:${completion}%"></i></div><b>${completion}%</b></section>
      ${TRACKS.map(({ id, name, blurb }, trackIndex) => `<section class="module-track track-${trackIndex}">
        <div class="track-heading"><span>0${trackIndex}</span><div><h2>${escapeHtml(name)}</h2><p>${escapeHtml(blurb)}</p></div></div>
        <div class="module-grid">${DATA.modules.filter((page) => page.track === id).map((page) => {
          const done = progress.completed.includes(page.id);
          return `<button class="module-card accent-${page.accent}" data-route="${page.id}">
            <span class="module-number">${moduleNumber(page.id)}${optional(id)}</span>
            <span class="module-card-title">${escapeHtml(page.shortTitle)}</span>
            <span class="module-meta">${formatMinutes(page.minutes)} · lab + explorable</span>
            <span class="card-status ${done ? "done" : ""}">${done ? "Completed ✓" : "Open lab →"}</span>
          </button>`;
        }).join("")}</div></section>`).join("")}
      <section class="offline-promise"><div class="offline-glyph" aria-hidden="true">↯</div><div><span class="eyebrow">Designed for the train, plane, and bad Wi-Fi</span><h2>The reading layer fits in your pocket.</h2><p>Every lesson, figure, source file, and interactive explainer is packaged locally. Optional core and full lab packs add the runtimes, datasets, and model weights you choose.</p></div><button class="secondary-button" data-route="offline">Set up offline use</button></section>
      <section class="offline-promise research-promise"><div class="offline-glyph" aria-hidden="true">?</div><div><span class="eyebrow">Research companion · works offline too</span><h2>Ask why, then follow it into current research.</h2><p>Hidden Patch is eighteen chapters on JEPA, collapse, generalization, interpretability, world models, edge AI and artificial life, each with live labs and a quiz. The Why Atlas and the JEPA field map sit beside it.</p></div><a class="secondary-button" href="${BASE}${localPage("research/index.html")}">Open the research pages</a></section>
      <section class="offline-promise research-promise"><div class="offline-glyph" aria-hidden="true">∴</div><div><span class="eyebrow">One Hundred Moves · works offline too</span><h2>The whole field in one scroll.</h2><p>One field of 420 points reshapes itself a hundred times, from a line that learns to a planner that imagines. Built for a phone.</p></div><a class="secondary-button" href="${BASE}${localPage("moves/index.html")}">Start scrolling</a></section>
      <section class="offline-promise research-promise"><div class="offline-glyph" aria-hidden="true">⌂</div><div><span class="eyebrow">The model house · works offline too</span><h2>Walk through the course as a house.</h2><p>A memory palace of the course: one room per module, one object per key idea. Each floor says what happens to the weights, from the garden to the tower.</p></div><a class="secondary-button" href="${BASE}${localPage("palace/index.html")}">Enter the house</a></section>
    </main>`;
  }

  // Offers the missed quiz questions that are due today (learnkit's review
  // boxes, quizzes/review.html), and says nothing when there is none.
  async function showDue() {
    const actions = document.querySelector(".hero-actions");
    if (!actions) return;
    try {
      const { leitnerStore, dueCards } = await import(`${BASE}learnkit/lk-leitner.js`);
      const { todayKey } = await import(`${BASE}learnkit/lk-util.js`);
      const due = dueCards(leitnerStore({ app: "ml-course" }).get(), todayKey()).length;
      if (!due) return;
      const label = due === 1 ? "1 question due today" : `${due} questions due today`;
      actions.insertAdjacentHTML("beforeend", `<a class="secondary-button" href="${BASE}${localPage("quizzes/review.html")}">${label}</a>`);
    } catch { /* offline, and learnkit is not saved yet */ }
  }

  // A long lesson opens on a folded list of its sections. A new render (an
  // answer in the quiz below) keeps it as the reader left it.
  let openContents = null;
  function contents(page, body) {
    const sections = [...body.matchAll(/<h2 id="([^"]*)">(.*?)<\/h2>/g)];
    if (sections.length < 4) return "";
    return `<details class="contents" data-contents="${page.id}"${openContents === page.id ? " open" : ""}><summary>Contents</summary>
        <nav aria-label="Contents"><ol${page.untranslated ? ' lang="en"' : ""}>${sections.map(([, id, title]) =>
          `<li><a href="#${id}" data-section="${id}">${title.replace(/<[^>]+>/g, "")}</a></li>`).join("")}</ol></nav></details>`;
  }

  function quiz(page) {
    const questions = DATA.quizzes[page.id];
    if (!questions) return "";
    const answers = progress.answers[page.id] || {};
    const score = questions.filter((q) => answers[q.id] === q.correct).length;
    return `<section class="knowledge-check">
      <div class="knowledge-heading"><div><span class="eyebrow">Retrieval practice</span><h2>Check the mental model</h2></div><strong>${score}/${questions.length}</strong></div>
      ${questions.map((question, questionIndex) => {
        const selected = answers[question.id];
        const answered = selected !== undefined;
        return `<fieldset><legend><span>${questionIndex + 1}</span>${escapeHtml(question.prompt)}</legend>
          <div class="choice-grid">${question.choices.map((choice, choiceIndex) => `<button type="button" data-question="${question.id}" data-module="${page.id}" data-choice="${choiceIndex}" class="${selected === choiceIndex ? "selected" : ""} ${answered && choiceIndex === question.correct ? "correct" : ""}"><span>${String.fromCharCode(65 + choiceIndex)}</span>${escapeHtml(choice)}</button>`).join("")}</div>
          ${answered ? `<p class="${selected === question.correct ? "answer-correct" : "answer-wrong"}"><strong>${selected === question.correct ? "Exactly." : "Not quite."}</strong> ${escapeHtml(question.explanation)}</p>` : ""}
        </fieldset>`;
      }).join("")}
    </section>`;
  }

  function lesson(page) {
    // A side track (Origins) has its own run of Previous and Next buttons and
    // hands back to the main line at the lesson its track names in returnsTo.
    // After the main line's last lesson comes the learner's own experiment.
    const path = DATA.modules.filter((candidate) => (returnsTo(page.track) ? candidate.track === page.track : !returnsTo(candidate.track)))
      .flatMap((module) => [module, partOf(module)].filter(Boolean));
    const index = path.findIndex((candidate) => candidate.id === page.id);
    const previous = index > 0 ? path[index - 1] : null;
    const next = index >= 0 && index < path.length - 1
      ? path[index + 1]
      : DATA.modules.find((candidate) => candidate.id === returnsTo(page.track)) || DATA.guides.find((guide) => guide.id === "project") || null;
    // The first part ends on a plain "continue"; the second carries the
    // module's quiz and its completion.
    const second = partOf(page);
    const module = page.kind === "part" ? DATA.modules.find((candidate) => candidate.id === page.module) : page;
    const minutes = page.minutes - (second ? second.minutes : 0);
    const which = second ? " · part 1 of 2" : page.kind === "part" ? " · part 2 of 2" : "";
    const done = progress.completed.includes(module.id);
    const body = renderMarkdown(page.markdown, page);
    return `<main class="lesson-page">
      <header class="lesson-mast accent-${page.accent || "teal"}"><div><span class="eyebrow">${page.kind === "guide" ? "Course guide" : `${escapeHtml(page.kind === "part" ? module.title : trackName(page.track))}${which} · ${formatMinutes(minutes)}`}</span><h1>${escapeHtml(page.title)}</h1></div>${page.explorable ? `<a class="explorable-button" href="${BASE}${localPage(page.explorable)}">Open interactive explainer <span>↗</span></a>` : ""}</header>
      ${page.id === "offline" ? offlinePanel() : ""}
      ${page.untranslated ? '<p class="untranslated-note" role="note">This lesson is not translated yet; here is the English original.</p>' : ""}
      ${contents(page, body)}
      <article class="markdown-body"${page.untranslated ? ' lang="en"' : ""}>${body}</article>
      ${page.kind !== "guide" ? `${second ? `<section class="lesson-finish"><div><span class="eyebrow">End of part 1</span><h2>${escapeHtml(second.title)}</h2></div><button class="complete-button" data-route="${second.id}">Continue with part 2</button></section>` : `${quiz(module)}
        <section class="lesson-finish"><div><span class="eyebrow">Progress stays on this device</span><h2>${done ? "Lab marked complete." : "Finished this lab?"}</h2></div><button class="complete-button ${done ? "completed" : ""}" data-complete="${module.id}">${done ? "✓ Completed" : "Mark complete"}</button></section>`}
        <nav class="lesson-pagination">${previous ? `<button data-route="${previous.id}"><span>← Previous</span><strong>${escapeHtml(previous.shortTitle)}</strong></button>` : "<span></span>"}${next ? `<button data-route="${next.id}"><span>Next →</span><strong>${escapeHtml(next.shortTitle)}</strong></button>` : ""}</nav>` : ""}
    </main>`;
  }

  // The Offline packs page counts what this device has saved, against the
  // list the service worker warms (offline-assets.json), and can fetch what is
  // missing in the same priority order: explorables, quizzes, research, moves, the
  // model house, games, lessons.
  const CACHE_PREFIX = "ml-course-reader-v";
  const SAVE_BATCH = 6;
  let saving = false;
  let saveNote = "";

  function offlinePanel() {
    return `<section class="knowledge-check offline-saved" style="margin: 0 auto 3rem">
      <div class="knowledge-heading"><div><span class="eyebrow">On this device</span><h2>Saved for offline</h2></div><strong data-offline-share></strong></div>
      <ul data-offline-counts><li>Counting what this device has saved…</li></ul>
      <p data-offline-note>${escapeHtml(saveNote)}</p>
      <button type="button" class="complete-button" data-offline-save ${saving ? "disabled" : ""}>${saving ? "Saving…" : "Save for offline"}</button>
      ${versionRow()}
    </section>`;
  }

  async function readerCache() {
    if (!("caches" in window)) return null;
    const names = (await caches.keys()).filter((name) => name.startsWith(CACHE_PREFIX));
    if (!names.length) return null;
    names.sort((a, b) => Number(b.slice(CACHE_PREFIX.length)) - Number(a.slice(CACHE_PREFIX.length)));
    return caches.open(names[0]);
  }

  // The addresses a cache holds. A page reloaded on a lesson is saved with the
  // route after its "#"; it is the same file.
  async function savedUrls(cache) {
    return new Set(cache ? (await cache.keys()).map((request) => request.url.split("#")[0]) : []);
  }

  async function offlineManifest() {
    const response = await fetch(`${BASE}offline-assets.json`, { cache: "no-cache" });
    const manifest = await response.json();
    // Older builds wrote a flat list; treat it as one group.
    if (Array.isArray(manifest)) return { groups: [{ id: "rest", urls: manifest }], lessons: {} };
    return manifest;
  }

  function absolute(path) {
    return new URL(path, location.origin + BASE).href;
  }

  async function offlineCounts() {
    const manifest = await offlineManifest();
    const cache = await readerCache();
    const saved = await savedUrls(cache);
    const has = (path) => saved.has(absolute(path));
    // Groups tagged with a language hold that language's files; the reader
    // counts and saves its own language's group on top of the shared ones.
    const groups = manifest.groups.filter((group) => !group.lang || group.lang === LANG);
    const urls = (id) => (groups.find((group) => group.id === id) || { urls: [] }).urls;
    const pagesOf = (id) => urls(id).filter((path) => path.endsWith(".html") && !/\/(index|review)\.html$/.test(path));
    const tally = (paths) => ({ saved: paths.filter(has).length, total: paths.length });
    const lessonIds = Object.keys(manifest.lessons || {});
    const textSaved = has(CONTENT_FILE);
    const all = groups.flatMap((group) => group.urls);
    return {
      manifest,
      bytes: (manifest.bytes || 0) + groups.reduce((sum, group) => sum + (group.lang ? group.bytes || 0 : 0), 0),
      cache: Boolean(cache),
      rows: [
        ["interactive explainers", tally(pagesOf("explorables"))],
        ["quizzes", tally(pagesOf("quizzes"))],
        ["research pages", tally(pagesOf("research"))],
        ["scroll summary", tally(urls("moves").filter((path) => path.endsWith(".html")))],
        ["model house", tally(urls("palace").filter((path) => path.endsWith(".html")))],
        ["games", tally(pagesOf("games"))],
        ["lessons with their figures", {
          saved: textSaved ? lessonIds.filter((id) => manifest.lessons[id].every(has)).length : 0,
          total: lessonIds.length,
        }],
      ],
      files: tally(all),
      missing: all.filter((path) => !has(path)),
    };
  }

  async function showOfflineCounts() {
    const list = document.querySelector("[data-offline-counts]");
    if (!list) return;
    const share = document.querySelector("[data-offline-share]");
    const button = document.querySelector("[data-offline-save]");
    if (!("caches" in window) || !("serviceWorker" in navigator) || location.protocol === "file:") {
      list.innerHTML = "<li>This browser cannot save the course for offline use. Open the reader from its web address in Safari or Chrome.</li>";
      if (button) button.hidden = true;
      return;
    }
    try {
      const counts = await offlineCounts();
      if (!document.body.contains(list)) return;
      // An older flat list has no groups, so its empty rows are left out.
      list.innerHTML = counts.rows.filter(([, { total }]) => total).map(([label, { saved, total }]) =>
        `<li><b>${saved} of ${total}</b> ${label}</li>`).join("");
      const megabytes = counts.bytes ? `, about ${Math.round(counts.bytes / 1e6)} MB in all` : "";
      list.insertAdjacentHTML("beforeend", `<li>${counts.files.saved} of ${counts.files.total} files${megabytes}.</li>`);
      if (share) share.textContent = `${Math.floor(counts.files.saved / Math.max(1, counts.files.total) * 100)}%`;
      if (button && !saving) {
        button.disabled = !counts.missing.length;
        button.textContent = counts.missing.length ? "Save for offline" : "Everything is saved";
      }
    } catch {
      list.innerHTML = navigator.onLine
        ? "<li>The list of offline files did not load. Reload the page and try again.</li>"
        : "<li>Go online once to see what this device has saved.</li>";
    }
  }

  // The label in the top bar. A first visit saves thousands of files and takes
  // minutes, so it gives the share this device holds until every file is there.
  const STATUS_EVERY_MS = 4000;
  let savedShare = null; // whole percent; null until the first count
  let listedFiles = null;
  let noWorker = false;
  let statusTimer = 0;

  function offlineStatus() {
    const online = navigator.onLine;
    if (online && canUpdate && !noWorker && savedShare === null) return '<div class="offline-status"></div>';
    const label = !online ? "Working offline"
      : !canUpdate || noWorker ? "Reader mode"
        : savedShare === 100 ? "Offline ready" : `Saved for offline: ${savedShare}%`;
    const waiting = !online || (label !== "Reader mode" && savedShare !== 100);
    return `<div class="offline-status ${waiting ? "is-offline" : ""}"><i></i><span>${label}</span></div>`;
  }

  async function refreshOfflineStatus() {
    clearTimeout(statusTimer);
    if (!canUpdate) return;
    try {
      listedFiles ||= (await offlineManifest()).groups.filter((group) => !group.lang || group.lang === LANG)
        .flatMap((group) => group.urls).map(absolute);
      const saved = await savedUrls(await readerCache());
      savedShare = Math.floor(listedFiles.filter((url) => saved.has(url)).length / Math.max(1, listedFiles.length) * 100);
    } catch { /* offline before the list was saved: the label says so already */ }
    const bar = document.querySelector(".offline-status");
    if (bar) bar.outerHTML = offlineStatus();
    if (savedShare === 100 || noWorker) return;
    const reg = await registration();
    if (saving || savingLanguage || (reg && (reg.installing || reg.waiting))) {
      clearTimeout(statusTimer);
      statusTimer = setTimeout(refreshOfflineStatus, STATUS_EVERY_MS);
    }
  }

  function noteOffline(text) {
    saveNote = text;
    const note = document.querySelector("[data-offline-note]");
    if (note) note.textContent = text;
  }

  // Fetches files into the cache a few at a time, in the order given. Stops
  // when the device is full: what is saved stays saved.
  async function saveFiles(cache, paths, onBatch) {
    let done = 0;
    let failed = 0;
    let full = false;
    for (let start = 0; start < paths.length && !full; start += SAVE_BATCH) {
      await Promise.all(paths.slice(start, start + SAVE_BATCH).map(async (path) => {
        try {
          const response = await fetch(absolute(path), { cache: "reload" });
          if (!response.ok) throw new Error(String(response.status));
          await cache.put(absolute(path), response);
          done += 1;
        } catch (error) {
          if (error && error.name === "QuotaExceededError") full = true;
          else failed += 1;
        }
      }));
      if (onBatch) onBatch(done);
    }
    return { done, failed, full };
  }

  // The service worker warms the files every language shares. In French or
  // Spanish the reader fetches its own language's files here, in the
  // background, once the worker is active and the device is online.
  let savingLanguage = false;
  async function saveLanguageFiles() {
    if (LANG === "en" || savingLanguage || !canUpdate || !navigator.onLine) return;
    savingLanguage = true;
    try {
      await navigator.serviceWorker.ready;
      const manifest = await offlineManifest();
      const cache = await readerCache();
      if (!cache) return;
      const saved = await savedUrls(cache);
      const missing = manifest.groups.filter((group) => group.lang === LANG)
        .flatMap((group) => group.urls).filter((path) => !saved.has(absolute(path)));
      if (missing.length) {
        await saveFiles(cache, missing);
        showOfflineCounts();
      }
    } catch { /* offline, or no cache yet: the next start tries again */ } finally {
      savingLanguage = false;
      refreshOfflineStatus();
    }
  }

  async function saveForOffline() {
    if (saving) return;
    if (!navigator.onLine) { noteOffline("You are offline. Connect to the internet, then press the button again."); return; }
    saving = true;
    const button = document.querySelector("[data-offline-save]");
    if (button) { button.disabled = true; button.textContent = "Saving…"; }
    try {
      const cache = await readerCache();
      if (!cache) throw new Error("no cache");
      // missing is already in the list's priority order.
      const { missing } = await offlineCounts();
      const { done, failed, full } = await saveFiles(cache, missing,
        (count) => noteOffline(`Saving… ${count} of ${missing.length} files.`));
      noteOffline(full
        ? `This device ran out of space after ${done} more files. What is saved stays saved; free some space and press the button again for the rest.`
        : failed
          ? `Saved ${done} more files; ${failed} did not download. Press the button again to retry them.`
          : done ? `Saved ${done} more files.` : "Everything was already saved.");
    } catch {
      noteOffline("The reader has not finished installing yet. Reload the page, wait a moment and try again.");
    } finally {
      saving = false;
      const current = document.querySelector("[data-offline-save]");
      if (current) current.textContent = "Save for offline";
      showOfflineCounts();
      refreshOfflineStatus();
    }
  }

  // ---------- Updates ----------
  // How a new publish reaches an open or installed reader (OFFLINE.md,
  // "Updates"). Nothing here may throw: there is no worker on file://, in some
  // private windows, or before the first install ends.
  const CHECK_THROTTLE_MS = 60_000;
  const CHECK_TIMEOUT_MS = 8000;
  const AUTO_RELOAD_WINDOW_MS = 3000;
  const ASK_VERSION_TIMEOUT_MS = 3000;
  const FORCE_TIMEOUT_MS = 90_000;
  const PULL_TOP_SLACK = 4; // px: iOS rubber-banding leaves scrollY a little off 0
  const PULL_DISTANCE = 80; // px
  const canUpdate = "serviceWorker" in navigator && /^https?:$/.test(location.protocol);
  let lastCheck = 0;
  let checking = false;
  let forcing = false;

  // The build id and Paris date-time that build_reader.py stamps in index.html.
  function buildInfo() {
    const version = document.querySelector('meta[name="build"]')?.content || "";
    // An unbuilt site/index.html still holds its placeholders.
    if (!/^[0-9a-f]{12}$/.test(version)) return null;
    const date = document.querySelector('meta[name="build-date"]')?.content || "";
    return { version, date: /^\d{4}-\d\d-\d\d \d\d:\d\d$/.test(date) ? date : "" };
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  // The worker's {version, cache} reply, or null when it does not answer in time.
  function askWorker(worker) {
    if (!worker) return Promise.resolve(null);
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve(null), ASK_VERSION_TIMEOUT_MS);
      try {
        const channel = new MessageChannel();
        channel.port1.onmessage = (event) => {
          clearTimeout(timer);
          resolve(event.data && event.data.type === "VERSION" ? event.data : null);
        };
        worker.postMessage({ type: "GET_VERSION" }, [channel.port2]);
      } catch {
        clearTimeout(timer);
        resolve(null);
      }
    });
  }

  async function askVersion(worker) {
    return (await askWorker(worker))?.version || null;
  }

  // registration.update() fetches sw.js only. Stamps the throttle; true when it
  // resolved in time.
  function updateRegistration(registration) {
    lastCheck = Date.now();
    return Promise.race([
      registration.update().then(() => true, () => false),
      sleep(CHECK_TIMEOUT_MS).then(() => false),
    ]);
  }

  // sw.js always skips waiting, but Chrome leaves a new worker waiting when the
  // old one still had requests in flight as the install ended; this message
  // frees it.
  function skipWaiting(worker) {
    try { worker?.postMessage({ type: "SKIP_WAITING" }); } catch { /* the worker is gone */ }
  }

  async function waitSettled(registration, ms) {
    const deadline = Date.now() + ms;
    let nudged = null;
    while ((registration.installing || registration.waiting) && Date.now() < deadline) {
      if (registration.waiting && registration.waiting !== nudged) {
        nudged = registration.waiting;
        skipWaiting(nudged);
      }
      await sleep(150);
    }
  }

  async function registration() {
    if (!canUpdate) return null;
    try {
      return (await navigator.serviceWorker.getRegistration()) || null;
    } catch {
      return null;
    }
  }

  // The Version row's check: "updated", "latest", "installing", "offline" or "unknown".
  async function checkForUpdate() {
    const reg = await registration();
    if (!reg) return "unknown";
    const before = buildInfo()?.version || null;
    if (!(await updateRegistration(reg))) return navigator.onLine === false ? "offline" : "unknown";
    const installing = reg.installing;
    await waitSettled(reg, CHECK_TIMEOUT_MS);
    // A failed install leaves the old version active, which is not "latest".
    if (installing && installing.state === "redundant") return "unknown";
    if (reg.installing) return "installing";
    const version = await askVersion(reg.active || reg.waiting);
    if (!version) return "unknown";
    return version !== before ? "updated" : "latest";
  }

  // The pull's check: no throttle, never deletes a cache, never fetches the page.
  // "ready" means a worker of another build now serves this page: reload.
  async function pullCheck() {
    try {
      const reg = await registration();
      // No worker yet: a first install, nothing to update.
      if (!reg || (!reg.active && !navigator.serviceWorker.controller)) return "unknown";
      const current = buildInfo()?.version || null;
      const stamp = lastCheck;
      const ok = await updateRegistration(reg);
      // A failed pull must not hold back the check the "online" event runs.
      if (!ok) lastCheck = stamp;
      // Even a worker of this page's own build is worth waiting for: until it
      // takes over, a reload would show the same page.
      if (reg.installing) return "installing";
      // A waiting worker of any build is stuck (see skipWaiting): free it.
      if (reg.waiting) await waitSettled(reg, CHECK_TIMEOUT_MS);
      const active = await askVersion(reg.active);
      // Only a controlled page reloads into the active worker's build.
      if (active && current && active !== current && navigator.serviceWorker.controller) return "ready";
      if (!ok) return navigator.onLine === false ? "offline" : "unknown";
      return active && active === current ? "latest" : "unknown";
    } catch {
      return "unknown";
    }
  }

  function pageBuild(html) {
    return html.match(/<meta name="build" content="([0-9a-f]{12})">/)?.[1] || null;
  }

  // The name of the cache to keep, once the active worker serves the build of a
  // page fresh from the network. Offline, reg.update() rejects, so this fails
  // before anything is deleted.
  async function readyToWipe() {
    const reg = await registration();
    if (!reg) throw new Error("no service worker registration");
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const response = await fetch(BASE, { cache: "reload" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const build = pageBuild(await response.text());
      if (!build) throw new Error("no build meta");
      await reg.update();
      await waitSettled(reg, FORCE_TIMEOUT_MS);
      const reply = await askWorker(reg.active);
      if (reply && reply.version === build && reply.cache) return reply.cache;
    }
    throw new Error("the worker never served the page's build");
  }

  // Deletes nothing until the replacement is in place, then only this reader's
  // other caches: the current one keeps every saved lesson. False on failure or
  // after FORCE_TIMEOUT_MS, with nothing deleted.
  async function forceRefresh() {
    let timer = 0;
    try {
      const keep = await Promise.race([
        readyToWipe(),
        new Promise((resolve, reject) => { timer = setTimeout(() => reject(new Error("timeout")), FORCE_TIMEOUT_MS); }),
      ]);
      const names = await caches.keys();
      await Promise.all(names
        .filter((name) => name.startsWith(CACHE_PREFIX) && name !== keep)
        .map((name) => caches.delete(name).catch(() => false)));
      location.reload();
      return true;
    } catch {
      return false;
    } finally {
      clearTimeout(timer);
    }
  }

  // One toast at a time at the bottom centre; it hides after 2.5 s unless sticky.
  let toastBox = null;
  let toastTimer = 0;
  let toastHasAction = false;

  function toastElement() {
    if (!toastBox) {
      toastBox = document.createElement("div");
      toastBox.id = "toast";
      toastBox.setAttribute("role", "status");
      document.body.appendChild(toastBox);
    }
    clearTimeout(toastTimer);
    return toastBox;
  }

  function toast(message, { sticky = false } = {}) {
    const box = toastElement();
    toastHasAction = false;
    box.classList.remove("action");
    box.textContent = message;
    box.classList.add("on");
    if (!sticky) toastTimer = setTimeout(() => box.classList.remove("on"), 2500);
  }

  function toastAction(message, label, onTap, { sticky = false } = {}) {
    const box = toastElement();
    box.innerHTML = `<span class="toast-msg">${escapeHtml(message)}</span><button class="toast-action" type="button">${escapeHtml(label)}</button><button class="toast-close" type="button" aria-label="Dismiss">×</button>`;
    const hide = () => {
      box.classList.remove("on", "action");
      toastHasAction = false;
    };
    box.querySelector(".toast-action").addEventListener("click", () => { hide(); onTap(); });
    box.querySelector(".toast-close").addEventListener("click", hide);
    toastHasAction = true;
    box.classList.add("on", "action");
    if (!sticky) toastTimer = setTimeout(hide, 2500);
  }

  function versionRow() {
    if (!canUpdate) return "";
    const date = buildInfo()?.date;
    return `<div class="version-row">
      <span>${date ? `Version ${escapeHtml(date)}` : "Version"}</span>
      <button type="button" class="complete-button" data-update-check ${checking ? "disabled" : ""}>${checking ? "Checking…" : "Check for updates"}</button>
      <button type="button" class="quiet-button" data-update-force ${forcing ? "disabled" : ""}>${forcing ? "Updating…" : "Force the update"}</button>
    </div>`;
  }

  function refreshVersionRow() {
    const check = document.querySelector("[data-update-check]");
    if (check) { check.disabled = checking; check.textContent = checking ? "Checking…" : "Check for updates"; }
    const force = document.querySelector("[data-update-force]");
    if (force) { force.disabled = forcing; force.textContent = forcing ? "Updating…" : "Force the update"; }
  }

  async function checkClicked() {
    if (checking) return;
    checking = true;
    refreshVersionRow();
    try {
      const result = await checkForUpdate();
      if (result === "updated") toastAction("New version installed", "Reload", () => location.reload(), { sticky: true });
      else if (result === "latest") toast("Up to date");
      else if (result === "installing") toast("Updating…");
      else if (result === "offline") toast("No network");
      else toast("Could not check for updates");
    } finally {
      checking = false;
      refreshVersionRow();
    }
  }

  async function forceClicked() {
    if (forcing || !confirm("Fetch the latest version and reload? Saved lessons stay.")) return;
    forcing = true;
    refreshVersionRow();
    toast("Downloading the update…", { sticky: true });
    if (!(await forceRefresh())) {
      forcing = false;
      refreshVersionRow();
      toast("Update failed. Try again with a network.");
    }
  }

  // Registers the worker, checks for a new build at key moments, and reloads
  // or offers a reload when one takes over.
  function mountUpdates() {
    // No controller at load means a first install: nothing to announce.
    const hadController = Boolean(navigator.serviceWorker.controller);
    const loadedAt = Date.now();
    let interacted = false;
    let announced = null;
    window.addEventListener("touchstart", () => { interacted = true; }, { passive: true, once: true });
    window.addEventListener("keydown", () => { interacted = true; }, { once: true });

    function onNewVersion(version) {
      const current = buildInfo()?.version || null;
      if (version && current && version === current) return;
      if (version && version === announced) return;
      if (version) announced = version;
      if (Date.now() - loadedAt < AUTO_RELOAD_WINDOW_MS && !interacted) {
        location.reload();
        return;
      }
      toastAction("New version available", "Reload", () => location.reload(), { sticky: true });
    }

    navigator.serviceWorker.register(`${BASE}sw.js`, { scope: BASE }).then((reg) => {
      skipWaiting(reg.waiting);
      refreshOfflineStatus();
      const check = () => {
        if (Date.now() - lastCheck >= CHECK_THROTTLE_MS) updateRegistration(reg);
      };
      check();
      document.addEventListener("visibilitychange", () => {
        if (document.visibilityState === "visible") check();
      });
      window.addEventListener("online", check);
      window.addEventListener("pageshow", check);
      reg.addEventListener("updatefound", () => {
        const installing = reg.installing;
        if (!installing || !hadController) return;
        installing.addEventListener("statechange", () => {
          if (installing.state === "installed") skipWaiting(installing);
          if (installing.state === "installed" || installing.state === "activated") askVersion(installing).then(onNewVersion);
        });
      });
    }).catch(() => {
      // No worker, or offline with one already at work.
      noWorker = navigator.onLine && !navigator.serviceWorker.controller;
      refreshOfflineStatus();
    });
    navigator.serviceWorker.addEventListener("controllerchange", () => {
      if (!hadController) return;
      askVersion(navigator.serviceWorker.controller).then(onNewVersion);
    });
    // The worker posts ACTIVATED to every open page: an iOS home-screen app
    // resumes without navigating, so this is how it learns of a new version.
    // Not gated on hadController: a first install posts this page's own build.
    navigator.serviceWorker.addEventListener("message", (event) => {
      if (!event.data || event.data.type !== "ACTIVATED") return;
      onNewVersion(event.data.version || null);
      refreshOfflineStatus();
    });
  }

  // Round indicator for the pull: follows the finger (a number from 0 to 1),
  // spins while checking, folds away when done.
  let pullBox = null;
  let pullTimer = 0;

  function pullIndicator(state) {
    if (!pullBox) {
      pullBox = document.createElement("div");
      pullBox.id = "pullfx";
      pullBox.setAttribute("aria-hidden", "true");
      pullBox.innerHTML = '<svg viewBox="0 0 24 24"><path d="M12 2v8M8 6l4-4 4 4M6.5 12a5.5 5.5 0 1011 0"/></svg>';
      document.body.appendChild(pullBox);
    }
    clearTimeout(pullTimer);
    if (typeof state === "number") {
      const p = Math.max(0, Math.min(1, state));
      pullBox.classList.remove("spinning", "settling");
      pullBox.classList.add("on");
      pullBox.style.opacity = String(p);
      pullBox.style.transform = `translate3d(-50%, ${p * 44 - 6}px, 0) rotate(${p * 200}deg)`;
    } else if (state === "spinning") {
      pullBox.classList.add("on", "spinning");
      pullBox.style.opacity = "1";
      pullBox.style.transform = "translate3d(-50%, 34px, 0)";
    } else {
      pullBox.classList.remove("spinning");
      pullBox.classList.add("settling");
      pullBox.style.opacity = "0";
      pullTimer = setTimeout(() => {
        pullBox.classList.remove("on", "settling");
        pullBox.style.transform = "";
      }, 220);
    }
  }

  function pullToast(result) {
    // A "Reload" toast that appeared meanwhile stays.
    if (toastHasAction) return;
    const date = buildInfo()?.date;
    if (result === "installing") toast("Updating…");
    // "latest" means the active worker serves this page's build, so the page's date is that build's.
    else if (result === "latest") toast(date ? `Up to date (version ${date})` : "Up to date");
    else if (result === "offline") toast("No network");
    else toast("Could not check for updates");
  }

  // Pull down at the top of the page to check for an update. Passive listeners
  // only, so native scrolling is never blocked.
  function mountPullToRefresh() {
    let startY = 0;
    let pulling = false;
    let busy = false;
    const atTop = () => window.scrollY <= PULL_TOP_SLACK;
    const stop = () => {
      if (pulling) pullIndicator("idle");
      pulling = false;
    };
    window.addEventListener("touchstart", (event) => {
      const touch = event.touches[0];
      // The sidebar scrolls on its own, whether open on a phone or fixed beside the page.
      pulling = !busy && atTop() && event.touches.length === 1 && Boolean(touch)
        && !(event.target instanceof Element && event.target.closest(".sidebar"));
      if (pulling) startY = touch.clientY;
    }, { passive: true });
    window.addEventListener("touchmove", (event) => {
      if (!pulling) return;
      const touch = event.touches[0];
      if (!touch || !atTop()) { stop(); return; }
      pullIndicator(Math.max(0, (touch.clientY - startY) / PULL_DISTANCE));
    }, { passive: true });
    window.addEventListener("touchcancel", stop, { passive: true });
    window.addEventListener("touchend", (event) => {
      if (!pulling) return;
      pulling = false;
      const touch = event.changedTouches[0];
      if (!touch || !atTop() || touch.clientY - startY <= PULL_DISTANCE) { pullIndicator("idle"); return; }
      busy = true;
      pullIndicator("spinning");
      pullCheck().then((result) => {
        pullIndicator("done");
        if (result === "ready") location.reload();
        else pullToast(result);
      }).finally(() => { busy = false; });
    }, { passive: true });
  }

  function footer() {
    return `<footer class="site-footer"><span>Build ML From Scratch</span><nav>${DATA.guides.slice(1, 5).map((page) => `<button data-route="${page.id}">${escapeHtml(page.shortTitle)}</button>`).join("")}</nav><span>Local-first · no account required</span></footer>`;
  }

  function search(query, target) {
    const terms = query.toLowerCase().trim().split(/\s+/).filter(Boolean);
    if (!terms.length) { target.hidden = true; target.innerHTML = ""; return; }
    const results = pages.map((page) => {
      const haystack = `${page.title}\n${page.markdown}`.toLowerCase();
      const matches = terms.reduce((sum, term) => sum + haystack.split(term).length - 1, 0);
      const first = Math.max(0, haystack.indexOf(terms[0]));
      const excerpt = page.markdown.slice(Math.max(0, first - 55), first + 170).replace(/[#*`_[\]()>|]/g, " ").replace(/\s+/g, " ").trim();
      return { page, matches, excerpt };
    }).filter((result) => result.matches > 0).sort((a, b) => b.matches - a.matches).slice(0, 8);
    target.hidden = false;
    target.innerHTML = `<div class="search-results-label">${results.length ? `${results.length} best matches` : "No matches"}</div>${results.map(({ page, excerpt }) => `<button type="button" data-route="${page.id}"><strong>${escapeHtml(page.title)}</strong><span>${escapeHtml(excerpt || "Open lesson")}</span></button>`).join("")}`;
    bindRoutes(target);
  }

  // Figures load as they come into view and push the text down: a scroll that
  // passes them would stop short. Load those above the section first.
  async function showSection(id) {
    // GitHub's ids keep both dashes of "Part 1 — Learn"; slugify makes them one.
    const heading = document.getElementById(id) || document.getElementById(id.replace(/-+/g, "-"));
    if (!heading) return;
    const above = [...document.querySelectorAll(".markdown-body img")]
      .filter((image) => heading.compareDocumentPosition(image) & Node.DOCUMENT_POSITION_PRECEDING);
    for (const image of above) image.loading = "eager";
    const loaded = above.filter((image) => !image.complete)
      .map((image) => new Promise((done) => { image.onload = image.onerror = done; }));
    if (loaded.length) await Promise.race([Promise.all(loaded), sleep(1000)]);
    heading.scrollIntoView({ behavior: "smooth" });
    // The keyboard goes on from the section, not from the link.
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
  }

  function bindRoutes(root = document) {
    root.querySelectorAll("[data-route]").forEach((button) => {
      button.addEventListener("click", (event) => {
        event.preventDefault();
        const id = button.dataset.route;
        choose(id);
        // A link keeps its English anchor; a translated lesson says which of
        // its headings that is.
        const anchor = button.dataset.anchor;
        const heading = ((pages.find((page) => page.id === id) || {}).anchors || {})[anchor] || anchor;
        if (anchor) setTimeout(() => showSection(heading), 40);
      });
    });
    root.querySelectorAll("[data-section]").forEach((link) => {
      link.addEventListener("click", (event) => {
        event.preventDefault();
        showSection(link.dataset.section);
      });
    });
  }

  function bind() {
    bindRoutes();
    const sidebarElement = document.querySelector(".sidebar");
    const toggle = document.querySelector(".nav-toggle");
    toggle?.addEventListener("click", () => sidebarElement?.classList.toggle("is-open"));
    const input = document.getElementById("course-search");
    const results = document.querySelector(".search-results");
    input?.addEventListener("input", () => search(input.value, results));

    document.querySelector("[data-contents]")?.addEventListener("toggle", ({ target }) => {
      openContents = target.open ? target.dataset.contents : null;
    });
    document.querySelectorAll("[data-question]").forEach((button) => {
      button.addEventListener("click", () => {
        const current = button.dataset.module;
        progress.answers[current] ||= {};
        progress.answers[current][button.dataset.question] = Number(button.dataset.choice);
        saveProgress();
        render();
      });
    });
    document.querySelector("[data-complete]")?.addEventListener("click", (event) => {
      const id = event.currentTarget.dataset.complete;
      progress.completed = progress.completed.includes(id)
        ? progress.completed.filter((value) => value !== id)
        : [...progress.completed, id];
      saveProgress();
      render();
    });

    document.getElementById("export-progress")?.addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(progress, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "ml-course-progress.json";
      anchor.click();
      URL.revokeObjectURL(url);
    });
    document.getElementById("import-progress")?.addEventListener("click", () => document.getElementById("progress-file")?.click());
    document.getElementById("progress-file")?.addEventListener("change", async (event) => {
      try {
        const parsed = JSON.parse(await event.target.files[0].text());
        if (!Array.isArray(parsed.completed) || typeof parsed.answers !== "object") throw new Error();
        progress = { ...emptyProgress, ...parsed, updatedAt: new Date().toISOString() };
        saveProgress();
        render();
      } catch {
        alert("That file is not a valid ML course progress export.");
      }
    });
    document.querySelectorAll(".lang-switch a").forEach((link) => {
      link.addEventListener("click", () => {
        try { localStorage.setItem(LANG_KEY, link.dataset.lang); } catch { /* storage is blocked: the link still works */ }
        link.href = `${BASE}${shellFile(link.dataset.lang)}${location.hash}`;
      });
    });
    document.querySelector("[data-offline-save]")?.addEventListener("click", saveForOffline);
    document.querySelector("[data-update-check]")?.addEventListener("click", checkClicked);
    document.querySelector("[data-update-force]")?.addEventListener("click", forceClicked);
    showOfflineCounts();
    showDue();
    document.querySelector(".install-button")?.addEventListener("click", async () => {
      await installPrompt?.prompt();
      installPrompt = null;
      render();
    });
  }

  function render() {
    const active = route();
    const page = pages.find((candidate) => candidate.id === active);
    document.getElementById("app").innerHTML = `<div class="course-shell">${sidebar(active)}<div class="course-main">${topbar()}${page ? lesson(page) : home()}${footer()}</div></div>`;
    bind();
  }

  // On a phone the sidebar slides over the page: a tap outside it, or Escape, closes it.
  function closeSidebar() { document.querySelector(".sidebar.is-open")?.classList.remove("is-open"); }
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".sidebar, .nav-toggle")) closeSidebar();
  });
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeSidebar(); });

  window.addEventListener("hashchange", () => { window.scrollTo(0, 0); render(); });
  // Back from the review list, the browser may show the page as it was left.
  window.addEventListener("pageshow", (event) => { if (event.persisted) render(); });
  window.addEventListener("online", render);
  window.addEventListener("offline", render);
  window.addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    installPrompt = event;
    render();
  });

  if (canUpdate) {
    mountUpdates();
    mountPullToRefresh();
    saveLanguageFiles();
    window.addEventListener("online", saveLanguageFiles);
  }
  render();
})();
