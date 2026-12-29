// Turns each quiz page that carries its own player (00a to 33) into a learnkit
// question bank, so review.html can ask a missed question again.
//
//   node scripts/build_banks.mjs <course folder>
//
// quizzes/04.html -> quizzes/04.json, quizzes/04.fr.html -> quizzes/04.fr.json.
// The page is the only source: a bank is build output, ignored by git. Run by
// `python3 scripts/i18n.py build`, once the translated pages are written.

import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import vm from "node:vm";

import { checkQuiz } from "../learnkit/lk-quiz.js";

const LANGS = ["", ".fr", ".es"];
// The line that makes a page record its answers, so it needs a bank.
const RECORDS = '<script src="review.js"></script>';

const escape = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** The page's own data and grader, read by running its script without a page. */
export function readPage(html) {
  const script = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((found) => found[1]).join("\n");
  const context = vm.createContext({});
  // Some players go on to draw the page; the questions are set by then.
  try { vm.runInContext(script, context); } catch (error) { if (!/document/.test(error.message)) throw error; }
  return vm.runInContext(`({
    questions: typeof QUESTIONS === "undefined" ? QUIZ.questions : QUESTIONS,
    grade: typeof gradeQuestion === "undefined" ? gradeOne : gradeQuestion,
  })`, context);
}

/** Quizzes 03 and 04 write their questions in the page, not in the script. */
function drawn(html, id) {
  const card = html.split(`id="card-${id}"`)[1]?.split("</section>")[0] ?? "";
  const inside = (pattern) => card.match(pattern)?.[1];
  return {
    text: inside(/<p class="qprompt">([\s\S]*?)<\/p>/),
    file: inside(/<p class="codefile">([\s\S]*?)<\/p>/),
    code: inside(/<pre class="code">([\s\S]*?)<\/pre>/),
    options: [...card.matchAll(/<span class="txt">([\s\S]*?)<\/span><\/button>/g)].map((found) => found[1]),
  };
}

function bankQuestion(q, html) {
  const nested = q.code && typeof q.code === "object"; // 07 and 08: {file, text}
  const parts = q.text ?? q.prompt
    ? {
      text: q.text ?? q.prompt,
      file: q.file || nested ? escape(nested ? q.code.file : q.file) : "",
      code: q.code ? escape(nested ? q.code.text : q.code) : "",
      options: q.options,
    }
    : drawn(html, q.id);
  const numeric = q.kind === "numeric" ? (typeof q.answer === "object" ? q.answer : { value: q.answer, tol: q.tol ?? 0 }) : null;
  // The pages' own slack for rounding: without it 0.1 falls outside 0.098 ± 0.002.
  const tol = numeric?.tol && numeric.tol + 1e-9;
  return {
    id: q.id,
    kind: q.kind,
    topic: q.topic,
    text: parts.text
      + (parts.file ? `<span class="codefile">${parts.file}</span>` : "")
      + (parts.code ? `<pre class="code">${parts.code}</pre>` : ""),
    ...(numeric ? { answer: numeric.value, tol, unit: q.unit } : { options: parts.options, answer: q.answer }),
    explain: q.explain,
  };
}

export function bank(id, html) {
  const quiz = { id: `ml-course-${id}`, title: id, questions: readPage(html).questions.map((q) => bankQuestion(q, html)) };
  const faults = checkQuiz(quiz);
  for (const q of quiz.questions) if (!q.text || !q.explain) faults.push(`question ${q.id}: no text or no explanation`);
  if (faults.length) throw new Error(`quizzes/${id}.html: ${faults.join("; ")}`);
  return JSON.parse(JSON.stringify(quiz)); // plain data: the page's lists belong to its own context
}

export function main(root) {
  const folder = join(root, "quizzes");
  let count = 0;
  for (const name of readdirSync(folder)) {
    const id = name.match(/^(\w+)\.html$/)?.[1];
    if (!id || !readFileSync(join(folder, name), "utf8").includes(RECORDS)) continue;
    for (const lang of LANGS) {
      // A page not translated yet lends its English to that language's bank.
      const page = join(folder, `${id}${lang}.html`);
      const html = readFileSync(existsSync(page) ? page : join(folder, name), "utf8");
      writeFileSync(join(folder, `${id}${lang}.json`), `${JSON.stringify(bank(id, html), null, 1)}\n`);
      count += 1;
    }
  }
  console.log(`banks: ${count} question banks written for quizzes/review.html`);
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) main(process.argv[2] ?? ".");
