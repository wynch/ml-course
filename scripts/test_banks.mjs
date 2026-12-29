// Tests of the quiz banks and of quizzes/review.js, for every classic quiz in
// every language. Needs `python3 scripts/i18n.py build` first.
//
//   node scripts/test_banks.mjs

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

import { dueCards, leitnerStore } from "../learnkit/lk-leitner.js";
import { gradeQuestion } from "../learnkit/lk-quiz.js";
import { todayKey } from "../learnkit/lk-util.js";
import { bank, readPage } from "./build_banks.mjs";

const quizzes = fileURLToPath(new URL("../quizzes/", import.meta.url));
const read = (name) => readFileSync(join(quizzes, name), "utf8");
const ids = readdirSync(quizzes).filter((name) => /^\w+\.html$/.test(name) && read(name).includes('src="review.js"')).map((name) => name.slice(0, -5));
const LANGS = ["", ".fr", ".es"];

/** The right answer to a question, and wrong ones. */
function answers(q) {
  if (q.kind === "numeric") return { right: q.answer, wrong: [q.answer + 2 * q.tol + 1] };
  const all = q.options.map((_, i) => i);
  if (q.kind === "multi") return { right: q.answer, wrong: all.map((i) => [i]).filter((pick) => pick[0] !== q.answer[0] || q.answer.length > 1) };
  return { right: q.answer, wrong: all.filter((i) => i !== q.answer) };
}

test("every quiz page that carries its own player records its answers", () => {
  const pages = readdirSync(quizzes).filter((name) => /^\d\w*\.html$/.test(name) && !read(name).includes("<lk-quiz"));
  assert.deepEqual(pages.map((name) => name.slice(0, -5)), ids);
  assert.ok(ids.length >= 37, `${ids.length} pages`);
});

test("a bank says what its page says, in every language", () => {
  for (const id of ids) {
    const key = (quiz) => quiz.questions.map((q) => [q.id, q.kind, q.answer, q.options?.length]);
    const english = bank(id, read(`${id}.html`));
    for (const lang of LANGS) {
      const where = `${id}${lang}`;
      const built = JSON.parse(read(`${where}.json`));
      assert.deepEqual(built, bank(id, read(`${where}.html`)), `${where}.json is out of date: run i18n.py build`);
      assert.equal(built.id, `ml-course-${id}`);
      assert.deepEqual(key(built), key(english), `${where}: another answer key than the English`);
      const page = readPage(read(`${where}.html`));
      built.questions.forEach((q, index) => {
        const { right, wrong } = answers(q);
        for (const answer of [right, ...wrong]) {
          assert.equal(gradeQuestion(q, answer), page.grade(page.questions[index], answer), `${where} ${q.id}: graded two ways`);
        }
        assert.ok(gradeQuestion(q, right), `${where} ${q.id}: its key is not right`);
        // The edges of the tolerance, as a learner types them.
        for (const edge of q.tol ? [q.answer - q.tol, q.answer + q.tol] : []) {
          const typed = String(Number(edge.toFixed(6)));
          assert.ok(gradeQuestion(q, typed) && page.grade(page.questions[index], Number(typed)), `${where} ${q.id}: ${typed} is within ±${q.tol}`);
        }
        const texts = [q.text, q.explain, ...(q.options ?? [])];
        assert.ok(texts.every((text) => typeof text === "string" && text.trim()), `${where} ${q.id}: a hole in its text`);
      });
    }
  }
});

test("a missed question enters the boxes, a right one does not", async () => {
  const kept = new Map();
  const localStorage = {
    getItem: (key) => kept.get(key) ?? null, setItem: (key, value) => void kept.set(key, String(value)),
    removeItem: (key) => void kept.delete(key), key: (n) => [...kept.keys()][n] ?? null, get length() { return kept.size; },
  };
  Object.defineProperty(globalThis, "localStorage", { value: localStorage, configurable: true });
  const boxes = leitnerStore({ app: "ml-course" });

  for (const id of ids) {
    for (const lang of LANGS) {
      const name = `${id}${lang}`;
      kept.clear();
      const [before, missed, hit] = JSON.parse(read(`${name}.json`)).questions;
      const save = (given) => kept.set(`mlcourse-quiz-${id}`, JSON.stringify({ answers: given }));
      const given = { [before.id]: answers(before).wrong[0] };
      save(given); // answered before review.js existed: left alone

      const heard = {};
      const location = { protocol: "https:", pathname: `/ml-course/quizzes/${name}.html`, href: `https://x.test/ml-course/quizzes/${name}.html` };
      const context = vm.createContext({ localStorage, location, URL, window: { addEventListener: (type, run) => { heard[type] = run; } } });
      const script = read(`${name}.html`).match(/<script>([\s\S]*?)<\/script>/)[1];
      try { vm.runInContext(script, context); } catch { /* it wants the page */ }
      new vm.Script(read("review.js"), {
        filename: join(quizzes, "review.js"), importModuleDynamically: vm.constants.USE_MAIN_CONTEXT_DEFAULT_LOADER,
      }).runInContext(context);

      save(Object.assign(given, { [missed.id]: answers(missed).wrong[0] }));
      heard.click();
      save(Object.assign(given, { [hit.id]: answers(hit).right }));
      heard.keydown();
      for (let wait = 0; wait < 50 && !Object.keys(boxes.get().items).length; wait += 1) await new Promise((done) => setTimeout(done, 2));

      const card = { b: 1, d: todayKey(), src: `/ml-course/quizzes/${name}.json`, quiz: `ml-course-${id}`, q: missed.id };
      assert.deepEqual(boxes.get().items, { [`ml-course-${id}#${missed.id}`]: card }, name);
      save({}); // "Reset quiz"
      heard.click();
      assert.equal(dueCards(boxes.get(), todayKey()).length, 1, `${name}: reset loses the card`);
    }
  }
});
