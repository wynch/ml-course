// The last script of every quiz page that carries its own player. When a
// question is answered, it tells learnkit's review boxes, so a missed one
// comes back in review.html ("Due today") with those of the other quizzes.
//
// It reads the answer from where the page saves it and grades it by the
// page's own rule, so the player needs no change. The question itself is
// read later from the bank scripts/build_banks.mjs makes from the page.
"use strict";
(() => {
  // A page opened as a file cannot load a module: it stays a plain quiz.
  if (!/^https?:$/.test(location.protocol)) return;
  const page = location.pathname.split("/").pop().replace(/\.html$/, ""); // "04", "04.fr"
  const id = page.split(".")[0];
  const questions = typeof QUESTIONS === "undefined" ? QUIZ.questions : QUESTIONS;
  const grade = typeof gradeQuestion === "undefined" ? gradeOne : gradeQuestion;
  const kit = Promise.all([import("../learnkit/lk-leitner.js"), import("../learnkit/lk-util.js")]);
  kit.catch(() => { /* offline before it was saved: the quiz still works */ });

  function saved() {
    try {
      return (JSON.parse(localStorage.getItem(`mlcourse-quiz-${id}`)) || {}).answers || {};
    } catch {
      return {};
    }
  }

  let known = saved(); // answers from before are left alone
  function look() {
    const answers = saved();
    const fresh = questions.filter((q) => q.id in answers && !(q.id in known));
    known = answers;
    if (!fresh.length) return;
    kit.then(([{ leitnerStore, record }, { todayKey }]) => {
      const boxes = leitnerStore({ app: "ml-course" });
      const src = new URL(`${page}.json`, location.href).pathname;
      for (const q of fresh) {
        record(boxes, { src, quiz: `ml-course-${id}`, q: q.id }, grade(q, answers[q.id]), todayKey());
      }
    }, () => {});
  }
  // The page saves inside its own handlers, which run before the window's.
  window.addEventListener("click", look);
  window.addEventListener("keydown", look);
})();
