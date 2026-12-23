"""Build a local review page. No server, network access or API key is needed."""

from html import escape
import json
from pathlib import Path

from prompts import REQUEST


def write_review(path: Path, groups: list[dict]) -> None:
    """Embed only the fields needed to judge the work and sign off this exact draft."""
    items = []
    for group in groups:
        item = {k: group[k] for k in ("group_id", "fingerprint", "question", "correct_answer", "split")}
        item["notes"] = group["verification"]["notes"]
        item["rows"] = [
            {k: row[k] for k in ("variant", "student_reasoning", "student_wrong_answer",
                                 "teacher_diagnosis", "teacher_response")}
            for row in group["rows"]
        ]
        items.append(item)

    # A literal closing script tag would terminate even a non-executable JSON block.
    data = json.dumps(items, ensure_ascii=True, allow_nan=False)
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    path.parent.mkdir(parents=True, exist_ok=True)
    page = PAGE.replace("SHARED_REQUEST", escape(REQUEST))
    path.write_text(page.replace("REVIEW_DATA", data), encoding="utf-8")


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Math tutor · Quartet review</title>
<style>
* {box-sizing:border-box}
[hidden] {display:none !important}
body {margin:0 auto; padding:22px 4vw 50px; max-width:1220px; background:#f6f6f1;
      color:#163039; font:16px/1.5 system-ui,sans-serif; overflow-wrap:anywhere}
h1,h2,p {margin:0}
h1 {font:normal clamp(24px,4vw,34px) Georgia,serif}
h2 {font-size:17px}
small,.muted {color:#53656b; font-size:14px}
.line {display:flex; flex-wrap:wrap; align-items:center; gap:10px}
.spread {justify-content:space-between}
button,select,textarea {border:1px solid #b9c7c4; border-radius:8px; background:white;
  color:inherit; font:inherit; font-size:15px; padding:10px 14px; max-width:100%}
button,select,summary {cursor:pointer}
button {font-weight:600}
button.primary {background:#006553; color:white; border-color:#006553}
button:disabled {opacity:.48; cursor:default}
:focus-visible {outline:3px solid #2578b5; outline-offset:2px}
button:hover:enabled {box-shadow:0 0 0 2px #94c9b9}
progress {display:block; width:100%; height:7px; accent-color:#00715b; margin:14px 0 22px}
nav {margin-bottom:16px}
select {flex:1; min-width:0}
.panel,article {padding:20px; background:white; border:1px solid #d7dedb; border-radius:12px}
#question {font:normal 21px/1.4 Georgia,serif; margin:10px 0 16px}
.prose {white-space:pre-wrap}
.label {font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.075em; color:#48626a}
#status {font-size:14px; padding:3px 12px; border-radius:16px; background:#f9edcd; color:#764712}
#status[data-decision=approve] {background:#d6efe5; color:#00523f}
#status[data-decision=reject],#reject {background:#fff1ea; color:#913a28}
#work {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; margin:14px 0}
article h2 {color:#006553; margin-bottom:10px}
.target {border-top:1px solid #d7dedb; margin-top:15px}
.target .label {margin:13px 0 3px}
.hint {color:#005846; font-weight:500}
#answer,details {padding:12px 16px; background:#e8f1ed; border-radius:8px; margin-top:12px}
details {margin:0 0 14px}
summary {font-weight:600}
fieldset {padding:0; margin:12px 0; border:0; min-width:0}
label {display:flex; gap:10px; align-items:flex-start; padding:6px 0}
input[type=checkbox] {accent-color:#006553; width:19px; height:19px; margin:3px 0; flex:none}
textarea {display:block; width:100%; resize:vertical; margin-bottom:14px}
footer {margin-top:16px}
@media(max-width:690px){
  #work {grid-template-columns:minmax(0,1fr)}
  nav select {order:-1; flex-basis:100%}
  nav button {flex:1}
  .panel,article {padding:15px}
}
</style>
<header class="line spread">
  <h1>Math tutor · Quartet review</h1>
  <div class="line">
    <span id="count" aria-live="polite"></span>
    <button id="save" disabled>Download decisions</button>
  </div>
</header>
<progress id="progress" aria-label="Groups reviewed" value="0" max="1"></progress>
<noscript>Enable JavaScript to review these drafts offline.</noscript>
<p id="empty" hidden>No groups passed the automatic checks. There is nothing to review yet.</p>
<main hidden>
  <nav class="line" aria-label="Choose a group">
    <button id="previous">← Previous</button>
    <select id="picker" aria-label="Group"></select>
    <button id="next">Next →</button>
  </nav>
  <section class="panel" aria-label="Problem">
    <div class="line spread"><span class="label" id="split"></span><span id="status" role="status"></span></div>
    <p id="question" class="prose"></p>
    <p class="muted">All four students ask “SHARED_REQUEST”</p>
    <div class="line spread">
      <p class="muted">Read the work first. Can you reconstruct each result and identify the first mistake?</p>
      <button id="reveal" aria-expanded="false">Reveal answers and feedback</button>
    </div>
    <div id="answer" hidden></div>
  </section>
  <section id="work" aria-label="Original attempts and paraphrases"></section>
  <template id="attempt">
    <article>
      <h2></h2>
      <p class="prose reasoning"></p>
      <div class="target" hidden>
        <div class="label">Student answer</div><p class="wrong"></p>
        <div class="label">Private diagnosis</div><p class="prose diagnosis"></p>
        <div class="label">Question for the student</div><p class="prose hint"></p>
      </div>
    </article>
  </template>
  <details id="auto" hidden>
    <summary>Automated review notes</summary><p class="prose" id="autoNotes"></p>
  </details>
  <section class="panel">
    <h2>Human review</h2>
    <p id="guidance" class="muted"></p>
    <fieldset id="checks" aria-label="Approval checklist" hidden>
      <label><input type="checkbox">The key is correct. All four attempts support the same wrong answer.</label>
      <label><input type="checkbox">A and B make different, plausible mistakes that call for different help.</label>
      <label><input type="checkbox">A′ and B′ preserve the steps, error, confidence and request of their originals.</label>
      <label><input type="checkbox">Each diagnosis fits the work. Each hint asks one targeted question, preserves the teaching idea across paraphrases and gives away neither the correction nor the answer.</label>
    </fieldset>
    <label for="notes">Reviewer notes <small>Required to reject</small></label>
    <textarea id="notes" rows="2"></textarea>
    <div class="line">
      <button id="approve" class="primary" disabled>Approve group</button>
      <button id="reject" disabled>Reject group</button>
      <button id="undo" hidden>Reopen decision</button>
    </div>
  </section>
  <footer class="muted">Download decisions.json before closing. Only approved and rejected groups are included.
    This page keeps your choices in memory and sends nothing online.</footer>
</main>
<script type="application/json" id="groups">REVIEW_DATA</script>
<script>
"use strict";
const el = id => document.getElementById(id);
const groups = JSON.parse(el("groups").textContent);
const boxes = [...el("checks").querySelectorAll("input")];
const labels = {pending: "Pending", approve: "Approved", reject: "Rejected"};
const reviews = groups.map(() => ({decision:"pending", notes:"", checks:boxes.map(() => false)}));
let current = 0, visible = false, dirty = false;

function decisions() {
  return reviews.flatMap(({decision, notes}, i) => {
    if (decision === "pending") return [];
    const {group_id, fingerprint} = groups[i];
    return [{group_id, fingerprint, decision, notes:notes.trim()}];
  });
}

function controls() {
  const review = reviews[current];
  const decided = review.decision !== "pending";
  el("checks").hidden = !visible;
  el("checks").disabled = el("notes").disabled = decided;
  el("approve").disabled = decided || !visible || !review.checks.every(Boolean);
  el("reject").disabled = decided || !review.notes.trim();
  el("undo").hidden = !decided;
  el("guidance").textContent = decided ? "Reopen to change your decision." :
    visible ? "Confirm all four checks to approve the entire group." :
              "Reveal the answers and feedback to complete the approval checklist.";
}

function showDecision() {
  const count = decisions().length;
  const decision = reviews[current].decision;
  el("status").dataset.decision = decision;
  el("status").textContent = labels[decision];
  el("picker").options[current].textContent =
    (current + 1) + ". " + groups[current].group_id + " · " + labels[decision];
  el("count").textContent = count + " of " + groups.length + " reviewed";
  el("progress").value = count;
  el("save").disabled = !count && !dirty;
  controls();
}

function reveal(value) {
  visible = value;
  el("reveal").textContent = visible ? "Hide answers and feedback" : "Reveal answers and feedback";
  el("reveal").setAttribute("aria-expanded", String(visible));
  el("answer").hidden = !visible;
  el("auto").hidden = !visible || !groups[current].notes;
  el("auto").open = false;
  document.querySelectorAll(".target").forEach(node => node.hidden = !visible);
  controls();
}

function show(i) {
  current = i;
  const group = groups[i];
  el("picker").selectedIndex = i;
  el("previous").disabled = i === 0;
  el("next").disabled = i === groups.length - 1;
  el("split").textContent = group.split + " · " + group.group_id;
  el("question").textContent = group.question;
  el("answer").textContent = "Correct answer · " + group.correct_answer;
  el("autoNotes").textContent = group.notes;
  el("work").replaceChildren();
  for (const row of group.rows) {
    const card = el("attempt").content.cloneNode(true);
    const kind = row.variant.endsWith("′") ? "Paraphrase" : "Original";
    card.querySelector("h2").textContent = row.variant + " · " + kind;
    card.querySelector(".reasoning").textContent = row.student_reasoning;
    card.querySelector(".wrong").textContent = row.student_wrong_answer;
    card.querySelector(".diagnosis").textContent = row.teacher_diagnosis;
    card.querySelector(".hint").textContent = row.teacher_response;
    el("work").append(card);
  }
  boxes.forEach((box, k) => box.checked = reviews[i].checks[k]);
  el("notes").value = reviews[i].notes;
  reveal(false);
  showDecision();
}

function choose(value) {
  if (el(value === "pending" ? "undo" : value).disabled) return;
  reviews[current].decision = value;
  dirty = true;
  showDecision();
}

el("picker").onchange = () => show(el("picker").selectedIndex);
el("previous").onclick = () => show(current - 1);
el("next").onclick = () => show(current + 1);
el("reveal").onclick = () => reveal(!visible);
boxes.forEach((box, k) => box.onchange = () => {
  reviews[current].checks[k] = box.checked;
  controls();
});
el("notes").oninput = () => {
  reviews[current].notes = el("notes").value;
  controls();
};
el("approve").onclick = () => choose("approve");
el("reject").onclick = () => choose("reject");
el("undo").onclick = () => choose("pending");
el("save").onclick = () => {
  const blob = new Blob([JSON.stringify(decisions(), null, 2)], {type:"application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "decisions.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  dirty = false;
  showDecision();
};
window.onbeforeunload = event => {
  if (dirty) { event.preventDefault(); event.returnValue = true; }
};
if (groups.length) {
  groups.forEach((g, i) => el("picker").add(new Option((i + 1) + ". " + g.group_id + " · Pending")));
  el("progress").max = groups.length;
  document.querySelector("main").hidden = false;
  show(0);
} else {
  el("empty").hidden = false;
}
</script>
</html>
"""
