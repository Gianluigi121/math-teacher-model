"""Build a local review page. No server, network access or API key is needed."""

from html import escape
import json
from pathlib import Path

from prompts import REQUEST

# Keep the review page limited to what a reviewer needs to see or export.
GROUP_FIELDS = ("group_id", "fingerprint", "question", "correct_answer", "split")
ATTEMPT_FIELDS = (
    "variant", "student_reasoning", "student_wrong_answer", "teacher_diagnosis", "teacher_response",
)


def write_review(path: Path, groups: list[dict]) -> None:
    """Write a standalone page for reviewing each group of four student attempts."""
    items = []
    for group in groups:
        item = {field: group[field] for field in GROUP_FIELDS}
        item["notes"] = group["verification"]["notes"]
        item["rows"] = [
            {field: row[field] for field in ATTEMPT_FIELDS}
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
const boxes = [...el("checks").querySelectorAll("input")];
const labels = {pending: "Pending", approve: "Approved", reject: "Rejected"};

// Keep each group's draft and the reviewer's choices together as they navigate.
const groups = JSON.parse(el("groups").textContent);
const reviews = groups.map(group => ({
  group,
  decision: "pending",
  notes: "",
  checks: boxes.map(() => false)
}));
let current = 0;
let feedbackVisible = false;
let unsavedChanges = false;

function completedReviews() {
  return reviews.filter(review => review.decision !== "pending");
}

function pickerLabel(index) {
  const {group, decision} = reviews[index];
  return `${index + 1}. ${group.group_id} · ${labels[decision]}`;
}

function updateControls() {
  const review = reviews[current];
  const decided = review.decision !== "pending";
  el("checks").hidden = !feedbackVisible;
  el("checks").disabled = decided;
  el("notes").disabled = decided;
  el("approve").disabled = decided || !feedbackVisible || !review.checks.every(Boolean);
  el("reject").disabled = decided || !review.notes.trim();
  el("undo").hidden = !decided;

  const guidance = el("guidance");
  if (decided) {
    guidance.textContent = "Reopen to change your decision.";
  } else if (feedbackVisible) {
    guidance.textContent = "Confirm all four checks to approve the entire group.";
  } else {
    guidance.textContent = "Reveal the answers and feedback to complete the approval checklist.";
  }
}

function updateStatus() {
  const count = completedReviews().length;
  const decision = reviews[current].decision;
  el("status").dataset.decision = decision;
  el("status").textContent = labels[decision];
  el("picker").options[current].textContent = pickerLabel(current);
  el("count").textContent = `${count} of ${reviews.length} reviewed`;
  el("progress").value = count;
  el("save").disabled = !count && !unsavedChanges;
}

function showFeedback(visible) {
  feedbackVisible = visible;
  el("reveal").textContent = visible ? "Hide answers and feedback" : "Reveal answers and feedback";
  el("reveal").setAttribute("aria-expanded", String(visible));
  el("answer").hidden = !visible;
  el("auto").hidden = !visible || !reviews[current].group.notes;
  el("auto").open = false;
  document.querySelectorAll(".target").forEach(node => node.hidden = !visible);
  updateControls();
}

function showGroup(index) {
  current = index;
  const {group, checks, notes} = reviews[index];
  el("picker").selectedIndex = index;
  el("previous").disabled = index === 0;
  el("next").disabled = index === reviews.length - 1;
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
  boxes.forEach((box, i) => box.checked = checks[i]);
  el("notes").value = notes;
  showFeedback(false);
  updateStatus();
}

function choose(decision) {
  const button = decision === "pending" ? "undo" : decision;
  if (el(button).disabled) return;
  reviews[current].decision = decision;
  unsavedChanges = true;
  updateControls();
  updateStatus();
}

el("picker").onchange = () => showGroup(el("picker").selectedIndex);
el("previous").onclick = () => showGroup(current - 1);
el("next").onclick = () => showGroup(current + 1);
el("reveal").onclick = () => showFeedback(!feedbackVisible);
for (const [index, box] of boxes.entries()) {
  box.onchange = () => {
    reviews[current].checks[index] = box.checked;
    updateControls();
  };
}
el("notes").oninput = () => {
  reviews[current].notes = el("notes").value;
  updateControls();
};
el("approve").onclick = () => choose("approve");
el("reject").onclick = () => choose("reject");
el("undo").onclick = () => choose("pending");
el("save").onclick = () => {
  // Pending drafts never enter decisions.json.
  const decisions = completedReviews().map(({group, decision, notes}) => ({
    group_id: group.group_id,
    fingerprint: group.fingerprint,
    decision,
    notes: notes.trim()
  }));
  const blob = new Blob([JSON.stringify(decisions, null, 2)], {type:"application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "decisions.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  unsavedChanges = false;
  updateStatus();
};
window.onbeforeunload = event => {
  if (unsavedChanges) { event.preventDefault(); event.returnValue = true; }
};
if (reviews.length) {
  reviews.forEach((review, index) => el("picker").add(new Option(pickerLabel(index))));
  el("progress").max = reviews.length;
  document.querySelector("main").hidden = false;
  showGroup(0);
} else {
  el("empty").hidden = false;
}
</script>
</html>
"""
