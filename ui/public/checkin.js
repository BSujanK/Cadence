const pick = (s) => document.querySelector(s),
  form = pick("form"),
  info = pick("#message"),
  key = location.hash.slice(1),
  preview = key === "preview";
const storage = "cadence-" + key.slice(-14);
function remember(k, v) {
  try {
    if (v) localStorage.setItem(storage + k, v);
    return localStorage.getItem(storage + k);
  } catch {
    return null;
  }
}
const id =
  remember("id") ||
  Array.from(crypto.getRandomValues(new Uint8Array(16)), (x) =>
    x.toString(16).padStart(2, "0"),
  ).join("");
if (!preview) remember("id", id);
function done() {
  info.hidden = !preview;
  form.hidden = true;
  pick("section").hidden = false;
  if (preview)
    pick("section p").textContent =
      "This is a preview. Your answers were not sent.";
  window.scrollTo(0, 0);
}
function options(selector, name, labels, required = false, check = false) {
  labels.forEach((text, i) => {
    const lab = document.createElement("label"),
      input = document.createElement("input"),
      caption = document.createElement("span");
    input.type = check ? "checkbox" : "radio";
    input.name = name;
    input.required = required;
    input.value =
      name === "clarity"
        ? String(i + 1)
        : name === "answer"
          ? i === 3
            ? ""
            : String(i)
          : text;
    caption.textContent = text;
    lab.append(input, caption);
    pick(selector).append(lab);
  });
}
async function call(path, reply) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 30000);
  try {
    const res = await fetch("/" + path, {
      method: reply ? "POST" : "GET",
      headers: { "X-Room": key, "Content-Type": "application/json" },
      body: reply ? JSON.stringify(reply) : undefined,
      credentials: "omit",
      signal: controller.signal,
    });
    if (!res.ok)
      throw new Error(
        {
          410: "This check-in is closed. Ask your teacher for a new code.",
          422: "Check your answers and try again.",
          409: "This check-in is full. Tell your teacher.",
          429: "Please wait a minute and try again.",
        }[res.status] || "Please reopen the check-in.",
      );
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}
function problem(e) {
  return e.name === "Error"
    ? e.message
    : "Could not reach your teacher. Check the classroom Wi-Fi and try again.";
}
async function openForm() {
  if (!preview && remember("sent")) return done();
  try {
    const data = preview
      ? {
          title: "Surface tension in space",
          question: "What helps a water strider stay on the surface?",
          choices: ["Surface tension", "Magnetism", "Evaporation"],
          terms: ["surface tension", "microgravity", "molecules", "polar"],
        }
      : await call("question");
    info.hidden = !preview;
    info.textContent = "Preview only. No answers will be sent.";
    if (preview)
      pick("form p").textContent =
        "Try the questions below to see what students will receive.";
    pick("h1").textContent = data.title;
    options(".scale", "clarity", ["1", "2", "3", "4", "5"], true);
    options(
      ".moods",
      "feeling",
      ["Interested", "Unsure", "Frustrated", "Neutral"],
      true,
    );
    if (data.question) {
      pick("#quiz").hidden = false;
      pick("#quiz legend").textContent = data.question;
      options(".answers", "answer", [...data.choices, "Skip this question"]);
    }
    if (data.terms.length) {
      options(".chips", "understood", data.terms, false, true);
      data.terms.forEach((t) => pick("select").add(new Option(t, t)));
    } else pick("#terms").hidden = true;
    form.hidden = false;
  } catch (e) {
    info.textContent = problem(e);
  }
}
form.onsubmit = async (e) => {
  e.preventDefault();
  if (preview) return done();
  const data = new FormData(form),
    btn = pick("button"),
    answer = data.get("answer");
  btn.disabled = true;
  btn.textContent = "Sending…";
  pick(".error").textContent = "";
  try {
    await call("submit", {
      ...Object.fromEntries(data),
      id,
      clarity: Number(data.get("clarity")),
      answer: answer ? Number(answer) : null,
      understood: data.getAll("understood"),
    });
    remember("sent", "yes");
    done();
  } catch (e) {
    pick(".error").textContent = problem(e);
  } finally {
    btn.disabled = false;
    btn.textContent = "Send feedback";
  }
};
window.addEventListener("hashchange", () => location.reload());
openForm();
