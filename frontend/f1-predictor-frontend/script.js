/* PREDICTION DEMO */
function predict() {
  const driver = document.getElementById("driver").value.trim() || "Selected driver";
  const team = document.getElementById("constructor").value.trim() || "selected team";
  const race = document.getElementById("race").value.trim() || "selected race";

  const results = ["P1 🏆", "P2 🔥", "P3 ⚡", "P4 🚀", "P5 🏁"];
  const randomResult = results[Math.floor(Math.random() * results.length)];

  const resultBox = document.getElementById("result");
  const heading = document.createElement("span");
  heading.className = "text-white";
  heading.textContent = "SIMULATED EXAMPLE READY";

  const label = document.createElement("span");
  label.className = "text-white";
  label.textContent = "Example finishing position:";

  // Append user input as text, never as HTML.
  const br = () => document.createElement("br");
  resultBox.replaceChildren(
    heading, br(), br(),
    driver + " with " + team, br(),
    "Track: " + race, br(), br(),
    label, " " + randomResult, br(),
    "Random demo output — not a model prediction."
  );

  resultBox.classList.add("result-pulse");

  setTimeout(() => {
    resultBox.classList.remove("result-pulse");
  }, 900);
}

/* SCROLL REVEAL */
const revealElements = document.querySelectorAll(".reveal");

function revealOnScroll() {
  revealElements.forEach((element) => {
    const elementTop = element.getBoundingClientRect().top;
    const windowHeight = window.innerHeight;

    if (elementTop < windowHeight - 120) {
      element.classList.add("active");
    }
  });
}

window.addEventListener("scroll", revealOnScroll);
window.addEventListener("load", revealOnScroll);

/* HERO MOUSE GLOW MOVEMENT */
const heroGlow = document.querySelector(".hero-glow");

document.addEventListener("mousemove", (e) => {
  if (!heroGlow) return;

  const x = (e.clientX / window.innerWidth - 0.5) * 80;
  const y = (e.clientY / window.innerHeight - 0.5) * 50;

  heroGlow.style.transform = `translate(${x}px, ${y}px)`;
});

/* CYBER TYPING EFFECT */
const title = document.querySelector(".neon-text");

if (title) {
  title.style.opacity = "0";

  setTimeout(() => {
    title.style.opacity = "1";
    title.style.transition = "opacity 1s ease";
  }, 400);
}