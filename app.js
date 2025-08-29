document.getElementById("themeToggle")?.addEventListener("click", () => {
  document.documentElement.classList.toggle("light");
});

// Demo mock logic
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const clearBtn = document.getElementById("clearBtn");

if (startBtn) {
  startBtn.onclick = () => {
    document.getElementById("progress").innerText = "running";
    document.getElementById("word").innerText = "HELLO";
    document.getElementById("sentence").innerText = "HELLO WORLD";
  };
}
if (stopBtn) {
  stopBtn.onclick = () => {
    document.getElementById("progress").innerText = "stopped";
    document.getElementById("finalText").innerText = "HELLO WORLD";
  };
}
if (clearBtn) {
  clearBtn.onclick = () => {
    document.getElementById("progress").innerText = "idle";
    document.getElementById("word").innerText = "—";
    document.getElementById("sentence").innerText = "—";
    document.getElementById("finalText").innerText = "—";
  };
}
