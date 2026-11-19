"use strict";

(() => {
  const demo = document.querySelector("[data-classification-demo]");
  const canvas = demo.querySelector("canvas");
  const context = canvas.getContext("2d");
  if (!context) return;

  const replay = demo.querySelector("[data-classification-play]");
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const colors = getComputedStyle(demo);
  const targetColor = colors.getPropertyValue("--gene-c").trim();
  const otherColor = colors.getPropertyValue("--gene-a").trim();
  const cell = { x: 300, y: 180, rx: 242, ry: 142 };
  const nucleus = { x: 264, y: 181, rx: 100, ry: 73 };

  function cloud(shape, count, innerRadius, outerRadius, rotation) {
    return Array.from({ length: count }, (_, index) => {
      const angle = index * 2.39996 + rotation;
      const radius = innerRadius + (outerRadius - innerRadius) * Math.sqrt((index + 0.5) / count);
      return {
        x: shape.x + Math.cos(angle) * shape.rx * radius,
        y: shape.y + Math.sin(angle) * shape.ry * radius,
      };
    });
  }

  const target = cloud(nucleus, 18, 0.04, 0.81, 0.3);
  const others = cloud(cell, 55, 0.12, 0.96, 1.45);
  context.scale(2, 2);

  function outline(shape, fill, stroke, dash = []) {
    context.beginPath();
    context.ellipse(shape.x, shape.y, shape.rx, shape.ry, 0, 0, Math.PI * 2);
    context.fillStyle = fill;
    context.fill();
    context.strokeStyle = stroke;
    context.lineWidth = 1.6;
    context.setLineDash(dash);
    context.stroke();
    context.setLineDash([]);
  }

  function dots(points, color, radius, alpha) {
    context.globalAlpha = alpha;
    context.fillStyle = color;
    for (const { x, y } of points) {
      context.beginPath();
      context.arc(x, y, radius, 0, Math.PI * 2);
      context.fill();
    }
  }

  function draw(focus) {
    context.clearRect(0, 0, 600, 360);
    outline(cell, "#24344a", "#85aabc");
    outline(nucleus, "#2c3d65", "#a5a9d6", [5, 6]);
    dots(others, otherColor, 3.5, 0.8 - focus * 0.49);
    dots(target, targetColor, 3.5 + focus * 1.9, 0.82 + focus * 0.18);
    context.globalAlpha = 1;
  }

  let frame = null;
  let observer;

  function finish() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    draw(1);
    demo.removeAttribute("data-pending");
    replay.removeAttribute("aria-disabled");
  }

  function animate() {
    if (motion.matches || frame !== null) return;
    observer?.disconnect();
    demo.setAttribute("data-pending", "");
    replay.setAttribute("aria-disabled", "true");
    const start = performance.now();
    function advance(now) {
      const elapsed = now - start;
      if (elapsed >= 1750) {
        finish();
        return;
      }
      draw(Math.max(0, Math.min(1, (elapsed - 460) / 860)));
      frame = requestAnimationFrame(advance);
    }
    frame = requestAnimationFrame(advance);
  }

  canvas.closest(".classification-cell").hidden = false;
  replay.hidden = motion.matches;
  replay.addEventListener("click", animate);
  motion.addEventListener("change", () => {
    replay.hidden = motion.matches;
    if (motion.matches) {
      observer?.disconnect();
      finish();
    }
  });

  if (!motion.matches && "IntersectionObserver" in window) {
    draw(0);
    demo.setAttribute("data-pending", "");
    observer = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting)) animate();
    }, { threshold: 0.4 });
    observer.observe(canvas);
  } else {
    finish();
  }
})();
