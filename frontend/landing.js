/**
 * landing.js — Vanta NET hero background + scroll reveal.
 *
 * The hero background is vanta.js "net" (three.js based): drifting vertices
 * joined by proximity edges. Needs the two CDN scripts loaded in index.html;
 * if they fail (offline), the hero just keeps its CSS gradient.
 * Sections with .reveal fade/slide in when scrolled into view.
 */
(() => {
  if (window.VANTA && VANTA.NET) {
    VANTA.NET({
      el: "#vanta-bg",
      mouseControls: true,
      touchControls: true,
      gyroControls: false,
      minHeight: 200.0,
      minWidth: 200.0,
      scale: 1.0,
      scaleMobile: 1.0,
      color: 0x2dd4a8,          // vertices & edges (muted emerald)
      backgroundColor: 0x0b1220, // matches the hero gradient base
      points: 14.0,
      maxDistance: 23.0,
      spacing: 17.0,
      showDots: true,
    });
  }

  /* ---------------- scroll reveal ---------------- */
  const io = new IntersectionObserver(
    (entries) => entries.forEach((e) => e.isIntersecting && e.target.classList.add("in")),
    { threshold: 0.12 }
  );
  document.querySelectorAll(".reveal").forEach((el) => io.observe(el));
})();
