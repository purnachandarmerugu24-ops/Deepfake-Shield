document.addEventListener('mousemove', (e) => {
  const orbs = document.querySelectorAll('.hero-orbs .orb');
  orbs.forEach((o, i) => {
    const dx = (e.clientX / window.innerWidth - 0.5) * (40 + i * 20);
    const dy = (e.clientY / window.innerHeight - 0.5) * (40 + i * 20);
    o.style.transform = `translate(${dx}px, ${dy}px)`;
  });
});
