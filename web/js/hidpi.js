// Responsive Retina / HiDPI canvas scaling helper preserving actual CSS layout size

export function setupHiDPI(canvas) {
  const rect = canvas.getBoundingClientRect();
  let lw = Math.round(rect.width);
  let lh = Math.round(rect.height);

  // Fallback if measured while briefly hidden
  if (lw <= 0) lw = Number(canvas.getAttribute('width')) || 520;
  if (lh <= 0) lh = Number(canvas.getAttribute('height')) || (canvas.classList.contains('sq-canvas') ? lw : 230);

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const targetW = Math.max(1, Math.round(lw * dpr));
  const targetH = Math.max(1, Math.round(lh * dpr));

  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: lw, h: lh };
}
