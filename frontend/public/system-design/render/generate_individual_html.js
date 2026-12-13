const fs = require('fs');
const path = require('path');

const SYSTEM_DESIGN_DIR = path.resolve(__dirname, '..');
const INTERACTIVE_DIR = path.join(SYSTEM_DESIGN_DIR, 'interactive');

const DIAGRAMS = [
  {
    id: 'flowchart',
    title: 'Diagram 1: End-to-End Workflow Flowchart',
    desc: 'End-to-end model development lifecycle covering dataset ingestion, validation checks, patient-aware leakage avoidance, image standardization, EfficientNet-B3 + CBAM training, early stopping, and held-out test evaluation.',
    mmdFile: 'flowchart.mmd',
    pngFile: '../flowchart.png',
    htmlFile: 'flowchart.html'
  },
  {
    id: 'logical-diagram',
    title: 'Diagram 2: Logical Architecture & Modular Decomposition',
    desc: 'Separation of system responsibilities across Dataset Management, Image Preprocessing, EfficientNet-B3 + CBAM Backbone, Training & Optimization, Evaluation & Explainability, and Persistent Artifacts.',
    mmdFile: 'logical-diagram.mmd',
    pngFile: '../logical-diagram.png',
    htmlFile: 'logical-diagram.html'
  },
  {
    id: 'behavioural-diagram',
    title: 'Diagram 3: Behavioural Sequence & Exception Handling',
    desc: 'Inference interaction flow between researcher, proposed interface, input validator, preprocessor, EfficientNet-B3 + CBAM model, formatter, and Grad-CAM explainer, with explicit exception branches.',
    mmdFile: 'behavioural-diagram.mmd',
    pngFile: '../behavioural-diagram.png',
    htmlFile: 'behavioural-diagram.html'
  },
  {
    id: 'er-diagram',
    title: 'Diagram 4: Entity-Relationship (ER) Experiment Tracking Model',
    desc: 'Proposed relational schema for tracking datasets, image slices, experiment runs, trained model checkpoints, evaluation metrics, and inference predictions with strict cardinality.',
    mmdFile: 'er-diagram.mmd',
    pngFile: '../er-diagram.png',
    htmlFile: 'er-diagram.html'
  },
  {
    id: 'data-flow-diagram',
    title: 'Diagram 5: Level-1 Data Flow Diagram (DFD)',
    desc: 'Formal Level-1 DFD mapping data transfers across External Entities (E1, E2), Numbered Processes (P1 to P6), and Data Stores (D1 to D4), separating offline training from online inference.',
    mmdFile: 'data-flow-diagram.mmd',
    pngFile: '../data-flow-diagram.png',
    htmlFile: 'data-flow-diagram.html'
  }
];

function generateHtml(diag) {
  const mmdSource = fs.readFileSync(path.join(SYSTEM_DESIGN_DIR, diag.mmdFile), 'utf8');

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>${diag.title} — TBI-6000 Hemorrhage Detection</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
      background: #0F172A;
      color: #F8FAFC;
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    header {
      background: #1E293B;
      border-bottom: 1px solid #475569;
      padding: 14px 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-shrink: 0;
    }
    .back-btn {
      color: #38BDF8;
      text-decoration: none;
      font-size: 13px;
      font-weight: 500;
      display: flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      border-radius: 6px;
      background: rgba(56, 189, 248, 0.1);
      border: 1px solid rgba(56, 189, 248, 0.2);
      transition: background 0.15s;
    }
    .back-btn:hover { background: rgba(56, 189, 248, 0.2); }
    .viewport {
      flex: 1;
      background: #E2E8F0;
      position: relative;
      overflow: hidden;
      cursor: grab;
      user-select: none;
    }
    .viewport.grabbing { cursor: grabbing; }
    #diagram-stage {
      position: absolute;
      top: 0;
      left: 0;
      transform-origin: 0 0;
      background: #FFFFFF;
      padding: 36px;
      border-radius: 8px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.12);
      display: inline-block;
    }
    .toolbar {
      position: absolute;
      bottom: 24px;
      left: 24px;
      background: rgba(15, 23, 42, 0.9);
      backdrop-filter: blur(8px);
      border: 1px solid #475569;
      border-radius: 8px;
      padding: 6px;
      display: flex;
      gap: 4px;
      z-index: 100;
    }
    .tool-btn {
      background: transparent;
      border: none;
      color: #F8FAFC;
      padding: 8px 12px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      display: flex;
      align-items: center;
      gap: 6px;
      transition: background 0.15s;
    }
    .tool-btn:hover { background: rgba(255, 255, 255, 0.1); color: #38BDF8; }
    .divider { width: 1px; background: #475569; margin: 4px 2px; }
    .zoom-text {
      color: #38BDF8;
      font-family: 'JetBrains Mono', monospace;
      font-size: 12px;
      padding: 8px 4px;
      min-width: 48px;
      text-align: center;
    }
    .desc-bar {
      background: #1E293B;
      border-top: 1px solid #334155;
      padding: 10px 24px;
      font-size: 12px;
      color: #94A3B8;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-shrink: 0;
    }
  </style>
</head>
<body>
  <header>
    <div>
      <h1 style="font-size: 15px; font-weight: 600;">${diag.title}</h1>
      <p style="font-size: 12px; color: #94A3B8;">TBI-6000 | EfficientNet-B3 + CBAM | Academic Prototype</p>
    </div>
    <div style="display: flex; gap: 10px; align-items: center;">
      <a href="${diag.pngFile}" target="_blank" class="back-btn" style="color: #4ADE80; background: rgba(74, 222, 128, 0.1); border-color: rgba(74, 222, 128, 0.2);">📥 PNG Export</a>
      <a href="index.html" class="back-btn">← Back to Master Dashboard</a>
    </div>
  </header>

  <div class="viewport" id="viewport">
    <div id="diagram-stage">
      <div id="render-target"></div>
    </div>

    <div class="toolbar">
      <button class="tool-btn" id="btn-zoom-in">🔍 +</button>
      <span class="zoom-text" id="zoom-text">100%</span>
      <button class="tool-btn" id="btn-zoom-out">🔍 −</button>
      <div class="divider"></div>
      <button class="tool-btn" id="btn-reset">↺ 100%</button>
      <button class="tool-btn" id="btn-fit">⛶ Fit Screen</button>
      <div class="divider"></div>
      <button class="tool-btn" id="btn-svg">Download SVG</button>
      <button class="tool-btn" id="btn-fullscreen">Fullscreen</button>
    </div>
  </div>

  <div class="desc-bar">
    <div>${diag.desc}</div>
    <div style="color: #FBBF24; font-size: 11px;">⚠️ Academic decision-support prototype</div>
  </div>

  <script>
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'loose',
      fontFamily: 'Inter, system-ui, sans-serif',
      theme: 'base',
      themeVariables: {
        fontFamily: 'Inter, system-ui, sans-serif',
        primaryColor: '#DCEBFA',
        primaryTextColor: '#0F172A',
        primaryBorderColor: '#2563A6',
        lineColor: '#334155',
        secondaryColor: '#DFF3E2',
        tertiaryColor: '#F8FAFC'
      }
    });

    const mmd = ${JSON.stringify(mmdSource)};
    let scale = 1.0;
    let panX = 40;
    let panY = 40;
    let isDragging = false;
    let startX = 0, startY = 0;

    const viewport = document.getElementById('viewport');
    const stage = document.getElementById('diagram-stage');
    const renderTarget = document.getElementById('render-target');
    const zoomText = document.getElementById('zoom-text');

    function updateTransform() {
      stage.style.transform = \`translate(\${panX}px, \${panY}px) scale(\${scale})\`;
      zoomText.textContent = \`\${Math.round(scale * 100)}%\`;
    }

    function fitToScreen() {
      const svg = renderTarget.querySelector('svg');
      if (!svg) return;
      const vpW = viewport.clientWidth - 80;
      const vpH = viewport.clientHeight - 80;
      const svgRect = svg.getBoundingClientRect();
      const rawW = svg.viewBox ? svg.viewBox.baseVal.width : svgRect.width;
      const rawH = svg.viewBox ? svg.viewBox.baseVal.height : svgRect.height;
      scale = Math.min(vpW / rawW, vpH / rawH, 1.2);
      scale = Math.max(scale, 0.2);
      panX = Math.max(20, (viewport.clientWidth - (rawW * scale)) / 2);
      panY = Math.max(20, (viewport.clientHeight - (rawH * scale)) / 2);
      updateTransform();
    }

    mermaid.render('svg-diag', mmd).then(res => {
      renderTarget.innerHTML = res.svg;
      requestAnimationFrame(fitToScreen);
    }).catch(err => {
      renderTarget.innerHTML = \`<div style="color:red">\${err.message}</div>\`;
    });

    viewport.addEventListener('mousedown', (e) => {
      if (e.target.closest('.toolbar')) return;
      isDragging = true;
      startX = e.clientX - panX;
      startY = e.clientY - panY;
      viewport.classList.add('grabbing');
    });

    window.addEventListener('mousemove', (e) => {
      if (!isDragging) return;
      panX = e.clientX - startX;
      panY = e.clientY - startY;
      updateTransform();
    });

    window.addEventListener('mouseup', () => {
      isDragging = false;
      viewport.classList.remove('grabbing');
    });

    viewport.addEventListener('wheel', (e) => {
      e.preventDefault();
      const zoomFactor = e.deltaY < 0 ? 1.15 : 0.87;
      const newScale = Math.min(Math.max(scale * zoomFactor, 0.15), 4.0);
      const rect = viewport.getBoundingClientRect();
      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;
      panX = mouseX - (mouseX - panX) * (newScale / scale);
      panY = mouseY - (mouseY - panY) * (newScale / scale);
      scale = newScale;
      updateTransform();
    }, { passive: false });

    document.getElementById('btn-zoom-in').addEventListener('click', () => { scale = Math.min(scale * 1.25, 4.0); updateTransform(); });
    document.getElementById('btn-zoom-out').addEventListener('click', () => { scale = Math.max(scale * 0.8, 0.15); updateTransform(); });
    document.getElementById('btn-reset').addEventListener('click', () => { scale = 1.0; panX = 40; panY = 40; updateTransform(); });
    document.getElementById('btn-fit').addEventListener('click', fitToScreen);
    document.getElementById('btn-fullscreen').addEventListener('click', () => {
      if (!document.fullscreenElement) viewport.requestFullscreen().catch(() => {});
      else document.exitFullscreen().catch(() => {});
    });
    document.getElementById('btn-svg').addEventListener('click', () => {
      const svg = renderTarget.querySelector('svg');
      if (!svg) return;
      const blob = new Blob([svg.outerHTML], { type: 'image/svg+xml;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = '${diag.id}.svg';
      a.click();
      URL.revokeObjectURL(url);
    });
  </script>
</body>
</html>`;
}

DIAGRAMS.forEach(diag => {
  const htmlContent = generateHtml(diag);
  const outPath = path.join(INTERACTIVE_DIR, diag.htmlFile);
  fs.writeFileSync(outPath, htmlContent, 'utf8');
  console.log('Generated individual page:', outPath);
});
console.log('All individual HTML files generated successfully!');
