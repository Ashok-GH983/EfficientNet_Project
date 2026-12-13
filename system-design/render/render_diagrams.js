const fs = require('fs');
const path = require('path');
const puppeteer = require('puppeteer-core');

const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const SYSTEM_DESIGN_DIR = path.resolve(__dirname, '..');
const RENDER_DIR = __dirname;

const DIAGRAMS = [
  { name: 'flowchart', mmdFile: 'flowchart.mmd', pngFile: 'flowchart.png' },
  { name: 'logical-diagram', mmdFile: 'logical-diagram.mmd', pngFile: 'logical-diagram.png' },
  { name: 'behavioural-diagram', mmdFile: 'behavioural-diagram.mmd', pngFile: 'behavioural-diagram.png' },
  { name: 'er-diagram', mmdFile: 'er-diagram.mmd', pngFile: 'er-diagram.png' },
  { name: 'data-flow-diagram', mmdFile: 'data-flow-diagram.mmd', pngFile: 'data-flow-diagram.png' }
];

async function renderAll() {
  console.log('Launching headless Chrome from:', CHROME_PATH);
  const browser = await puppeteer.launch({
    executablePath: CHROME_PATH,
    headless: 'new',
    args: ['--no-sandbox', '--disable-setuid-sandbox', '--disable-web-security']
  });

  try {
    for (const diagram of DIAGRAMS) {
      console.log(`\n============================================`);
      console.log(`Processing diagram: ${diagram.name}`);
      const mmdPath = path.join(SYSTEM_DESIGN_DIR, diagram.mmdFile);
      const mmdSource = fs.readFileSync(mmdPath, 'utf8');

      const page = await browser.newPage();
      // Start with large initial viewport
      await page.setViewport({ width: 3800, height: 4200, deviceScaleFactor: 2.0 });

      const htmlContent = `
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 40px;
      background: #FFFFFF;
      font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    #render-card {
      background: #FFFFFF;
      display: inline-block;
      padding: 32px;
      border: 1px solid #CBD5E1;
      border-radius: 12px;
      box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
    }
    svg {
      display: block;
      font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
    }
  </style>
</head>
<body>
  <div id="render-card">
    <div id="svg-container"></div>
  </div>
  <script>
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'loose',
      fontFamily: 'Inter, system-ui, -apple-system, sans-serif',
      theme: 'base',
      themeVariables: {
        fontFamily: 'Inter, system-ui, -apple-system, sans-serif',
        primaryColor: '#DCEBFA',
        primaryTextColor: '#0F172A',
        primaryBorderColor: '#2563A6',
        lineColor: '#334155',
        secondaryColor: '#DFF3E2',
        tertiaryColor: '#F8FAFC'
      }
    });

    const mmdCode = ${JSON.stringify(mmdSource)};
    window.renderCompleted = mermaid.render('mermaid-svg-root', mmdCode).then(result => {
      const container = document.getElementById('svg-container');
      container.innerHTML = result.svg;
      const svg = container.querySelector('svg');
      if (svg) {
        // Enforce true unscaled viewBox dimensions
        const viewBox = svg.getAttribute('viewBox');
        if (viewBox) {
          const parts = viewBox.split(/\\s+/).map(Number);
          if (parts.length === 4) {
            const vbW = parts[2];
            const vbH = parts[3];
            svg.style.width = vbW + 'px';
            svg.style.height = vbH + 'px';
            svg.style.maxWidth = 'none';
          }
        }
      }
      return true;
    });
  </script>
</body>
</html>
`;

      await page.setContent(htmlContent, { waitUntil: 'networkidle0' });

      // Wait for rendering
      await page.evaluate(async () => {
        await window.renderCompleted;
      });

      await page.waitForSelector('#svg-container svg', { timeout: 15000 });

      // Save SVG file
      const svgContent = await page.$eval('#svg-container', el => el.innerHTML);
      const svgPath = path.join(RENDER_DIR, `${diagram.name}.svg`);
      fs.writeFileSync(svgPath, svgContent, 'utf8');
      console.log(`[OK] Saved SVG: ${svgPath}`);

      // Measure true bounding box of the card
      const cardElement = await page.$('#render-card');
      const box = await cardElement.boundingBox();

      // Ensure viewport is large enough to contain the element without clipping
      const requiredW = Math.ceil(box.x + box.width + 100);
      const requiredH = Math.ceil(box.y + box.height + 100);
      await page.setViewport({
        width: Math.max(requiredW, 1200),
        height: Math.max(requiredH, 800),
        deviceScaleFactor: 2.0
      });

      // Save high-resolution PNG
      const pngPath = path.join(SYSTEM_DESIGN_DIR, diagram.pngFile);
      await cardElement.screenshot({
        path: pngPath,
        omitBackground: false
      });

      const stats = fs.statSync(pngPath);
      const pxW = Math.round(box.width * 2);
      const pxH = Math.round(box.height * 2);
      console.log(`[OK] Saved PNG: ${pngPath}`);
      console.log(`     Output Resolution: ${pxW} × ${pxH} px (High-DPI 2x) | Size: ${Math.round(stats.size / 1024)} KB`);

      await page.close();
    }
    console.log('\n============================================');
    console.log('All 5 diagrams successfully rendered and exported at high resolution!');
  } finally {
    await browser.close();
  }
}

renderAll().catch(err => {
  console.error('Fatal rendering error:', err);
  process.exit(1);
});
