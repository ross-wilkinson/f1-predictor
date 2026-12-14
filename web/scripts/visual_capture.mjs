import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');
const OUT_SUBDIR = process.env.VISUAL_OUT_DIR || 'latest';
const OUT_DIR = path.join(ROOT, '.visual_checks', OUT_SUBDIR);

const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const BROWSER_PATH = fs.existsSync(CHROME_PATH) ? CHROME_PATH : EDGE_PATH;

const DPR = Number(process.env.VISUAL_DPR || 1);
const PORT = Number(process.env.VISUAL_PORT || 4179);
const BASE_URL = `http://127.0.0.1:${PORT}/`;
const THEME_STORAGE_KEY = 'f1-predictor:theme';

const ROUTES = [
  { name: 'predictor', hash: '#/', captureFold: true },
  { name: 'circuits', hash: '#/circuits', captureFold: true },
  { name: 'backtest', hash: '#/backtest', captureFold: false },
  { name: 'methodology', hash: '#/methodology', captureFold: false },
];

const VIEWPORTS = [
  { name: '1440', width: 1440, height: 900 },
  { name: '390', width: 390, height: 844 },
];

const EXPECTED_BG = {
  light: 'rgb(255, 255, 255)',
  dark: 'rgb(0, 0, 0)',
};

async function waitForServer(url, timeoutMs = 15000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error(`Preview server did not respond within ${timeoutMs}ms at ${url}`);
}

async function checkPageHealth(page, label) {
  const metrics = await page.evaluate(() => {
    const imgs = Array.from(document.querySelectorAll('img'));
    const broken = imgs
      .filter((img) => !img.complete || img.naturalWidth === 0)
      .map((img) => img.getAttribute('src') || img.alt || 'img');
    const svgs = Array.from(document.querySelectorAll('svg'));
    const emptySvgs = svgs.filter((s) => {
      const r = s.getBoundingClientRect();
      return r.width === 0 || r.height === 0;
    }).length;
    return {
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
      overflow: document.documentElement.scrollWidth > window.innerWidth,
      imageCount: imgs.length,
      brokenImages: broken.length,
      brokenSrcs: broken,
      svgCount: svgs.length,
      emptySvgs,
    };
  });

  const issues = [];
  if (metrics.overflow) {
    issues.push(`[${label}] Horizontal overflow detected: ${metrics.scrollWidth} > ${metrics.innerWidth}`);
  }
  if (metrics.brokenImages > 0) {
    issues.push(`[${label}] Broken images (${metrics.brokenImages}): ${metrics.brokenSrcs.join(', ')}`);
  }
  return { ...metrics, issues };
}

async function applyStoredTheme(page, theme) {
  await page.evaluate(
    (key, value) => {
      localStorage.setItem(key, value);
    },
    THEME_STORAGE_KEY,
    theme,
  );
  await page.reload({ waitUntil: 'networkidle0' });
  const state = await page.evaluate(() => ({
    dataTheme: document.documentElement.getAttribute('data-theme'),
    bg: getComputedStyle(document.documentElement).backgroundColor,
  }));
  if (state.dataTheme !== theme) {
    throw new Error(`Expected data-theme="${theme}", got "${state.dataTheme}"`);
  }
  if (state.bg !== EXPECTED_BG[theme]) {
    throw new Error(`Expected ${theme} background ${EXPECTED_BG[theme]}, got ${state.bg}`);
  }
}

async function run() {
  if (!fs.existsSync(BROWSER_PATH)) {
    throw new Error(`No supported browser found at ${CHROME_PATH} or ${EDGE_PATH}`);
  }
  fs.mkdirSync(OUT_DIR, { recursive: true });

  const viteBin = path.join(ROOT, 'node_modules', 'vite', 'bin', 'vite.js');
  const server = spawn(
    process.execPath,
    [viteBin, 'preview', '--host', '127.0.0.1', '--port', String(PORT), '--strictPort'],
    { cwd: ROOT, stdio: 'pipe' },
  );

  const consoleErrors = [];
  const pageErrors = [];
  const assertionFailures = [];
  const captured = [];
  let browser;

  try {
    await waitForServer(BASE_URL);
    console.log(`Preview ready at ${BASE_URL}`);
    console.log(`Using browser: ${BROWSER_PATH}`);
    console.log(`Output directory: ${OUT_DIR}`);

    browser = await puppeteer.launch({
      executablePath: BROWSER_PATH,
      headless: true,
      args: ['--no-sandbox', '--disable-setuid-sandbox'],
    });

    const page = await browser.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(String(err)));

    // 1. Verify default "system" theme follows OS preference when no choice is stored.
    await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: DPR });
    await page.goto(BASE_URL, { waitUntil: 'networkidle0' });
    await page.evaluate((key) => localStorage.removeItem(key), THEME_STORAGE_KEY);

    await page.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: 'dark' }]);
    await page.reload({ waitUntil: 'networkidle0' });
    const systemDarkBg = await page.evaluate(() => ({
      dataTheme: document.documentElement.getAttribute('data-theme'),
      bg: getComputedStyle(document.documentElement).backgroundColor,
    }));
    if (systemDarkBg.dataTheme !== null || systemDarkBg.bg !== EXPECTED_BG.dark) {
      throw new Error(
        `System-default theme did not follow dark OS (data-theme=${systemDarkBg.dataTheme}, bg=${systemDarkBg.bg})`,
      );
    }

    await page.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: 'light' }]);
    await page.reload({ waitUntil: 'networkidle0' });
    console.log('Verified: system-default theme follows OS preference');

    // 2. Capture all 4 routes across desktop (1440) and mobile (390) in light & dark themes.
    for (const theme of ['light', 'dark']) {
      await applyStoredTheme(page, theme);
      const suffix = theme === 'dark' ? '_dark' : '';

      for (const route of ROUTES) {
        for (const vp of VIEWPORTS) {
          const label = `${route.name}_${vp.name}_${theme}`;
          await page.setViewport({ width: vp.width, height: vp.height, deviceScaleFactor: DPR });
          await page.goto(`${BASE_URL}${route.hash}`, { waitUntil: 'networkidle0' });
          await page.evaluate(() => window.scrollTo(0, 0));
          await new Promise((r) => setTimeout(r, 350));

          if (route.captureFold) {
            const foldFile = `${route.name}_${vp.name}_fold${suffix}.png`;
            await page.screenshot({ path: path.join(OUT_DIR, foldFile), fullPage: false });
            captured.push(foldFile);
          }

          const health = await checkPageHealth(page, label);
          assertionFailures.push(...health.issues);

          const fullFile = `${route.name}_${vp.name}_full${suffix}.png`;
          await page.screenshot({ path: path.join(OUT_DIR, fullFile), fullPage: true });
          captured.push(fullFile);
          console.log(
            `Captured ${fullFile} (${health.svgCount} svgs, ${health.scrollWidth}/${health.innerWidth}px)`,
          );
        }
      }
    }

    // 3. Interactive verification: Post-Quali mode + ThemeToggle
    await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: DPR });
    await applyStoredTheme(page, 'light');
    await page.goto(`${BASE_URL}#/`, { waitUntil: 'networkidle0' });
    await page.evaluate(() => {
      const btn = document.querySelector('button[aria-label="Race (Post-Quali)"]');
      if (!btn) throw new Error('Race (Post-Quali) button not found');
      btn.click();
    });
    await new Promise((r) => setTimeout(r, 300));
    const hasGridHeader = await page.evaluate(() =>
      Array.from(document.querySelectorAll('th')).some((th) => th.textContent?.trim() === 'Grid'),
    );
    if (!hasGridHeader) {
      throw new Error('Post-Quali mode did not render Starting Grid column');
    }
    const postQualiFile = 'predictor_1440_post_quali.png';
    await page.screenshot({ path: path.join(OUT_DIR, postQualiFile), fullPage: false });
    captured.push(postQualiFile);

    await page.click('button[aria-label="Dark theme"]');
    const toggled = await page.evaluate(
      (key) => ({
        stored: localStorage.getItem(key),
        dataTheme: document.documentElement.getAttribute('data-theme'),
      }),
      THEME_STORAGE_KEY,
    );
    if (toggled.stored !== 'dark' || toggled.dataTheme !== 'dark') {
      throw new Error(`ThemeToggle dark click failed: ${JSON.stringify(toggled)}`);
    }
    console.log('Verified: Race (Post-Quali) mode + ThemeToggle interactive checks passed');

    if (assertionFailures.length > 0) {
      throw new Error(`Layout/image assertions failed:\n${assertionFailures.join('\n')}`);
    }
    if (consoleErrors.length > 0) {
      throw new Error(`Console errors detected:\n${consoleErrors.join('\n')}`);
    }
    if (pageErrors.length > 0) {
      throw new Error(`Page errors detected:\n${pageErrors.join('\n')}`);
    }

    console.log(
      `Visual capture summary: ${captured.length} screenshots saved to ${OUT_DIR}; 0 console errors, 0 page errors, 0 broken images, 0 horizontal overflow.`,
    );
  } finally {
    if (browser) await browser.close();
    server.kill();
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
