#!/usr/bin/env python3
"""Bundle Mann.rs WASM + web UI into a single double-clickable HTML file."""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
OUT_DIR = ROOT / "target" / "wasm-standalone"
WASM_RELEASE = ROOT / "target" / "wasm32-unknown-unknown" / "release" / "mannrs_wasm.wasm"
OUT_HTML = WEB_DIR / "mannrs-standalone.html"

WORKER_BODY = r"""
async function decodeGzipBase64ToBytes(b64) {
  const bin = atob(b64);
  const compressed = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    compressed[i] = bin.charCodeAt(i);
  }
  const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'));
  const buf = await new Response(stream).arrayBuffer();
  return new Uint8Array(buf);
}

let initialized = false;
let cachedBox = null;
let cachedKey = null;

async function ensureInit() {
  if (!initialized) {
    const bytes = await decodeGzipBase64ToBytes(WASM_BASE64);
    await wasm_bindgen({ module_or_path: bytes });
    initialized = true;
  }
}

async function handleRunMessage(msg, post) {
  try {
    await ensureInit();
    if (msg.type === 'run') {
      const { mode, config, ae, seed, buildKey, pointsFlat, image } = msg;
      const { WasmBox } = wasm_bindgen;
      let reused = false;

      if (!cachedBox || cachedKey !== buildKey) {
        if (cachedBox) {
          cachedBox.free();
          cachedBox = null;
        }
        post({
          type: 'status',
          text:
            mode === 'unconstrained'
              ? 'Building spectral stencil…'
              : 'Building stencil & solving Cholesky…',
        });

        if (mode === 'unconstrained') {
          cachedBox = WasmBox.new_unconstrained(
            config.L, config.gamma,
            config.Lx, config.Ly, config.Lz,
            config.Nx, config.Ny, config.Nz,
            config.apX, config.apY, config.apZ,
            config.sincThreshold
          );
        } else if (mode === 'points') {
          cachedBox = WasmBox.new_constrained_points(
            config.L, config.gamma,
            config.Lx, config.Ly, config.Lz,
            config.Nx, config.Ny, config.Nz,
            config.apX, config.apY, config.apZ,
            config.sincThreshold,
            new Float32Array(pointsFlat),
            config.compressionTarget,
            config.refinementIterations
          );
        } else if (mode === 'image') {
          cachedBox = WasmBox.new_constrained_image(
            config.L, config.gamma,
            config.Lx, config.Ly, config.Lz,
            config.Nx, config.Ny, config.Nz,
            config.apX, config.apY, config.apZ,
            config.sincThreshold,
            image.planeX,
            new Float32Array(image.greyValues),
            image.intensity,
            image.component,
            config.compressionTarget
          );
        } else {
          throw new Error(`Unknown mode: ${mode}`);
        }
        cachedKey = buildKey;
      } else {
        reused = true;
      }

      post({ type: 'status', text: 'Generating turbulence realization…' });
      const field = cachedBox.generate(ae, seed >>> 0);

      const u = field.u();
      const v = field.v();
      const w = field.w();
      const spectra = {
        k: field.spec_k(),
        uu: field.spec_uu(),
        vv: field.spec_vv(),
        ww: field.spec_ww(),
        uw: field.spec_uw(),
        theoryK: field.theory_k(),
        theoryUu: field.theory_uu(),
        theoryVv: field.theory_vv(),
        theoryWw: field.theory_ww(),
        theoryUw: field.theory_uw(),
      };

      const payload = {
        type: 'result',
        reused,
        nx: field.nx,
        ny: field.ny,
        nz: field.nz,
        lx: field.lx,
        ly: field.ly,
        lz: field.lz,
        buildMs: field.build_ms,
        factorizationMs: field.factorization_ms,
        generateMs: field.generate_ms,
        constraintCount: field.constraint_count,
        maxConstraintError: field.max_constraint_error,
        u,
        v,
        w,
        spectra,
      };
      field.free();

      post(payload, [
        u.buffer, v.buffer, w.buffer,
        spectra.k.buffer, spectra.uu.buffer, spectra.vv.buffer, spectra.ww.buffer, spectra.uw.buffer,
        spectra.theoryK.buffer, spectra.theoryUu.buffer, spectra.theoryVv.buffer, spectra.theoryWw.buffer, spectra.theoryUw.buffer,
      ]);
    }
  } catch (err) {
    post({
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
}

self.onmessage = (event) => {
  handleRunMessage(event.data, (payload, transfer) => {
    if (transfer) {
      self.postMessage(payload, transfer);
    } else {
      self.postMessage(payload);
    }
  });
};
""".strip()

WORKER_BOOTSTRAP = r"""
function createMannrsWorker() {
  const glue = document.getElementById('mannrs-wasm-glue').textContent;
  const wasmB64 = document.getElementById('mannrs-wasm-b64').textContent.trim();
  const body = document.getElementById('mannrs-worker-body').textContent;
  const workerSrc = `${glue}\nconst WASM_BASE64 = ${JSON.stringify(wasmB64)};\n${body}`;

  try {
    const blob = new Blob([workerSrc], { type: 'application/javascript' });
    const url = URL.createObjectURL(blob);
    const w = new Worker(url);
    return w;
  } catch (_err) {
    // Fallback to main thread if the browser blocks Blob Workers on file://
    const shim = {
      onmessage: null,
      postMessage(msg) {
        setTimeout(() => {
          runner(msg, (payload) => {
            if (shim.onmessage) shim.onmessage({ data: payload });
          });
        }, 0);
      },
    };
    const runner = new Function(
      'WASM_BASE64',
      `${glue}\n${body.replace(/self\.onmessage\s*=[\s\S]*$/, '')}\nreturn handleRunMessage;`
    )(wasmB64);
    return shim;
  }
}

const worker = createMannrsWorker();
""".strip()


def escape_script_tag(text: str) -> str:
    return text.replace("</script", "<\\/script")


def build_wasm() -> None:
    env = os.environ.copy()
    env["RUSTFLAGS"] = "-C target-feature=+simd128"
    subprocess.run(
        [
            "cargo",
            "build",
            "-p",
            "mannrs-wasm",
            "--target",
            "wasm32-unknown-unknown",
            "--release",
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "wasm-bindgen",
            "--target",
            "no-modules",
            "--no-typescript",
            "--out-dir",
            str(OUT_DIR),
            str(WASM_RELEASE),
        ],
        cwd=ROOT,
        check=True,
    )


def load_sample_image_bytes(path: Path) -> bytes:
    """Downscale the bundled sample image to 128x128 WebP when Pillow is available."""
    try:
        from PIL import Image

        with Image.open(path) as img:
            small = img.convert("L").resize((128, 128), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            small.save(buf, format="WEBP", quality=82)
            return buf.getvalue()
    except Exception:
        return path.read_bytes()


def main() -> None:
    build_wasm()

    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    css = (WEB_DIR / "style.css").read_text(encoding="utf-8")
    app_js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    wasm_glue = (OUT_DIR / "mannrs_wasm.js").read_text(encoding="utf-8")
    wasm_gz = gzip.compress((OUT_DIR / "mannrs_wasm_bg.wasm").read_bytes(), compresslevel=9)
    wasm_b64 = base64.b64encode(wasm_gz).decode("ascii")
    mona_b64 = base64.b64encode(load_sample_image_bytes(WEB_DIR / "mona_lisa.webp")).decode("ascii")
    mona_data_uri = f"data:image/webp;base64,{mona_b64}"

    # Replace worker creation and sample image path in app.js
    worker_line = "const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });"
    if worker_line not in app_js:
        raise RuntimeError("Could not locate worker initialization line in web/app.js")
    standalone_app_js = app_js.replace(
        worker_line,
        f"const MONA_LISA_URI = {json.dumps(mona_data_uri)};\n{WORKER_BOOTSTRAP}",
        1,
    )
    standalone_app_js = standalone_app_js.replace("'./mona_lisa.webp'", "MONA_LISA_URI")

    # Inline stylesheet
    css_link = '<link rel="stylesheet" href="./style.css" />'
    if css_link not in html:
        raise RuntimeError("Could not locate stylesheet link in web/index.html")
    html = html.replace(css_link, f"<style>\n{css}\n    </style>", 1)

    # Inline assets + non-module script (works on file://)
    script_tag = '<script type="module" src="./app.js"></script>'
    if script_tag not in html:
        raise RuntimeError("Could not locate app.js script tag in web/index.html")

    inlined_scripts = (
        f'<script id="mannrs-wasm-glue" type="text/plain">\n{escape_script_tag(wasm_glue)}\n</script>\n'
        f'<script id="mannrs-wasm-b64" type="text/plain">{wasm_b64}</script>\n'
        f'<script id="mannrs-worker-body" type="text/plain">\n{escape_script_tag(WORKER_BODY)}\n</script>\n'
        f'<script>\n(function () {{\n{escape_script_tag(standalone_app_js)}\n}})();\n</script>'
    )
    html = html.replace(script_tag, inlined_scripts, 1)

    OUT_HTML.write_text(html, encoding="utf-8")
    size_mb = OUT_HTML.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT_HTML} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
