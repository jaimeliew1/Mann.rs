import init, { WasmBox } from './pkg/mannrs_wasm.js';

let initialized = false;
let cachedBox = null;
let cachedKey = null;

async function ensureInit() {
  if (!initialized) {
    await init();
    initialized = true;
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    await ensureInit();

    if (msg.type === 'run') {
      const { mode, config, ae, seed, buildKey, pointsFlat, image } = msg;
      let reused = false;

      if (!cachedBox || cachedKey !== buildKey) {
        if (cachedBox) {
          cachedBox.free();
          cachedBox = null;
        }
        self.postMessage({ type: 'status', text: mode === 'unconstrained' ? 'Building spectral stencil…' : 'Building stencil & solving Cholesky…' });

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

      self.postMessage({ type: 'status', text: 'Generating turbulence realization…' });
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

      self.postMessage(payload, [
        u.buffer, v.buffer, w.buffer,
        spectra.k.buffer, spectra.uu.buffer, spectra.vv.buffer, spectra.ww.buffer, spectra.uw.buffer,
        spectra.theoryK.buffer, spectra.theoryUu.buffer, spectra.theoryVv.buffer, spectra.theoryWw.buffer, spectra.theoryUw.buffer,
      ]);
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
