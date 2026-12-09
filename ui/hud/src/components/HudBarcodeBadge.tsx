import { memo, useMemo } from "react";
import { ThemeMode } from "../types/events";

const REPO_URL = "https://github.com/suryavellingiri18-tech/VICTOR";

// ISO/IEC 18004 QR Version 4-L (33x33 modules, 100 codewords: 80 data + 20 EC)
const QR_SIZE = 33;
const DATA_CODEWORDS = 80;
const EC_CODEWORDS = 20;

// Precomputed GF(256) with primitive polynomial 0x11D
const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
(() => {
  let x = 1;
  for (let i = 0; i < 255; i += 1) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) {
      x ^= 0x11d;
    }
  }
  for (let i = 255; i < 512; i += 1) {
    GF_EXP[i] = GF_EXP[i - 255];
  }
})();

function gfMul(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function buildRsGenerator(degree: number): number[] {
  let poly = [1];
  for (let i = 0; i < degree; i += 1) {
    const next = new Array<number>(poly.length + 1).fill(0);
    const root = GF_EXP[i];
    for (let j = 0; j < poly.length; j += 1) {
      next[j] ^= poly[j];
      next[j + 1] ^= gfMul(poly[j], root);
    }
    poly = next;
  }
  return poly;
}

function computeRsEcc(data: Uint8Array, ecCount: number): Uint8Array {
  const gen = buildRsGenerator(ecCount);
  const res = new Uint8Array(ecCount);
  for (let i = 0; i < data.length; i += 1) {
    const factor = data[i] ^ res[0];
    res.copyWithin(0, 1);
    res[ecCount - 1] = 0;
    if (factor !== 0) {
      for (let j = 0; j < ecCount; j += 1) {
        res[j] ^= gfMul(gen[j + 1], factor);
      }
    }
  }
  return res;
}

function encodeFormatInfoBits(maskId: number): number {
  // ECC Level L = 0b01; 5-bit format data = (0b01 << 3) | maskId
  const data = (0b01 << 3) | (maskId & 0x7);
  let rem = data << 10;
  for (let bit = 14; bit >= 10; bit -= 1) {
    if (rem & (1 << bit)) {
      rem ^= 0x537 << (bit - 10);
    }
  }
  const combined = ((data << 10) | rem) ^ 0x5412;
  return combined;
}

function buildQrMatrix(text: string): boolean[][] {
  const bytes = new TextEncoder().encode(text);
  const dataCw = new Uint8Array(DATA_CODEWORDS);
  const bitBuf: number[] = [];
  const pushBits = (val: number, count: number) => {
    for (let b = count - 1; b >= 0; b -= 1) {
      bitBuf.push((val >> b) & 1);
    }
  };

  // Mode: Byte (0100), Length (8 bits for V4)
  pushBits(0b0100, 4);
  pushBits(Math.min(bytes.length, DATA_CODEWORDS - 3), 8);
  for (let i = 0; i < Math.min(bytes.length, DATA_CODEWORDS - 3); i += 1) {
    pushBits(bytes[i], 8);
  }
  const maxBits = DATA_CODEWORDS * 8;
  pushBits(0, Math.min(4, maxBits - bitBuf.length));
  while (bitBuf.length % 8 !== 0) {
    bitBuf.push(0);
  }
  for (let i = 0; i < bitBuf.length; i += 8) {
    let b = 0;
    for (let k = 0; k < 8; k += 1) {
      b = (b << 1) | bitBuf[i + k];
    }
    dataCw[i >> 3] = b;
  }
  let padIdx = bitBuf.length >> 3;
  let toggle = 0;
  while (padIdx < DATA_CODEWORDS) {
    dataCw[padIdx] = toggle % 2 === 0 ? 0xec : 0x11;
    padIdx += 1;
    toggle += 1;
  }

  const eccCw = computeRsEcc(dataCw, EC_CODEWORDS);
  const fullStream = new Uint8Array(DATA_CODEWORDS + EC_CODEWORDS);
  fullStream.set(dataCw, 0);
  fullStream.set(eccCw, DATA_CODEWORDS);

  const modules: boolean[][] = Array.from({ length: QR_SIZE }, () =>
    new Array<boolean>(QR_SIZE).fill(false),
  );
  const reserved: boolean[][] = Array.from({ length: QR_SIZE }, () =>
    new Array<boolean>(QR_SIZE).fill(false),
  );

  const setFixed = (r: number, c: number, val: boolean) => {
    if (r >= 0 && r < QR_SIZE && c >= 0 && c < QR_SIZE) {
      modules[r][c] = val;
      reserved[r][c] = true;
    }
  };

  // Place 7x7 Finder + 1px white separator at 3 corners
  const placeFinder = (topR: number, leftC: number) => {
    for (let dr = -1; dr <= 7; dr += 1) {
      for (let dc = -1; dc <= 7; dc += 1) {
        const r = topR + dr;
        const c = leftC + dc;
        if (r < 0 || r >= QR_SIZE || c < 0 || c >= QR_SIZE) continue;
        const outer = dr === -1 || dr === 7 || dc === -1 || dc === 7;
        const ring = dr === 0 || dr === 6 || dc === 0 || dc === 6;
        const core = dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4;
        setFixed(r, c, !outer && (ring || core));
      }
    }
  };
  placeFinder(0, 0);
  placeFinder(0, QR_SIZE - 7);
  placeFinder(QR_SIZE - 7, 0);

  // Version 4 Alignment pattern centered at (26, 26)
  for (let dr = -2; dr <= 2; dr += 1) {
    for (let dc = -2; dc <= 2; dc += 1) {
      const val = Math.max(Math.abs(dr), Math.abs(dc)) !== 1;
      setFixed(26 + dr, 26 + dc, val);
    }
  }

  // Timing strips
  for (let i = 8; i <= QR_SIZE - 9; i += 1) {
    setFixed(6, i, i % 2 === 0);
    setFixed(i, 6, i % 2 === 0);
  }

  // Dark module + reserve format info strips
  setFixed(QR_SIZE - 8, 8, true);
  for (let i = 0; i <= 8; i += 1) {
    if (i !== 6) {
      reserved[8][i] = true;
      reserved[i][8] = true;
    }
  }
  for (let i = 0; i < 8; i += 1) {
    reserved[8][QR_SIZE - 1 - i] = true;
  }
  for (let i = 0; i < 7; i += 1) {
    reserved[QR_SIZE - 1 - i][8] = true;
  }

  // Mask candidate evaluator (choose lowest penalty among masks 0..7)
  const applyDataAndMask = (maskId: number): boolean[][] => {
    const grid = modules.map((row) => [...row]);
    let bitIdx = 0;
    let upward = true;
    for (let col = QR_SIZE - 1; col > 0; col -= 2) {
      if (col === 6) col -= 1;
      for (let step = 0; step < QR_SIZE; step += 1) {
        const r = upward ? QR_SIZE - 1 - step : step;
        for (let offset = 0; offset < 2; offset += 1) {
          const c = col - offset;
          if (reserved[r][c]) continue;
          let bit = false;
          const cwIdx = bitIdx >> 3;
          if (cwIdx < fullStream.length) {
            bit = Boolean((fullStream[cwIdx] >> (7 - (bitIdx & 7))) & 1);
          }
          bitIdx += 1;

          let invert = false;
          if (maskId === 0) invert = (r + c) % 2 === 0;
          else if (maskId === 1) invert = r % 2 === 0;
          else if (maskId === 2) invert = c % 3 === 0;
          else if (maskId === 3) invert = (r + c) % 3 === 0;
          else if (maskId === 4) invert = ((r >> 1) + Math.floor(c / 3)) % 2 === 0;
          else if (maskId === 5) invert = ((r * c) % 2 + ((r * c) % 3)) === 0;
          else if (maskId === 6) invert = (((r * c) % 2 + ((r * c) % 3)) % 2) === 0;
          else invert = (((r + c) % 2 + ((r * c) % 3)) % 2) === 0;

          grid[r][c] = invert ? !bit : bit;
        }
      }
      upward = !upward;
    }

    // Write 15-bit format strips (MSB first: bit 14 -> bit 0)
    const fmt = encodeFormatInfoBits(maskId);
    const tlCoords: Array<[number, number]> = [
      [8, 0], [8, 1], [8, 2], [8, 3], [8, 4], [8, 5], [8, 7], [8, 8],
      [7, 8], [5, 8], [4, 8], [3, 8], [2, 8], [1, 8], [0, 8],
    ];
    for (let i = 0; i < 15; i += 1) {
      const bit = Boolean((fmt >> (14 - i)) & 1);
      grid[tlCoords[i][0]][tlCoords[i][1]] = bit;
      if (i < 7) {
        grid[QR_SIZE - 1 - i][8] = bit;
      } else {
        grid[8][QR_SIZE - 15 + i] = bit;
      }
    }
    return grid;
  };

  const scoreMask = (grid: boolean[][]): number => {
    let penalty = 0;
    for (let r = 0; r < QR_SIZE; r += 1) {
      let run = 1;
      for (let c = 1; c < QR_SIZE; c += 1) {
        if (grid[r][c] === grid[r][c - 1]) {
          run += 1;
        } else {
          if (run >= 5) penalty += 3 + (run - 5);
          run = 1;
        }
      }
      if (run >= 5) penalty += 3 + (run - 5);
    }
    for (let c = 0; c < QR_SIZE; c += 1) {
      let run = 1;
      for (let r = 1; r < QR_SIZE; r += 1) {
        if (grid[r][c] === grid[r - 1][c]) {
          run += 1;
        } else {
          if (run >= 5) penalty += 3 + (run - 5);
          run = 1;
        }
      }
      if (run >= 5) penalty += 3 + (run - 5);
    }
    return penalty;
  };

  let bestGrid = applyDataAndMask(0);
  let bestScore = scoreMask(bestGrid);
  for (let m = 1; m < 8; m += 1) {
    const cand = applyDataAndMask(m);
    const sc = scoreMask(cand);
    if (sc < bestScore) {
      bestScore = sc;
      bestGrid = cand;
    }
  }
  return bestGrid;
}

interface HudBarcodeBadgeProps {
  theme: ThemeMode;
  isDemoMode: boolean;
  collapsed?: boolean;
}

export const HudBarcodeBadge = memo(function HudBarcodeBadge({
  theme,
  isDemoMode,
  collapsed = false,
}: HudBarcodeBadgeProps) {
  const qrPath = useMemo(() => {
    const matrix = buildQrMatrix(REPO_URL);
    const quiet = 2;
    const cmds: string[] = [];
    for (let r = 0; r < QR_SIZE; r += 1) {
      for (let c = 0; c < QR_SIZE; c += 1) {
        if (matrix[r][c]) {
          cmds.push(`M${c + quiet},${r + quiet}h1v1h-1z`);
        }
      }
    }
    return cmds.join("");
  }, []);

  const caption = isDemoMode ? "VICTOR // EARTH-616" : "FUCK THE SYSTEM";

  return (
    <a
      href={REPO_URL}
      target="_blank"
      rel="noopener noreferrer"
      className="hud-barcode-badge"
      data-theme={theme}
      data-collapsed={collapsed ? "true" : "false"}
      aria-hidden={collapsed || undefined}
      tabIndex={collapsed ? -1 : undefined}
      title="Scan or click to open VICTOR on GitHub"
      aria-label={`GitHub QR badge (${caption})`}
    >
      <span className="hud-barcode-corner tl" aria-hidden="true" />
      <span className="hud-barcode-corner tr" aria-hidden="true" />
      <span className="hud-barcode-corner bl" aria-hidden="true" />
      <span className="hud-barcode-corner br" aria-hidden="true" />

      <div className="hud-barcode-matrix-wrap">
        <svg
          width="74"
          height="74"
          viewBox="0 0 37 37"
          shapeRendering="crispEdges"
          className="hud-barcode-svg"
          aria-hidden="true"
        >
          <rect x="0" y="0" width="37" height="37" fill="#090a0e" rx="1.2" />
          <path d={qrPath} fill="#FF3B47" />
        </svg>
        <div className="hud-barcode-meta">
          <div className="hud-barcode-tag mono">GH // SRC</div>
          <div className="hud-barcode-caption mono">{caption}</div>
          <div className="hud-barcode-sub mono">V4-ECC · GITHUB</div>
        </div>
      </div>
    </a>
  );
});
