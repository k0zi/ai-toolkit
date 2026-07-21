import { NextResponse } from 'next/server';
import { exec } from 'child_process';
import { promisify } from 'util';
import { createRequire } from 'module';
import os from 'os';
import { cached } from '@/server/apiCache';

const execAsync = promisify(exec);

interface MacGpuResult {
  name: string;
  memUsed: number;
  memTotal: number;
  gpuLoad: number;
  temperature: number;
  fanSpeed: number;
  powerDraw: number;
}

async function getMacGpuInfo(): Promise<MacGpuResult | null> {
  try {
    const memoryTotal = os.totalmem() / (1024 * 1024);

    // Get GPU name and core count from system_profiler
    let gpuName = 'Apple GPU';
    try {
      const { stdout: spOut } = await execAsync(
        'system_profiler SPDisplaysDataType 2>/dev/null | grep -E "Chipset Model|Total Number of Cores"',
        { encoding: 'utf-8', timeout: 5000 },
      );
      const nameMatch = spOut.match(/Chipset Model:\s*(.+)/);
      const coresMatch = spOut.match(/Total Number of Cores:\s*(\d+)/);
      if (nameMatch) {
        gpuName = nameMatch[1].trim();
        if (coresMatch) {
          gpuName += ` GPU (${coresMatch[1]} cores)`;
        }
      }
    } catch {
      // fallback to generic name
    }

    let temperature = 0;
    let gpuLoad = 0;
    let fanSpeed = 0;
    let powerDraw = 0;
    let memUsed = 0;
    let memTotal = memoryTotal;

    try {
      // Use createRequire to hide from webpack static analysis so it doesn't fail on non-mac platforms
      const nativeRequire = createRequire(import.meta.url);
      const ms = nativeRequire('macstats') as any;

      try {
        const gpuData = ms.getGpuDataSync();
        temperature = gpuData.temperature || 0;
        gpuLoad = gpuData.usage || 0;
      } catch {
        // ignore
      }

      try {
        const fanData = ms.getFanDataSync();
        const fanKeys = Object.keys(fanData);
        if (fanKeys.length > 0) {
          fanSpeed = fanData[fanKeys[0]].rpm || 0;
        }
      } catch {
        // ignore
      }

      try {
        const powerData = ms.getPowerDataSync();
        powerDraw = powerData.gpu || 0;
      } catch {
        // ignore
      }

      try {
        const ramData = ms.getRAMUsageSync();
        memUsed = ramData.used / (1024 * 1024);
        memTotal = ramData.total / (1024 * 1024);
      } catch {
        // ignore
      }
    } catch (error) {
      console.warn('macstats not available:', error);
    }

    return { name: gpuName, memUsed, memTotal, gpuLoad, temperature, fanSpeed, powerDraw };
  } catch {
    return null;
  }
}

async function getGpuInfo() {
  // Get platform
  const platform = os.platform();
  const isMac = platform === 'darwin';

  if (isMac) {
    const macGpu = await getMacGpuInfo();
    if (macGpu) {
      return {
        hasGpuSmi: false,
        isMac: true,
        gpus: [
          {
            index: 0,
            name: macGpu.name,
            driverVersion: 'macOS',
            temperature: Math.round(macGpu.temperature),
            utilization: {
              gpu: macGpu.gpuLoad,
              memory: macGpu.memTotal > 0 ? Math.round((macGpu.memUsed / macGpu.memTotal) * 100) : 0,
            },
            memory: {
              total: Math.round(macGpu.memTotal),
              free: Math.round(macGpu.memTotal - macGpu.memUsed),
              used: Math.round(macGpu.memUsed),
            },
            power: { draw: macGpu.powerDraw, limit: 0 },
            clocks: { graphics: 0, memory: 0 },
            fan: { speed: macGpu.fanSpeed },
          },
        ],
      };
    }
    return {
      hasGpuSmi: false,
      isMac: true,
      gpus: [],
      error: 'Could not read Mac GPU stats',
    };
  }

  // Check if rocm-smi is available
  const hasRocmSmi = await checkRocmSmi();

  if (!hasRocmSmi) {
    return {
      hasGpuSmi: false,
      isMac: false,
      gpus: [],
      error: 'rocm-smi not found or not accessible',
    };
  }

  // Get GPU stats
  const gpuStats = await getGpuStats();

  return {
    hasGpuSmi: true,
    gpus: gpuStats,
  };
}

export async function GET() {
  try {
    const gpuInfo = await cached('gpu-info', getGpuInfo);
    return NextResponse.json(gpuInfo);
  } catch (error) {
    console.error('Error fetching AMD GPU stats:', error);
    return NextResponse.json(
      {
        hasGpuSmi: false,
        isMac: false,
        gpus: [],
        error: `Failed to fetch GPU stats: ${error instanceof Error ? error.message : String(error)}`,
      },
      { status: 500 },
    );
  }
}

async function checkRocmSmi(): Promise<boolean> {
  try {
    await execAsync('which rocm-smi');
    return true;
  } catch (error) {
    return false;
  }
}

// rocm-smi's JSON key names have shifted across ROCm releases (e.g. "Temperature (Sensor edge) (C)"
// vs "Temperature (Sensor junction) (C)"), so rather than depend on one exact key, scan for the
// first key that contains all of the given (case-insensitive) substrings and pull the first
// number out of its value.
function findNumber(entry: Record<string, string>, mustInclude: string[]): number | null {
  for (const [key, value] of Object.entries(entry)) {
    const lowerKey = key.toLowerCase();
    if (mustInclude.every(part => lowerKey.includes(part))) {
      const match = String(value).match(/-?\d+(\.\d+)?/);
      if (match) return parseFloat(match[0]);
    }
  }
  return null;
}

function findString(entry: Record<string, string>, mustInclude: string[]): string | null {
  for (const [key, value] of Object.entries(entry)) {
    const lowerKey = key.toLowerCase();
    if (mustInclude.every(part => lowerKey.includes(part))) {
      return String(value);
    }
  }
  return null;
}

async function getGpuStats() {
  // --showallinfo pulls every metric rocm-smi knows about for each card; we then pick out the
  // fields we care about defensively since exact key names vary between ROCm versions.
  const { stdout } = await execAsync('rocm-smi --showallinfo --json', {
    env: { ...process.env },
  });

  let parsed: Record<string, Record<string, string>>;
  try {
    parsed = JSON.parse(stdout);
  } catch {
    return [];
  }

  const cardEntries = Object.entries(parsed).filter(([key]) => /^card\d+$/i.test(key));

  return cardEntries.map(([cardKey, entry], idx) => {
    const index = parseInt(cardKey.replace(/\D/g, ''), 10) || idx;

    const name =
      findString(entry, ['card', 'model']) ||
      findString(entry, ['card', 'series']) ||
      findString(entry, ['device', 'name']) ||
      'AMD GPU';

    const driverVersion = findString(entry, ['driver', 'version']) || 'unknown';

    const temperature = findNumber(entry, ['temperature', 'edge']) ?? findNumber(entry, ['temperature']) ?? 0;

    const gpuUtil = findNumber(entry, ['gpu', 'use']) ?? 0;
    const memUtil = findNumber(entry, ['memory', 'use']) ?? findNumber(entry, ['gpu', 'memory', 'use']) ?? 0;

    // rocm-smi reports VRAM in bytes; convert to MiB to match the shape the frontend expects
    const memTotalBytes = findNumber(entry, ['vram', 'total', 'memory']) ?? 0;
    const memUsedBytes = findNumber(entry, ['vram', 'total', 'used', 'memory']) ?? findNumber(entry, ['vram', 'used']) ?? 0;
    const memTotal = Math.round(memTotalBytes / (1024 * 1024));
    const memUsed = Math.round(memUsedBytes / (1024 * 1024));
    const memFree = Math.max(memTotal - memUsed, 0);

    const powerDraw = findNumber(entry, ['power', 'w)']) ?? findNumber(entry, ['power']) ?? 0;
    const powerLimit = findNumber(entry, ['power', 'cap']) ?? 0;

    const clockGraphics = findNumber(entry, ['sclk']) ?? 0;
    const clockMemory = findNumber(entry, ['mclk']) ?? 0;

    const fanSpeed = findNumber(entry, ['fan', 'speed', '%']) ?? 0;

    return {
      index,
      name,
      driverVersion,
      temperature: Math.round(temperature),
      utilization: {
        gpu: Math.round(gpuUtil),
        memory: Math.round(memUtil),
      },
      memory: {
        total: memTotal,
        free: memFree,
        used: memUsed,
      },
      power: {
        draw: powerDraw,
        limit: powerLimit,
      },
      clocks: {
        graphics: Math.round(clockGraphics),
        memory: Math.round(clockMemory),
      },
      fan: {
        speed: Math.round(fanSpeed),
      },
    };
  });
}
