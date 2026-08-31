import type { DetectionResult, HistoryEntry, ModelMetric, Verdict } from "./types";

export class DetectionFailedError extends Error {}

export async function analyzeFile(file: File): Promise<DetectionResult> {
  const form = new FormData();
  form.append("file", file);

  let res: Response;
  try {
    res = await fetch("/api/detect", { method: "POST", body: form });
  } catch {
    throw new DetectionFailedError("后端服务不可用，请稍后再试");
  }

  if (!res.ok) {
    // Backend is reachable and explicitly rejected/failed this file — surface the real
    // reason, never silently substitute a fake result for a real error.
    const body = await res.json().catch(() => null);
    throw new DetectionFailedError(body?.detail ?? `检测失败（后端返回 ${res.status}）`);
  }
  return (await res.json()) as DetectionResult;
}

// Offline fallback only (shown when /api/metrics is unreachable). Numbers mirror the real
// checkpoints/metrics.json test-set results so a demo without the backend doesn't display
// fabricated figures; the "（离线兜底）" marker makes it obvious these aren't live.
const MOCK_METRICS: ModelMetric[] = [
  { model: "LightGBM (EMBER 静态特征基线)（离线兜底）", accuracy: 0.9723, precision: 0.9732, recall: 0.9714, f1: 0.9723 },
  { model: "MLP 深度模型 (本系统)（离线兜底）", accuracy: 0.9837, precision: 0.9846, recall: 0.9827, f1: 0.9837 },
];

export async function fetchMetrics(): Promise<ModelMetric[]> {
  try {
    const res = await fetch("/api/metrics");
    if (!res.ok) throw new Error(`backend responded ${res.status}`);
    return (await res.json()) as ModelMetric[];
  } catch {
    return MOCK_METRICS;
  }
}

// Backend-persisted detection history (SQLite). Maps the richer HistoryRecord rows down to the
// HistoryEntry shape the table already renders. Returns [] when the backend is unreachable
// (frontend-only dev) rather than throwing, so the History page just shows its empty state.
export async function fetchHistory(limit = 100): Promise<HistoryEntry[]> {
  try {
    const res = await fetch(`/api/history?limit=${limit}`);
    if (!res.ok) throw new Error(`backend responded ${res.status}`);
    const records = (await res.json()) as Array<{
      id: number;
      createdAt: string;
      filename: string;
      verdict: Verdict;
      confidence: number;
      family: string | null;
    }>;
    return records.map((r) => ({
      id: String(r.id),
      filename: r.filename,
      verdict: r.verdict,
      confidence: r.confidence,
      family: r.family,
      timestamp: new Date(r.createdAt).toLocaleString("zh-CN"),
    }));
  } catch {
    return [];
  }
}
