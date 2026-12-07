import { describe, expect, it, vi, afterEach } from "vitest";
import { fmtNum, fmtUSD, fmtPct, fmtDate, wilson, getJSON } from "../../static/js/common.js";

// Intl memakai spasi tak-pecah di beberapa lingkungan; samakan dulu.
const flat = (s) => s.replace(/ /g, " ");

describe("format angka (lokal id-ID)", () => {
  it("memakai koma desimal dan titik ribuan", () => {
    expect(fmtNum(1234567.891, 2)).toBe("1.234.567,89");
    expect(fmtUSD(65000)).toBe("$65.000,00");
  });
  it("fmtPct memberi tanda + hanya untuk nilai positif", () => {
    expect(fmtPct(1.5)).toBe("+1,50%");
    expect(fmtPct(-1.5)).toBe("-1,50%");
    expect(fmtPct(0)).toBe("0,00%");
  });
  it("fmtDate membaca tanggal ISO sebagai UTC (tidak bergeser zona waktu)", () => {
    expect(flat(fmtDate("2025-01-01"))).toBe("1 Januari 2025");
  });
});

describe("wilson", () => {
  it("n=0 → rentang penuh", () => {
    expect(wilson(0, 0)).toEqual([0, 100]);
  });
  it("selang membungkus proporsi dan tetap di 0..100", () => {
    const [lo, hi] = wilson(60, 100);
    expect(lo).toBeLessThan(60);
    expect(hi).toBeGreaterThan(60);
    expect(lo).toBeGreaterThanOrEqual(0);
    expect(hi).toBeLessThanOrEqual(100);
  });
  it("cocok dengan nilai rujukan 60/100 (≈50,2–69,1; dihitung terpisah dengan Python)", () => {
    const [lo, hi] = wilson(60, 100);
    expect(lo).toBeCloseTo(50.2, 1);
    expect(hi).toBeCloseTo(69.06, 1);
  });
  it("k=n tidak melewati 100", () => {
    expect(wilson(10, 10)[1]).toBeLessThanOrEqual(100);
  });
});

describe("getJSON", () => {
  afterEach(() => { vi.restoreAllMocks(); delete window.__STATIC_BASE__; });
  it("galat HTTP membawa kode status", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({ ok: false, status: 503, json: async () => ({}) });
    await expect(getJSON("/x.json")).rejects.toMatchObject({ status: 503 });
  });
  it("respons ok mengembalikan JSON", async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ a: 1 }) });
    await expect(getJSON("/x.json")).resolves.toEqual({ a: 1 });
  });
});
