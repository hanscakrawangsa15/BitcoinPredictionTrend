import { describe, expect, it } from "vitest";
import { SURVEY } from "../../static/js/kuesioner-schema.js";

const questions = SURVEY.sections.flatMap((s) => s.questions);
const TYPES = new Set(["yn", "choice", "scale", "tf", "short", "long"]);

describe("skema kuesioner", () => {
  it("id soal unik", () => {
    const ids = questions.map((q) => q.id);
    expect(new Set(ids).size).toBe(ids.length);
  });
  it("tiap soal bertipe dikenal dan berteks", () => {
    for (const q of questions) {
      expect(TYPES.has(q.type), `${q.id}: tipe ${q.type}`).toBe(true);
      expect(q.text?.length, `${q.id}: teks kosong`).toBeGreaterThan(0);
    }
  });
  it("soal pilihan punya opsi dengan nilai unik", () => {
    for (const q of questions.filter((x) => x.type === "choice")) {
      const v = q.options.map((o) => o.value);
      expect(v.length, q.id).toBeGreaterThan(1);
      expect(new Set(v).size, q.id).toBe(v.length);
    }
  });
  it("soal persetujuan ada dan bertipe ya/tidak", () => {
    const c = questions.find((q) => q.id === SURVEY.consent);
    expect(c?.type).toBe("yn");
  });
  it("showIf hanya merujuk soal yang ada", () => {
    const ids = new Set(questions.map((q) => q.id));
    for (const q of questions.filter((x) => x.showIf)) {
      expect(ids.has(q.showIf.id), `${q.id} → ${q.showIf.id}`).toBe(true);
    }
  });
  it("kunci jawaban tidak bocor ke berkas publik", () => {
    const json = JSON.stringify(SURVEY).toLowerCase();
    for (const k of ['"answer"', '"correct"', '"kunci"', '"key"']) expect(json.includes(k), k).toBe(false);
  });
});
