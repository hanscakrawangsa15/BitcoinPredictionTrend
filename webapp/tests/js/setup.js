// common.js membaca matchMedia dan window.__STATIC_BASE__ saat dimuat; jsdom tidak punya matchMedia.
globalThis.matchMedia = globalThis.matchMedia || ((q) => ({ matches: false, media: q, addEventListener() {}, removeEventListener() {} }));
