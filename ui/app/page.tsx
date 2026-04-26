"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type ExtractResponse = {
  fields: Record<string, string | number | null>;
  confidence: Record<string, number>;
  field_f1_target: number;
};

const SAMPLE_INVOICE = `Acme Widgets LLC
Invoice #: INV-1234567   Date: 2024-01-15
--------------------------------------------------
  Widget A   qty=3   unit=  100.00  line=    300.00
  Widget B   qty=1   unit=  949.50  line=    949.50
--------------------------------------------------
Total: USD 1,249.50
`;

const FIELDS = ["invoice_no", "date", "vendor", "total"] as const;

export default function Home() {
  const [text, setText] = useState<string>(SAMPLE_INVOICE);
  const [result, setResult] = useState<ExtractResponse | null>(null);
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true);
    const res = await fetch(`${API}/extract`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    setResult(await res.json());
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <h1 className="text-3xl font-bold">
        Document AI — Invoice KV Extraction
      </h1>
      <p className="opacity-70 mb-6">
        Paste invoice text below and the extractor returns invoice number,
        date, vendor, and total with per-field confidence.
      </p>

      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        rows={14}
        className="w-full border rounded-xl p-3 font-mono text-sm"
      />

      <div className="mt-3 flex items-center gap-3">
        <button
          onClick={run}
          disabled={loading || !text.trim()}
          className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
        >
          {loading ? "Extracting..." : "Extract fields"}
        </button>
        <button
          onClick={() => setText(SAMPLE_INVOICE)}
          className="rounded-xl px-4 py-2 border"
        >
          Reset to sample
        </button>
      </div>

      {result && (
        <section className="mt-8">
          <div className="text-xs uppercase opacity-60 mb-2">
            Extracted fields (F1 target {result.field_f1_target})
          </div>
          <table className="w-full border rounded-xl overflow-hidden text-sm">
            <thead className="bg-gray-50">
              <tr>
                <th className="text-left px-3 py-2">Field</th>
                <th className="text-left px-3 py-2">Value</th>
                <th className="text-left px-3 py-2">Confidence</th>
              </tr>
            </thead>
            <tbody>
              {FIELDS.map((f) => {
                const v = result.fields[f];
                const c = result.confidence[f] ?? 0;
                return (
                  <tr key={f} className="border-t">
                    <td className="px-3 py-2 font-medium capitalize">
                      {f.replace("_", " ")}
                    </td>
                    <td className="px-3 py-2 font-mono">
                      {v === null ? <span className="opacity-50">—</span> : String(v)}
                    </td>
                    <td className="px-3 py-2">
                      <span
                        className={
                          c >= 0.8
                            ? "text-green-700"
                            : c >= 0.5
                            ? "text-amber-700"
                            : "text-red-700"
                        }
                      >
                        {(c * 100).toFixed(0)}%
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>
      )}
    </main>
  );
}
