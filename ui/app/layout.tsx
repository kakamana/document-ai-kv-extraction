import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Document AI — Invoice / Receipt KV Extraction",
  description:
    "Field-level extraction from invoice text. Synthetic data; LayoutLMv3 production reference.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
