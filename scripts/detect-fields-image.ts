/**
 * Detect Fields - Image Output Script
 *
 * Runs the AI field detection pipeline on a PDF and outputs JPEG images
 * for each page with the detected fields highlighted as colored boxes.
 *
 * Usage:
 *   npm run detect-fields-image <path-to-pdf>
 *
 * Example:
 *   npm run detect-fields-image assets/form-fields-test.pdf
 *
 * Output:
 *   {filename}-page-1-detected.jpg, {filename}-page-2-detected.jpg, ...
 *
 * Strategy:
 *   1. Detect fields via AI (internally converts PDF → images for Gemini).
 *   2. Annotate the original PDF bytes with colored rectangles using pdf-lib.
 *   3. Render the annotated PDF to JPEG images via a single pdfToImages call.
 *   This avoids calling pdfToImages twice, which crashes on Windows.
 */
import { PDFDocument, rgb } from '@cantoo/pdf-lib';
import { readFile, writeFile } from 'node:fs/promises';
import { basename, dirname, join, resolve } from 'node:path';

import { detectFieldsFromPdf } from '../packages/lib/server-only/ai/envelope/detect-fields/index.js';
import { pdfToImages } from '../packages/lib/server-only/ai/pdf-to-images.js';

type NormalizedField = {
  type: string;
  pageNumber: number;
  positionX: number;
  positionY: number;
  width: number;
  height: number;
  confidence?: string;
};

// Colors per field type as pdf-lib rgb triples
const FIELD_COLORS: Record<string, ReturnType<typeof rgb>> = {
  SIGNATURE: rgb(1, 0.42, 0.42),
  INITIALS: rgb(1, 0.62, 0.48),
  DATE: rgb(0.31, 0.8, 0.77),
  TEXT: rgb(0.27, 0.72, 0.82),
  NAME: rgb(1, 0.63, 0.48),
  EMAIL: rgb(0.6, 0.85, 0.78),
  NUMBER: rgb(0.73, 0.56, 0.81),
  CHECKBOX: rgb(0.97, 0.86, 0.44),
  RADIO: rgb(0.97, 0.72, 0.22),
};

const DEFAULT_COLOR = rgb(0.58, 0.65, 0.65);

/**
 * Draw detected field bounding boxes onto the PDF pages using pdf-lib.
 * Returns the annotated PDF bytes ready for rendering.
 */
const annotateFieldsOnPdf = async (
  pdfBuffer: Buffer,
  fields: NormalizedField[],
): Promise<Uint8Array> => {
  const pdfDoc = await PDFDocument.load(pdfBuffer);
  const pages = pdfDoc.getPages();

  for (const field of fields) {
    const page = pages[field.pageNumber - 1];

    if (!page) continue;

    const { width: pageWidth, height: pageHeight } = page.getSize();

    const fieldX = (field.positionX / 100) * pageWidth;
    const fieldY = (field.positionY / 100) * pageHeight;
    const fieldW = (field.width / 100) * pageWidth;
    const fieldH = (field.height / 100) * pageHeight;

    // PDF coordinate origin is bottom-left, so invert Y
    const pdfY = pageHeight - fieldY - fieldH;

    const color = FIELD_COLORS[field.type] ?? DEFAULT_COLOR;

    // Semi-transparent filled rectangle with solid border
    page.drawRectangle({
      x: fieldX,
      y: pdfY,
      width: fieldW,
      height: fieldH,
      color,
      opacity: 0.25,
      borderColor: color,
      borderWidth: 2,
      borderOpacity: 1,
    });

    // Field type label
    try {
      page.drawText(field.type, {
        x: fieldX + 3,
        y: pdfY + fieldH - 14,
        size: 10,
        color,
        opacity: 1,
      });
    } catch {
      // Font embedding errors are non-fatal; the colored box is still visible
    }
  }

  return pdfDoc.save();
};

const main = async () => {
  const inputPath = process.argv[2];

  if (!inputPath) {
    console.error('Usage: npm run detect-fields-image <path-to-pdf>');
    console.error('Example: npm run detect-fields-image assets/form-fields-test.pdf');
    process.exit(1);
  }

  const fullPath = resolve(inputPath);
  const outputDir = dirname(fullPath);
  const fileName = basename(fullPath, '.pdf');

  console.log(`Reading: ${fullPath}`);

  const pdfBuffer = await readFile(fullPath);

  console.log('Detecting fields...');

  const fields = await detectFieldsFromPdf({
    pdfBytes: new Uint8Array(pdfBuffer),
    onProgress: (progress) => {
      console.log(
        `  Page ${progress.pagesProcessed}/${progress.totalPages} — ${progress.fieldsDetected} fields detected`,
      );
    },
  });

  console.log(`\nDetected ${fields.length} field(s) total.`);

  if (fields.length === 0) {
    console.log('No fields detected. No output images produced.');
    return;
  }

  // Annotate a copy of the PDF with colored field boxes (no extra pdfToImages call)
  console.log('Annotating PDF with detected fields...');
  const annotatedPdfBytes = await annotateFieldsOnPdf(pdfBuffer, fields);

  // Render annotated PDF to JPEG images — single pdfToImages call in this script
  console.log('Rendering annotated pages to images...');
  const pageImages = await pdfToImages(annotatedPdfBytes, { scale: 2 });

  const outputPaths: string[] = [];

  for (const pageImage of pageImages) {
    const outputPath = join(outputDir, `${fileName}-page-${pageImage.pageNumber}-detected.jpg`);
    await writeFile(outputPath, pageImage.image);
    outputPaths.push(outputPath);

    const pageFieldCount = fields.filter((f) => f.pageNumber === pageImage.pageNumber).length;
    console.log(`  Saved page ${pageImage.pageNumber}: ${outputPath} (${pageFieldCount} field(s))`);
  }

  console.log('\nField details:');
  for (const field of fields) {
    console.log(
      `  [Page ${field.pageNumber}] ${field.type.padEnd(12)} at (${field.positionX.toFixed(1)}%, ${field.positionY.toFixed(1)}%)  ${field.width.toFixed(1)}% x ${field.height.toFixed(1)}%  confidence: ${field.confidence ?? 'N/A'}`,
    );
  }

  console.log('\nOutput images:');
  for (const p of outputPaths) {
    console.log(`  ${p}`);
  }
};

main().catch((err) => {
  console.error('Error:', err);
  process.exit(1);
});
