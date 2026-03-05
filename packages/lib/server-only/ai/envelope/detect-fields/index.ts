import { createCanvas, loadImage } from '@napi-rs/canvas';
import { DocumentStatus, type Field, RecipientRole } from '@prisma/client';
import { generateObject } from 'ai';
import pMap from 'p-map';

import { prisma } from '@documenso/prisma';

import { AppError, AppErrorCode } from '../../../../errors/app-error';
import { getFileServerSide } from '../../../../universal/upload/get-file.server';
import { resizeImageToGeminiImage } from '../../../../utils/images/resize-image-to-gemini-image';
import type { GeminiImageTransform } from '../../../../utils/images/resize-image-to-gemini-image';
import { getEnvelopeById } from '../../../envelope/get-envelope-by-id';
import { createEnvelopeRecipients } from '../../../recipient/create-envelope-recipients';
import { getDetectionModel } from '../../model';
import { pdfToImages } from '../../pdf-to-images';
import {
  buildRecipientContextMessage,
  normalizeDetectedField,
  resolveRecipientFromKey,
} from './helpers';
import { SYSTEM_PROMPT } from './prompt';
import { ZSubmitDetectedFieldsInputSchema } from './schema';
import type { SubmitDetectedFieldsInput } from './schema';
import type {
  NormalizedFieldWithContext,
  NormalizedFieldWithPage,
  RecipientContext,
} from './types';

export type DetectFieldsFromEnvelopeOptions = {
  context?: string;
  envelopeId: string;
  userId: number;
  teamId: number;
  onProgress?: (progress: DetectFieldsProgress) => void;
};

export const detectFieldsFromEnvelope = async ({
  context,
  envelopeId,
  userId,
  teamId,
  onProgress,
}: DetectFieldsFromEnvelopeOptions) => {
  const envelope = await getEnvelopeById({
    id: {
      type: 'envelopeId',
      id: envelopeId,
    },
    userId,
    teamId,
    type: null,
  });

  if (envelope.status !== DocumentStatus.DRAFT) {
    throw new AppError(AppErrorCode.INVALID_REQUEST, {
      message: 'Cannot detect fields for a non-draft envelope',
    });
  }

  // Extract recipients for field assignment context
  const recipients: RecipientContext[] = envelope.recipients.map((r) => ({
    id: r.id,
    name: r.name,
    email: r.email,
  }));

  const allFields: NormalizedFieldWithContext[] = [];

  for (const item of envelope.envelopeItems) {
    const existingFields = await prisma.field.findMany({
      where: {
        envelopeItemId: item.id,
      },
    });

    const pdfBytes = await getFileServerSide(item.documentData);
    const fields = await detectFieldsFromPdf({
      pdfBytes,
      existingFields,
      recipients,
      context,
      onProgress,
    });

    // Resolve recipientKey to actual recipient and add context
    const fieldsWithContext = await Promise.all(
      fields.map(async (field) => {
        const { recipientKey, ...fieldWithoutKey } = field;

        let resolvedRecipient = resolveRecipientFromKey(recipientKey, recipients);

        // If no recipients exist, create a blank recipient
        if (!resolvedRecipient) {
          const { recipients: createdRecipients } = await createEnvelopeRecipients({
            id: {
              id: envelope.id,
              type: 'envelopeId',
            },
            recipients: [
              {
                name: '',
                email: '',
                role: RecipientRole.SIGNER,
              },
            ],
            userId,
            teamId,
          });

          resolvedRecipient = createdRecipients[0];
        }

        return {
          ...fieldWithoutKey,
          envelopeItemId: item.id,
          recipientId: resolvedRecipient.id,
        };
      }),
    );

    allFields.push(...fieldsWithContext);
  }

  return allFields;
};

export type DetectFieldsProgress = {
  pagesProcessed: number;
  totalPages: number;
  fieldsDetected: number;
};

export type DetectFieldsFromPdfOptions = {
  pdfBytes: Uint8Array;
  recipients?: RecipientContext[];
  existingFields?: Field[];
  context?: string;
  onProgress?: (progress: DetectFieldsProgress) => void;
};

export const detectFieldsFromPdf = async ({
  pdfBytes,
  recipients = [],
  existingFields = [],
  context,
  onProgress,
}: DetectFieldsFromPdfOptions) => {
  const pageImages = await pdfToImages(pdfBytes);

  if (pageImages.length === 0) {
    return [];
  }

  let pagesProcessed = 0;
  let totalFieldsDetected = 0;

  const results = await pMap(
    pageImages,
    async (page) => {
      // Get existing fields for this page
      const fieldsOnPage = existingFields.filter((f) => f.page === page.pageNumber);

      // Mask existing fields on the image
      const maskedImage = await maskFieldsOnImage({
        image: page.image,
        width: page.width,
        height: page.height,
        fields: fieldsOnPage,
      });

      const { rawFields, transform } = await detectFieldsFromPage({
        image: maskedImage,
        pageNumber: page.pageNumber,
        recipients,
        context,
      });

      // Convert bounding boxes to normalized positions and add page number.
      // Pass transform so the padding added by resizeImageToGeminiImage is
      // correctly reversed before expressing coordinates as page percentages.
      const normalizedFields = rawFields.map(
        (field): NormalizedFieldWithPage => ({
          ...normalizeDetectedField(field, transform),
          pageNumber: page.pageNumber,
        }),
      );

      // Update progress
      pagesProcessed += 1;
      totalFieldsDetected += normalizedFields.length;

      onProgress?.({
        pagesProcessed,
        totalPages: pageImages.length,
        fieldsDetected: totalFieldsDetected,
      });

      return normalizedFields;
    },
    { concurrency: 5 },
  );

  return results.flat();
};

type MaskFieldsOnImageOptions = {
  image: Buffer;
  width: number;
  height: number;
  fields: Field[];
};

/**
 * Draw black rectangles over existing fields to prevent re-detection.
 */
const maskFieldsOnImage = async ({ image, width, height, fields }: MaskFieldsOnImageOptions) => {
  if (fields.length === 0) {
    return image;
  }

  const img = await loadImage(image);
  const canvas = createCanvas(width, height);
  const ctx = canvas.getContext('2d');

  // Draw the original image
  ctx.drawImage(img, 0, 0, width, height);

  // Draw black rectangles over existing fields
  ctx.fillStyle = '#000000';

  for (const field of fields) {
    // field positions and width,height are on a 0-100 percentage scale
    const x = (field.positionX.toNumber() / 100) * width;
    const y = (field.positionY.toNumber() / 100) * height;
    const w = (field.width.toNumber() / 100) * width;
    const h = (field.height.toNumber() / 100) * height;

    ctx.fillRect(x, y, w, h);
  }

  return canvas.encode('jpeg');
};

type DetectFieldsFromPageOptions = {
  image: Buffer;
  pageNumber: number;
  recipients: RecipientContext[];
  context?: string;
};

const detectFieldsFromPage = async ({
  image,
  pageNumber,
  recipients,
  context,
}: DetectFieldsFromPageOptions) => {
  // Resize to 1000x1000 square with padding to preserve aspect ratio.
  // The transform records offsetX/offsetY so we can un-pad AI coordinates later.
  const { image: resizedImage, transform } = await resizeImageToGeminiImage({ image });

  // Resolve provider and model from environment configuration (model.ts)
  const { model: detectionModel, provider: detectionProvider } = getDetectionModel();

  // Build messages array
  const messages: Parameters<typeof generateObject>[0]['messages'] = [
    {
      role: 'user',
      content: buildRecipientContextMessage(recipients),
    },
  ];

  // Add user-provided context if available
  if (context?.trim()) {
    messages.push({
      role: 'user',
      content: `Additional context about recipients:\n${context.trim()}`,
    });
  }

  // Add the page analysis request with image
  messages.push({
    role: 'user',
    content: [
      {
        type: 'text',
        text: `Analyze this document page (page ${pageNumber}) and detect all empty fillable fields. Submit the fields using the tool. Remember: only detect EMPTY fields, exclude labels from bounding boxes, use 0-1000 normalized coordinates, and IGNORE any solid black rectangles (those are existing fields).`,
      },
      {
        type: 'image',
        image: resizedImage,
      },
    ],
  });

  let parsed: SubmitDetectedFieldsInput | null = null;

  try {
    const result = await generateObject({
      model: detectionModel,
      system: SYSTEM_PROMPT,
      schema: ZSubmitDetectedFieldsInputSchema,
      messages,
      // Reasoning models (kimi-k2.5, DeepSeek-R1, etc.) do not support temperature.
      // Only pass it for Google; for other providers omit it entirely to avoid
      // the AI SDK warning and potential hard failures on reasoning-model backends.
      ...(detectionProvider === 'google' && { temperature: 0.5 }),
      // Thinking budget is a Google-only feature — omit for other providers
      ...(detectionProvider === 'google' && {
        providerOptions: {
          google: {
            thinkingConfig: {
              thinkingBudget: 8000,
            },
          },
        },
      }),
    });

    parsed = result.object ?? null;
  } catch (err) {
    // Open-source / reasoning models (e.g. kimi-k2.5, Qwen, DeepSeek-R1) often:
    //  • Wrap JSON in markdown code fences
    //  • Use alternative key names ("fieldType", "boundingBox", etc.)
    //  • Return text instead of a structured tool-call response
    // Try to extract the raw text from several places the AI SDK stores it.
    const errObj = err instanceof Error ? (err as Record<string, unknown>) : {};

    const rawText: string =
      (typeof errObj['text'] === 'string' && errObj['text']) ||
      (typeof (errObj['cause'] as Record<string, unknown> | undefined)?.['text'] === 'string' &&
        ((errObj['cause'] as Record<string, unknown>)['text'] as string)) ||
      '';

    if (rawText) {
      parsed = normalizeModelTextOutput(rawText, transform);
    }

    if (!parsed) {
      console.warn(
        '[detect-fields] Failed to parse model output:',
        err instanceof Error ? err.message : err,
      );
    }
  }

  return { rawFields: parsed?.fields ?? [], transform };
};

/**
 * Strips markdown code fences and normalizes alternative field key names
 * used by open-source models that don't strictly follow the schema.
 *
 * Handles:
 *  - Markdown code fences: ```json ... ```
 *  - Flat array response instead of { fields: [...] }
 *  - "fieldType" / "field_type" instead of "type"
 *  - "boundingBox" / "bounding_box" / "bbox" instead of "box2d"
 *  - Missing "confidence" (defaults to "medium")
 *  - Coordinate frame: open-source models output content-relative 0-1000 coords
 *    in [xMin, yMin, xMax, yMax] order. These are converted to padded-canvas
 *    [yMin, xMin, yMax, xMax] so that normalizeDetectedField produces correct
 *    page percentages when it un-pads and renormalizes.
 */
const normalizeModelTextOutput = (
  text: string,
  transform: GeminiImageTransform,
): SubmitDetectedFieldsInput | null => {
  try {
    // Strip markdown code fences (```json ... ``` or ``` ... ```)
    const stripped = text
      .replace(/^```(?:json)?\s*\n?/m, '')
      .replace(/\n?```\s*$/, '')
      .trim();

    const raw = JSON.parse(stripped) as unknown;

    // Accept both a flat array and { fields: [...] }
    const rawFields = Array.isArray(raw)
      ? raw
      : Array.isArray((raw as Record<string, unknown>).fields)
        ? ((raw as Record<string, unknown>).fields as unknown[])
        : [];

    const { resizedWidth, resizedHeight, size, offsetX, offsetY } = transform;

    const fields = rawFields.map((f) => {
      const field = f as Record<string, unknown>;

      let box2d: unknown;

      if (field.box2d) {
        // Gemini-style: already in padded-canvas [yMin, xMin, yMax, xMax] — use as-is
        box2d = field.box2d;
      } else {
        // Open-source models output [xMin, yMin, xMax, yMax] in a content-relative
        // 0-1000 scale where (0,0) = top-left of the document, NOT the padded canvas.
        // Convert to padded-canvas coordinates so normalizeDetectedField works correctly:
        //   canvas_x = content_x * (resizedWidth / size) + offsetX
        //   canvas_y = content_y * (resizedHeight / size) + offsetY
        // Then reorder to [yMin, xMin, yMax, xMax] schema order.
        const rawCoords = (field.boundingBox ?? field.bounding_box ?? field.bbox) as
          | number[]
          | undefined;

        if (rawCoords && rawCoords.length === 4) {
          const [xMin, yMin, xMax, yMax] = rawCoords;
          const scaleX = resizedWidth / size;
          const scaleY = resizedHeight / size;
          const canvasXMin = xMin * scaleX + offsetX;
          const canvasYMin = yMin * scaleY + offsetY;
          const canvasXMax = xMax * scaleX + offsetX;
          const canvasYMax = yMax * scaleY + offsetY;
          // Schema order: [yMin, xMin, yMax, xMax]
          box2d = [canvasYMin, canvasXMin, canvasYMax, canvasXMax];
        } else {
          box2d = [0, 0, 100, 100];
        }
      }

      return {
        type: field.type ?? field.fieldType ?? field.field_type ?? 'TEXT',
        box2d,
        recipientKey: field.recipientKey ?? field.recipient_key ?? field.recipient ?? '',
        confidence: field.confidence ?? 'medium',
      };
    });

    const validated = ZSubmitDetectedFieldsInputSchema.safeParse({ fields });
    return validated.success ? validated.data : null;
  } catch {
    return null;
  }
};
