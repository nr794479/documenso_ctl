/**
 * AI Detection Model Factory
 * ─────────────────────────────────────────────────────────────────────────────
 * Single point of change for switching AI providers and models.
 *
 * Set these variables in .env to control which provider/model is used:
 *
 *   AI_PROVIDER=google         Uses GOOGLE_VERTEX_API_KEY (default)
 *   AI_PROVIDER=nvidia-nim     Uses NVIDIA_NIM_API_KEY
 *   AI_PROVIDER=ollama         Uses OLLAMA_API_KEY + OLLAMA_BASE_URL
 *
 *   AI_MODEL_ID=<model-id>     Override the default model for the active provider
 *
 * ─── Default model IDs ───────────────────────────────────────────────────────
 *   google:
 *     gemini-3-flash-preview          (current default, best accuracy, proprietary)
 *     gemini-2.0-flash                (alternative Google model)
 *
 *   nvidia-nim:  (endpoint: https://integrate.api.nvidia.com/v1)
 *     qwen/qwen2.5-vl-7b-instruct     (recommended if available in your NIM plan)
 *     nvidia/llama-3.2-11b-vision-instruct  (widely available fallback)
 *     microsoft/phi-3.5-vision-instruct     (smaller/faster fallback)
 *     Browse full catalog: https://build.nvidia.com/explore/vision
 *
 *   ollama:  uses OpenAI-compatible /v1/chat/completions endpoint
 *     OLLAMA_BASE_URL format (must end with /v1):
 *       Local instance:  http://localhost:11434/v1   (default, no auth needed)
 *       Ollama cloud:    https://ollama.com/v1       (requires OLLAMA_API_KEY from ollama.com/settings/keys)
 *     Cloud models (qwen3-vl:235b-instruct-cloud, etc.) run on Ollama cloud hardware.
 *     Local models (qwen2.5-vl:7b, etc.) require `ollama pull <model>` first.
 *     Recommended for bbox detection: qwen2.5-vl:7b (local) or qwen3-vl:235b-instruct-cloud (cloud)
 *
 * ─────────────────────────────────────────────────────────────────────────────
 */
import { createGoogleGenerativeAI } from '@ai-sdk/google';
import { createOpenAI } from '@ai-sdk/openai';

import { env } from '../../utils/env';

export type AIProvider = 'google' | 'nvidia-nim' | 'ollama';

// Default model ID for each provider — change AI_MODEL_ID in .env to override
const DEFAULT_MODEL_IDS: Record<AIProvider, string> = {
  google: 'gemini-3-flash-preview',
  'nvidia-nim': 'qwen/qwen2.5-vl-7b-instruct',
  ollama: 'qwen2.5-vl:7b',
};

const NVIDIA_NIM_BASE_URL = 'https://integrate.api.nvidia.com/v1';
// Ollama's OpenAI-compatible endpoint — works for both local and cloud
const OLLAMA_DEFAULT_BASE_URL = 'http://localhost:11434/v1';

const resolveProvider = (): AIProvider => {
  const raw = env('AI_PROVIDER') || 'google';

  if (raw === 'google' || raw === 'nvidia-nim' || raw === 'ollama') {
    return raw;
  }

  throw new Error(`Unknown AI_PROVIDER "${raw}". Valid values: google | nvidia-nim | ollama`);
};

/**
 * Returns the configured AI model instance and the active provider name.
 * Import this instead of importing a provider directly.
 *
 * The returned `provider` string is used in detect-fields/index.ts to
 * conditionally apply Google-only options (e.g. thinkingConfig).
 */
export const getDetectionModel = () => {
  const provider = resolveProvider();
  const modelId = env('AI_MODEL_ID') || DEFAULT_MODEL_IDS[provider];

  switch (provider) {
    case 'google': {
      const google = createGoogleGenerativeAI({
        apiKey: env('GOOGLE_VERTEX_API_KEY'),
      });

      return { model: google(modelId), provider };
    }

    case 'nvidia-nim': {
      const nim = createOpenAI({
        baseURL: NVIDIA_NIM_BASE_URL,
        apiKey: env('NVIDIA_NIM_API_KEY'),
        // Force /chat/completions — NIM does not implement the newer /responses endpoint
        compatibility: 'compatible',
      });

      return { model: nim.chat(modelId), provider };
    }

    case 'ollama': {
      const ollama = createOpenAI({
        baseURL: env('OLLAMA_BASE_URL') || OLLAMA_DEFAULT_BASE_URL,
        // Pass the key when set; for local instances without auth, any non-empty string works
        apiKey: env('OLLAMA_API_KEY') || 'ollama',
        // Force /chat/completions — works for both local Ollama and Ollama cloud
        compatibility: 'compatible',
      });

      return { model: ollama.chat(modelId), provider };
    }
  }
};
