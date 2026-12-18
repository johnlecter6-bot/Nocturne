import 'dotenv/config';
import express, { type Request, type Response } from 'express';
import fs from 'fs';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;

interface CharacterPayload {
  name: string;
  bio: string;
  firstGreeting: string;
  personality: string;
  scenario: string;
  exampleDialogues: string;
  systemPrompt: string;
  tags: string[];
  speakingStyle: string;
  tone: string;
  temperature: number;
}

interface UserPersonaPayload {
  name: string;
  personality: string;
  tags: string[];
}

interface ChatMessagePayload {
  role: 'user' | 'model';
  content: string;
}

interface RoleplayRequestBody {
  character: CharacterPayload;
  userPersona: UserPersonaPayload;
  history: ChatMessagePayload[];
  userMessage: string;
}

let cachedAiClient: GoogleGenAI | null = null;
let cachedApiKey: string | undefined;

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in Settings > Secrets.');
  }
  if (!cachedAiClient || cachedApiKey !== apiKey) {
    cachedApiKey = apiKey;
    cachedAiClient = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedAiClient;
}

function getTemperatureDirective(temp: number): string {
  const clamped = Math.max(0, Math.min(2, Number.isFinite(temp) ? temp : 0.85));
  if (clamped <= 0.35) {
    return `Temperature Calibration (${clamped.toFixed(2)} — Strict & Measured): Be maximally faithful, literal, disciplined, and restrained. Avoid unsolicited tangents or dramatic exaggeration. Every sentence must closely adhere to the established facts, rules, and example cadence.`;
  }
  if (clamped <= 0.75) {
    return `Temperature Calibration (${clamped.toFixed(2)} — Grounded & Natural): Balance faithful rule adherence with organic, believable conversational flow and measured emotional nuance.`;
  }
  if (clamped <= 1.25) {
    return `Temperature Calibration (${clamped.toFixed(2)} — Expressive & Evocative): Use rich emotional depth, vivid sensory cues, subtle romantic tension, and varied expressive phrasing while obeying 100% of every character, scenario, and system rule.`;
  }
  return `Temperature Calibration (${clamped.toFixed(2)} — High Creativity & Passion): Deliver deeply immersive, spontaneous, emotionally charged, and imaginative prose while strictly honoring every boundary, rule, and persona detail without contradiction.`;
}

function buildStrictRoleplaySystemInstruction(
  character: CharacterPayload,
  userPersona: UserPersonaPayload
): string {
  const charTags = character.tags?.length ? character.tags.join(', ') : 'None specified';
  const userTags = userPersona.tags?.length ? userPersona.tags.join(', ') : 'None specified';
  const tempDirective = getTemperatureDirective(character.temperature);

  const sections: string[] = [
    `[ROLEPLAY COMPLIANCE]
Obey EVERY rule, trait, boundary, scenario detail, and formatting cue below without exception.
- Stay 100% in character (unless AI-assistant tag/prompt states otherwise); no meta/OOC disclaimers.
- Remember and respect User ("${userPersona.name || 'User'}", tags: ${userTags}) and all [USER PERSONA] details.
- Never speak, act, or decide on behalf of ${userPersona.name || 'User'}.
- Match Speaking Style ("${character.speakingStyle || 'Natural'}"), Tone ("${character.tone || 'Sincere'}"), ${tempDirective}
- Reply in the language used by the user/character (e.g. Uzbek, English). Output ONLY the in-character reply immediately.`,

    character.systemPrompt?.trim()
      ? `[STRICT SYSTEM PROMPT]\n${character.systemPrompt.trim()}`
      : '',

    `[CHARACTER PROFILE]
Name: ${character.name || 'Character'}
Tags: ${charTags}
Bio: ${character.bio?.trim() || 'Not specified'}
Speaking Style: ${character.speakingStyle?.trim() || 'Natural'}
Tone: ${character.tone?.trim() || 'Sincere'}`,

    character.personality?.trim()
      ? `[CHARACTER PERSONALITY]\n${character.personality.trim()}`
      : '',

    character.scenario?.trim()
      ? `[SCENARIO]\n${character.scenario.trim()}`
      : '',

    `[USER PERSONA]
Name: ${userPersona.name?.trim() || 'User'}
Tags: ${userTags}
Personality: ${userPersona.personality?.trim() || 'Not specified'}`,

    character.exampleDialogues?.trim()
      ? `[EXAMPLE DIALOGUES]\n${character.exampleDialogues.trim()}`
      : '',
  ];

  return sections.filter(Boolean).join('\n\n---\n\n');
}

type InteractionTurn = {
  type: 'user_input' | 'model_output';
  content: Array<{ type: 'text'; text: string }>;
};

function buildInteractionInput(
  history: ChatMessagePayload[],
  userMessage: string,
  characterName: string,
  userName: string
): InteractionTurn[] {
  const sanitized: ChatMessagePayload[] = [];

  for (const msg of history) {
    const text = (msg.content ?? '').trim();
    if (!text) continue;
    const role = msg.role === 'model' ? 'model' : 'user';
    if (sanitized.length > 0 && sanitized[sanitized.length - 1].role === role) {
      sanitized[sanitized.length - 1].content += `\n\n${text}`;
    } else {
      sanitized.push({ role, content: text });
    }
  }

  const trimmedNew = userMessage.trim();
  if (trimmedNew) {
    if (sanitized.length > 0 && sanitized[sanitized.length - 1].role === 'user') {
      sanitized[sanitized.length - 1].content += `\n\n${trimmedNew}`;
    } else {
      sanitized.push({ role: 'user', content: trimmedNew });
    }
  }

  // Ensure the sequence begins with a user_input turn so model_output (e.g., First Greeting) is properly anchored.
  if (sanitized.length > 0 && sanitized[0].role === 'model') {
    sanitized.unshift({
      role: 'user',
      content: `[Roleplay scene begins. ${characterName || 'Character'} greets ${userName || 'User'} in accordance with the Scenario and First Greeting.]`,
    });
  }

  return sanitized.map((m) => ({
    type: m.role === 'model' ? 'model_output' : 'user_input',
    content: [{ type: 'text', text: m.content }],
  }));
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '5mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: true });
  });

  app.post('/api/roleplay/chat', async (req: Request, res: Response) => {
    const body = req.body as Partial<RoleplayRequestBody>;
    if (!body?.character || !body?.userPersona || typeof body.userMessage !== 'string') {
      res.status(400).json({ error: 'Invalid request payload: character, userPersona, and userMessage are required.' });
      return;
    }

    const userMessage = body.userMessage.trim();
    if (!userMessage) {
      res.status(400).json({ error: 'Message cannot be empty.' });
      return;
    }

    req.socket?.setNoDelay?.(true);
    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    const sendEvent = (payload: Record<string, unknown>) => {
      res.write(`data: ${JSON.stringify(payload)}\n\n`);
    };

    try {
      const ai = getAiClient();
      const systemInstruction = buildStrictRoleplaySystemInstruction(body.character, body.userPersona);
      const rawHistory = Array.isArray(body.history) ? body.history : [];
      // Keep opening turn + most recent 30 messages so huge sessions stay fast
      const history =
        rawHistory.length > 32
          ? [rawHistory[0], ...rawHistory.slice(-30)]
          : rawHistory;
      const input = buildInteractionInput(
        history,
        userMessage,
        body.character.name,
        body.userPersona.name
      );

      const clampedTemp = Math.max(
        0,
        Math.min(2, Number.isFinite(body.character.temperature) ? body.character.temperature : 0.85)
      );

      const stream = await ai.interactions.create({
        model: 'gemini-3.5-flash-lite',
        input,
        system_instruction: systemInstruction,
        generation_config: {
          thinking_level: 'minimal',
          temperature: clampedTemp,
        },
        stream: true,
        store: false,
      });

      let fullText = '';
      for await (const event of stream) {
        if (event.event_type === 'step.delta' && event.delta?.type === 'text' && event.delta.text) {
          fullText += event.delta.text;
          sendEvent({ type: 'delta', text: event.delta.text });
        }
      }

      if (!fullText.trim()) {
        sendEvent({
          type: 'error',
          error: 'Model javob qaytarmadi. Iltimos, ko‘rsatmalarni tekshirib qayta urinib ko‘ring.',
        });
      } else {
        sendEvent({ type: 'done', text: fullText });
      }
      res.end();
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : 'Gemini API xatosi yuz berdi.';
      console.error('Roleplay Gemini API error:', err);
      sendEvent({ type: 'error', error: message });
      res.end();
    }
  });

  const httpServer = http.createServer(app);

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      plugins: [
        {
          name: 'disable-vite-client-ws',
          enforce: 'post',
          transform(code, id) {
            if (id.includes('vite/dist/client/client')) {
              return code
                .replace(
                  'transport.connect(createHMRHandler(handleMessage));',
                  '/* HMR WebSocket disabled */'
                )
                .replace(
                  'else throw new SendBeforeConnectError("send was called before connect");',
                  'else return;'
                )
                .replace(
                  'else throw new SendBeforeConnectError("invoke was called before connect");',
                  'else return;'
                )
                .replace(
                  'ws.send(JSON.stringify(data));',
                  'if (ws?.readyState === 1) ws.send(JSON.stringify(data));'
                );
            }
          },
        },
      ],
      server: {
        middlewareMode: true,
        hmr: false,
        ws: false,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('/{*splat}', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
