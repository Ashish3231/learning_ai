// The chat model: one client, and the two models that use it.
import './env.js';
import OpenAI from 'openai';

if (!process.env.OPENAI_API_KEY) {
  console.error('Missing OPENAI_API_KEY. Add it to .env (see .env.example).');
  process.exit(1);
}

export const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

// The model that answers the question.
export const CHAT_MODEL = process.env.CHAT_MODEL || 'gpt-3.5-turbo';

// The model that classifies and rephrases questions. Those are short calls on
// short prompts, so the smallest model you have is the right one for them,
// whatever answers the question.
export const ROUTER_MODEL = process.env.ROUTER_MODEL || CHAT_MODEL;
