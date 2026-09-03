// Loading .env, and nothing else.
//
// It has to happen before anything else reads process.env, and in ES modules
// every import is evaluated before the importing file's own body runs — so a
// loadEnvFile() call inside server.js would run *after* the modules it imports
// had already read their settings. Doing it here, and importing this first,
// is what makes the ordering right.
//
// In production the platform usually injects env vars, so a missing file is fine.
import fs from 'fs';

if (fs.existsSync('.env')) {
  process.loadEnvFile('.env');
}
