/**
 * src/scripts/test-openrouter.ts
 * ────────────────────────────────
 * Diagnostic tool to verify OpenRouter connectivity and API key validity.
 */

import 'dotenv/config';
import { createOpenRouter } from '@openrouter/ai-sdk-provider';
import { generateText } from 'ai';

async function testConnection() {
  const apiKey = process.env.OPENROUTER_API_KEY;

  if (!apiKey || apiKey.startsWith('YOUR_') || apiKey.length < 10) {
    console.error('\n❌ ERROR: OPENROUTER_API_KEY is missing or invalid in .env');
    console.log('Current value:', apiKey);
    process.exit(1);
  }

  console.log('\n🔍 Testing OpenRouter connectivity...');
  console.log('Using Key:', apiKey.substring(0, 10) + '...');

  const openrouter = createOpenRouter({
    apiKey,
    fetch: (url, options) => {
      return fetch(url, {
        ...options,
        signal: AbortSignal.timeout(30000), // 30s for test
      });
    },
  });

  try {
    const model = openrouter('google/gemma-3-4b-it:free');

    const { text } = await generateText({
      model,
      prompt: 'Verify connection. Reply with "OK".',
    });

    if (text.trim().toUpperCase().includes('OK')) {
      console.log('\n✅ SUCCESS: API Key is valid and connection is stable!');
      console.log('Response:', text.trim());
    } else {
      console.log('\n⚠️ WARNING: Received unexpected response:', text);
    }
  } catch (err: any) {
    console.error('\n❌ FAILED: API call failed.');

    if (err.message?.includes('401')) {
      console.error('CAUSE: 401 Unauthorized (Invalid API Key).');
      console.log('\n💡 TO FIX:');
      console.log('1. Go to https://openrouter.ai/settings/keys');
      console.log('2. Create a new key and make sure it has credits.');
      console.log('3. Update your .env file with the new key.');
    } else if (err.name === 'TimeoutError' || err.message?.includes('Timeout')) {
      console.error('CAUSE: Connection Timeout.');
      console.log('\n💡 TO FIX: Check your internet connection or proxy settings.');
    } else {
      console.error('ERROR DETAIL:', err.message || err);
    }
    process.exit(1);
  }
}

testConnection();
