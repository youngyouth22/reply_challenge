import { createTool } from '@mastra/core/tools';
import { z } from 'zod';
import * as fs from 'fs';

// ─── Output schemas ──────────────────────────────────────────────────────────

const mergedTransactionSchema = z.object({
  transaction_id:   z.string(),
  sender_id:        z.string(), // biotag
  recipient_id:     z.string(), // biotag
  transaction_type: z.string(),
  amount:           z.number(),
  payment_method:   z.string(),
  sender_iban:      z.string(),
  recipient_iban:   z.string(),
  balance_after:    z.number(),
  description:      z.string(),
  timestamp:        z.string(),
  // Sender and Recipient Info (from users.json)
  sender_name:      z.string().optional(),
  sender_salary:    z.number().optional(),
  sender_job:       z.string().optional(),
  sender_residence: z.object({ city: z.string(), lat: z.number(), lng: z.number() }).optional(),
  sender_description: z.string().optional(),
  // GPS closest to transaction (from locations.json)
  nearest_lat:      z.number().optional(),
  nearest_lng:      z.number().optional(),
  nearest_city:     z.string().optional(),
  // Related communications (SMS/Mails nearby in time)
  related_sms:      z.array(z.string()).optional(),
  related_mails:    z.array(z.string()).optional(),
});

export type MergedTransaction = z.infer<typeof mergedTransactionSchema>;

// ─── Tool ────────────────────────────────────────────────────────────────────

export const joinSourcesTool = createTool({
  id: 'join-sources',
  description:
    'Reads and merges transactions, locations, users, mails, and sms into a unified dataset for fraud analysis.',

  inputSchema: z.object({
    transactionsPath: z.string().describe('Path to transactions.csv'),
    locationsPath:    z.string().describe('Path to locations.json'),
    usersPath:         z.string().describe('Path to users.json'),
    mailsPath:         z.string().describe('Path to mails.json'),
    smsPath:           z.string().describe('Path to sms.json'),
  }),

  outputSchema: z.object({
    rows:  z.array(mergedTransactionSchema),
    nRows: z.number(),
    // GPS pings by biotag (for behavioral analysis)
    locationPings: z.record(z.string(), z.array(z.object({
      lat: z.number(),
      lng: z.number(),
      timestamp: z.string(),
    }))),
    // Communications for LLM analysis
    userComms: z.record(z.string(), z.array(z.object({
      type: z.enum(['sms', 'mail']),
      content: z.string(),
      timestamp: z.string(),
    }))),
  }),

  execute: async (context) => {
    const { transactionsPath, locationsPath, usersPath, mailsPath, smsPath } = context;

    // ── 1. Read transactions.csv ──────────────────────────────────────────
    const csvRaw   = fs.readFileSync(transactionsPath, 'utf-8');
    const csvLines = csvRaw.trim().split('\n');
    const headers  = csvLines[0].split(',').map(h => h.trim());

    const transactions = csvLines.slice(1).map(line => {
      const vals = line.split(',');
      return Object.fromEntries(headers.map((h, i) => [h, vals[i]?.trim() ?? '']));
    });

    // ── 2. Read users.json ──────────────────────────────────────────────────
    const users: any[] = JSON.parse(fs.readFileSync(usersPath, 'utf-8'));
    const usersByIban: Record<string, any> = {};
    const usersByName: Record<string, any> = {};
    
    users.forEach(u => {
      usersByIban[u.iban] = u;
      usersByName[`${u.first_name} ${u.last_name}`.toLowerCase()] = u;
    });

    // ── 3. Read locations.json ──────────────────────────────────────────────
    const locations: any[] = JSON.parse(fs.readFileSync(locationsPath, 'utf-8'));
    const locsByBiotag: Record<string, any[]> = {};
    locations.forEach(loc => {
      const tag = loc.biotag;
      if (!locsByBiotag[tag]) locsByBiotag[tag] = [];
      locsByBiotag[tag].push(loc);
    });

    // ── 4. Read Communications (Mails & SMS) ────────────────────────────────
    const mails: any[] = JSON.parse(fs.readFileSync(mailsPath, 'utf-8'));
    const sms:   any[] = JSON.parse(fs.readFileSync(smsPath, 'utf-8'));
    
    // Group comms by user (we'll try to link them)
    const commsByUser: Record<string, any[]> = {};

    // Helper to find recipient name from comm text
    const extractRecipientName = (text: string) => {
      const toMatch = text.match(/To:\s*(?:"([^"]+)"|([^+<]+))/i);
      if (toMatch) return (toMatch[1] || toMatch[2]).trim();
      return null;
    };

    const extractTimestamp = (text: string) => {
      const dateMatch = text.match(/Date:\s*([^\n]+)/i);
      return dateMatch ? new Date(dateMatch[1]).toISOString() : new Date().toISOString();
    };

    mails.forEach(m => {
      const name = extractRecipientName(m.mail);
      const user = name ? usersByName[name.toLowerCase()] || Object.values(usersByName).find(u => name.toLowerCase().includes(u.first_name.toLowerCase())) : null;
      if (user) {
        if (!commsByUser[user.iban]) commsByUser[user.iban] = [];
        commsByUser[user.iban].push({ type: 'mail', content: m.mail, timestamp: extractTimestamp(m.mail) });
      }
    });

    sms.forEach(s => {
      const name = extractRecipientName(s.sms);
      // SMS often has just "Alain:" in message or number in To. Handle both.
      let user = name ? usersByName[name.toLowerCase()] || Object.values(usersByName).find(u => name.toLowerCase().includes(u.first_name.toLowerCase())) : null;
      
      if (!user) {
         // Try to find first name in message if "To" didn't work
         const msgMatch = s.sms.match(/Message:\s*(\w+):/);
         if (msgMatch) {
            user = Object.values(usersByName).find(u => u.first_name.toLowerCase() === msgMatch[1].toLowerCase());
         }
      }

      if (user) {
        if (!commsByUser[user.iban]) commsByUser[user.iban] = [];
        commsByUser[user.iban].push({ type: 'sms', content: s.sms, timestamp: extractTimestamp(s.sms) });
      }
    });

    // ── 5. Merge ────────────────────────────────────────────────────────────
    const rows = transactions.map(t => {
      const senderIban = t['sender_iban'];
      const senderInfo = usersByIban[senderIban] || {};
      const tTime = new Date(t['timestamp']).getTime();

      // Find nearest GPS (sender)
      const senderTag = t['sender_id'];
      const senderLocs = locsByBiotag[senderTag] || [];
      let nearestLoc: any = null;
      let minDiff = Infinity;
      senderLocs.forEach(l => {
        const diff = Math.abs(new Date(l.timestamp).getTime() - tTime);
        if (diff < minDiff) { minDiff = diff; nearestLoc = l; }
      });

      // Find related comms (within +/- 1 hour)
      const hourMs = 3600000;
      const userCommList = commsByUser[senderIban] || [];
      const relatedSms   = userCommList.filter(c => c.type === 'sms'  && Math.abs(new Date(c.timestamp).getTime() - tTime) <= hourMs).map(c => c.content);
      const relatedMails = userCommList.filter(c => c.type === 'mail' && Math.abs(new Date(c.timestamp).getTime() - tTime) <= hourMs).map(c => c.content);

      return {
        transaction_id:   t['transaction_id'],
        sender_id:        t['sender_id'],
        recipient_id:     t['recipient_id'],
        transaction_type: t['transaction_type'],
        amount:           parseFloat(t['amount'] || '0'),
        payment_method:   t['payment_method'],
        sender_iban:      t['sender_iban'],
        recipient_iban:   t['recipient_iban'],
        balance_after:    parseFloat(t['balance_after'] || '0'),
        description:      t['description'],
        timestamp:        t['timestamp'],
        // Sender Info
        sender_name:      senderInfo.first_name ? `${senderInfo.first_name} ${senderInfo.last_name}` : undefined,
        sender_salary:    senderInfo.salary,
        sender_job:       senderInfo.job,
        sender_residence: senderInfo.residence ? {
          city: senderInfo.residence.city,
          lat: parseFloat(senderInfo.residence.lat),
          lng: parseFloat(senderInfo.residence.lng)
        } : undefined,
        sender_description: senderInfo.description,
        // GPS
        nearest_lat:      nearestLoc?.lat,
        nearest_lng:      nearestLoc?.lng,
        nearest_city:     nearestLoc?.city,
        // Comms
        related_sms:      relatedSms,
        related_mails:    relatedMails,
      } satisfies MergedTransaction;
    });

    return { 
      rows, 
      nRows: rows.length, 
      locationPings: locsByBiotag,
      userComms: commsByUser
    };
  },
});
