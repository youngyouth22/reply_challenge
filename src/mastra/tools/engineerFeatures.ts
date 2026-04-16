import { createTool } from '@mastra/core/tools';
import { z } from 'zod';

// ─── Feature Row Schema (Per Transaction) ───────────────────────────────────

export const fraudFeatureSchema = z.object({
  transaction_id:   z.string(),
  user_id:          z.string(),
  // Transactional
  amount:           z.number(),
  amount_log:       z.number(),
  amount_ratio_mean:z.number(),
  balance_ratio:    z.number(), // amount / balance_after
  hour_sin:         z.number(),
  hour_cos:         z.number(),
  is_weekend:       z.number(),
  is_night:         z.number(),
  // Transaction Type (One-Hot)
  type_transfer:    z.number(),
  type_payment:     z.number(),
  type_ecommerce:   z.number(),
  type_debit:       z.number(),
  type_withdrawal:  z.number(),
  // Payment Method (One-Hot)
  method_card:      z.number(),
  method_iban:      z.number(),
  method_mobile:    z.number(),
  // Behavioral
  time_since_last:  z.number(), // hours
  tx_freq_24h:      z.number(),
  tx_freq_7d:       z.number(),
  amount_std_7d:    z.number(),
  // Geospatial
  dist_from_home:   z.number(),
  is_foreign_city:  z.number(),
  velocity_kmh:     z.number(),
  // Comm-based (LLM features)
  has_related_sms:  z.number(),
  has_related_mail: z.number(),
  llm_suspicion:    z.number(), // aggregate sus score
  llm_phishing:     z.number(), // max phishing flag
  llm_soc_eng:      z.number(), // max social engineering flag
  // Network
  n_unique_recipients: z.number(),
  is_new_recipient:    z.number(),
  new_recipient_rate_7d: z.number(),
  new_recipient_rate_change: z.number(),
});

export type FraudFeature = z.infer<typeof fraudFeatureSchema>;

// ─── Mathematical Helpers ───────────────────────────────────────────────────

function haversine(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const R = 6371;
  const dLat = (lat2 - lat1) * Math.PI / 180;
  const dLon = (lon2 - lon1) * Math.PI / 180;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) *
    Math.sin(dLon / 2) ** 2;
  return R * 2 * Math.asin(Math.sqrt(a));
}

// ─── Tool ─────────────────────────────────────────────────────────────────────

export const engineerFeaturesTool = createTool({
  id: 'engineer-features',
  description: 'Calculates numeric features per transaction for fraud detection.',

  inputSchema: z.object({
    rows: z.array(z.record(z.string(), z.any())).describe('Merged dataset from join-sources'),
    llmResults: z.array(z.record(z.string(), z.any())).optional().describe('Analysis results from TextAnalyzer'),
  }),

  outputSchema: z.object({
    features: z.array(fraudFeatureSchema),
    nTransactions: z.number(),
    featureNames: z.array(z.string()),
  }),

  execute: async (context) => {
    const { rows, llmResults = [] } = context;

    // Index LLM results by user_id and approximate timestamp if needed, 
    // but here we already have related_sms/related_mails in 'rows'.
    // If the pipeline passes llmResults separately, we'd join them here.
    const llmMap: Record<string, any> = {};
    llmResults.forEach(res => {
       // Using a composite key or just user_id if it's aggregated
       llmMap[res.user_id] = res;
    });

    // Group rows by user to calculate temporal/frequency features
    const byUser: Record<string, any[]> = {};
    rows.forEach(r => {
      if (!byUser[r.sender_id]) byUser[r.sender_id] = [];
      byUser[r.sender_id].push(r);
    });

    Object.keys(byUser).forEach(uid => {
      byUser[uid].sort((a, b) => new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime());
    });

    // ─── Pre-calculate Behavioral Features (Sliding Window) ───────────────────
    const behavioralMap = new Map<string, { rate7d: number, change: number }>();

    Object.keys(byUser).forEach(uid => {
      const txns = byUser[uid];
      const firstOccurIdx = new Map<string, number>();
      txns.forEach((txn, i) => {
        if (!firstOccurIdx.has(txn.recipient_id)) {
          firstOccurIdx.set(txn.recipient_id, i);
        }
      });

      let p7 = 0;
      let p14 = 0;

      for (let i = 0; i < txns.length; i++) {
        const t_i = new Date(txns[i].timestamp).getTime();
        const start7d = t_i - 7 * 24 * 3600 * 1000;
        const start14d = t_i - 14 * 24 * 3600 * 1000;

        while (p7 < i && new Date(txns[p7].timestamp).getTime() < start7d) { p7++; }
        while (p14 < i && new Date(txns[p14].timestamp).getTime() < start14d) { p14++; }

        // Window 7d: [p7, i-1]
        let new7d = 0;
        for (let j = p7; j < i; j++) {
          if (firstOccurIdx.get(txns[j].recipient_id)! >= p7) new7d++;
        }
        const rate7d = (i - p7) > 0 ? new7d / (i - p7) : 0;

        // Window Prev: [p14, p7-1]
        let newPrev = 0;
        for (let j = p14; j < p7; j++) {
          if (firstOccurIdx.get(txns[j].recipient_id)! >= p14) newPrev++;
        }
        const ratePrev = (p7 - p14) > 0 ? newPrev / (p7 - p14) : 0;

        behavioralMap.set(txns[i].transaction_id, {
          rate7d,
          change: rate7d - ratePrev
        });
      }
    });

    const features: FraudFeature[] = rows.map(t => {
      const userTxns = byUser[t.sender_id];
      const idx = userTxns.findIndex(x => x.transaction_id === t.transaction_id);
      const prevTxn = idx > 0 ? userTxns[idx - 1] : null;
      
      const tTime = new Date(t.timestamp).getTime();
      const tDate = new Date(t.timestamp);
      
      // Frequency (24h, 7d)
      const txns24h = userTxns.filter(x => {
        const diff = tTime - new Date(x.timestamp).getTime();
        return diff > 0 && diff <= 86400000;
      });
      const txns7d = userTxns.filter(x => {
        const diff = tTime - new Date(x.timestamp).getTime();
        return diff > 0 && diff <= 604800000;
      });

      // Amount rolling
      const amts7d = txns7d.map(x => x.amount);
      const mean7d = amts7d.length ? amts7d.reduce((a, b) => a + b, 0) / amts7d.length : t.amount;
      const std7d  = amts7d.length > 1 ? Math.sqrt(amts7d.map(x => Math.pow(x - mean7d, 2)).reduce((a, b) => a + b, 0) / amts7d.length) : 0;

      // Geospatial
      const distFromHome = t.sender_residence && t.nearest_lat ? haversine(
        t.sender_residence.lat, t.sender_residence.lng,
        t.nearest_lat, t.nearest_lng
      ) : 0;
      
      const isForeign = t.nearest_city && t.sender_residence && t.nearest_city !== t.sender_residence.city ? 1 : 0;
      
      let velocity = 0;
      if (prevTxn && prevTxn.nearest_lat && t.nearest_lat) {
        const d = haversine(prevTxn.nearest_lat, prevTxn.nearest_lng, t.nearest_lat, t.nearest_lng);
        const dt = (tTime - new Date(prevTxn.timestamp).getTime()) / 3600000;
        velocity = dt > 0 ? d / dt : 0;
      }

      // Time features
      const hour = tDate.getHours();
      const day  = tDate.getDay();

      // Recipients
      const uniqueRecipients = new Set(userTxns.slice(0, idx+1).map(x => x.recipient_iban)).size;
      const isNewRecipient = userTxns.slice(0, idx).some(x => x.recipient_iban === t.recipient_iban) ? 0 : 1;

      // LLM results (placeholders for now, will be populated if LLM agent ran)
      // For now we look at the 'llmResults' passed into the tool
      const userLlm = llmMap[t.sender_iban] || {};

      return {
        transaction_id:   t.transaction_id,
        user_id:          t.sender_id,
        // Transactional
        amount:           t.amount,
        amount_log:       Math.log1p(t.amount),
        amount_ratio_mean:mean7d > 0 ? t.amount / mean7d : 1,
        balance_ratio:    t.balance_after > 0 ? t.amount / t.balance_after : 0,
        hour_sin:         Math.sin(2 * Math.PI * hour / 24),
        hour_cos:         Math.cos(2 * Math.PI * hour / 24),
        is_weekend:       (day === 0 || day === 6) ? 1 : 0,
        is_night:         (hour >= 22 || hour <= 6) ? 1 : 0,
        // One-Hot Type
        type_transfer:    t.transaction_type === 'transfer' ? 1 : 0,
        type_payment:     t.transaction_type === 'in-person payment' ? 1 : 0,
        type_ecommerce:   t.transaction_type === 'e-commerce' ? 1 : 0,
        type_debit:       t.transaction_type === 'direct debit' ? 1 : 0,
        type_withdrawal:  t.transaction_type === 'withdrawal' ? 1 : 0,
        // One-Hot Method
        method_card:      t.payment_method === 'card' ? 1 : 0,
        method_iban:      t.payment_method === 'iban' ? 1 : 0,
        method_mobile:    t.payment_method === 'mobile' ? 1 : 0,
        // Behavioral
        time_since_last:  prevTxn ? (tTime - new Date(prevTxn.timestamp).getTime()) / 3600000 : 24,
        tx_freq_24h:      txns24h.length,
        tx_freq_7d:       txns7d.length,
        amount_std_7d:    std7d,
        // Geospatial
        dist_from_home:   distFromHome,
        is_foreign_city:  isForeign,
        velocity_kmh:     velocity,
        // Communications
        has_related_sms:  t.related_sms?.length ? 1 : 0,
        has_related_mail: t.related_mails?.length ? 1 : 0,
        llm_suspicion:    userLlm.suspicious_keywords_score || 0,
        llm_phishing:     userLlm.phishing_attempt ? 1 : 0,
        llm_soc_eng:      userLlm.social_engineering_risk ? 1 : 0,
        // Network
        n_unique_recipients: uniqueRecipients,
        is_new_recipient:    isNewRecipient,
        new_recipient_rate_7d: behavioralMap.get(t.transaction_id)?.rate7d || 0,
        new_recipient_rate_change: behavioralMap.get(t.transaction_id)?.change || 0,
      };
    });

    const featureNames = Object.keys(features[0] || {}).filter(k => k !== 'transaction_id' && k !== 'user_id');

    return { 
      features, 
      nTransactions: features.length,
      featureNames
    };
  },
});
